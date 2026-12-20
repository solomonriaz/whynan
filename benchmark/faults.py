"""Training runs with one thing wrong, and the answer key.

Three small models on synthetic tasks, and faults that make them break down for a known reason. ``stage`` says
how a fault was used: "dev" faults were at hand while whynan's rules were written; "held out" ones were added
after the rules were frozen, and run once.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


# -- tasks -------------------------------------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, -1)
        score = q @ k.transpose(1, 2) / math.sqrt(x.shape[-1])
        score = score.masked_fill(~allowed, -torch.inf)
        return self.out(torch.softmax(score, -1) @ v)


class Block(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1, self.attention, self.norm2 = nn.LayerNorm(dim), Attention(dim), nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), allowed)
        return x + self.mlp(self.norm2(x))


class TinyGPT(nn.Module):
    """Next-token prediction; batches are (tokens, targets, lengths)."""

    vocabulary, context = 32, 24

    def __init__(self) -> None:
        super().__init__()
        self.token, self.position = nn.Embedding(self.vocabulary, 48), nn.Embedding(self.context, 48)
        self.blocks, self.norm, self.head = (
            nn.ModuleList(Block(48) for _ in range(2)),
            nn.LayerNorm(48),
            nn.Linear(48, self.vocabulary),
        )

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        t = torch.arange(tokens.shape[1])
        real = t[None] < lengths[:, None]
        allowed = torch.tril(torch.ones(len(t), len(t), dtype=torch.bool))[None] & real[:, None]
        allowed = allowed | ((torch.eye(len(t), dtype=torch.bool) & (t[:, None] > 0))[None])  # padding looks at itself
        x = self.token(tokens) + self.position(t)
        for b in self.blocks:
            x = b(x, allowed)
        return self.head(self.norm(x))

    def loss(self, batch: Any) -> torch.Tensor:
        tokens, targets, lengths = batch
        return F.cross_entropy(self(tokens, lengths).flatten(0, 1), targets.flatten(), ignore_index=-100)

    def batch(self, g: torch.Generator, n: int = 16) -> Any:
        start, jump = torch.randint(0, self.vocabulary, (n, 1), generator=g), torch.randint(1, 4, (n, 1), generator=g)
        line = (start + jump * torch.arange(self.context + 1)) % self.vocabulary
        lengths = torch.randint(8, self.context + 1, (n,), generator=g)
        targets = line[:, 1:].clone()
        targets[torch.arange(self.context)[None] >= lengths[:, None]] = -100
        return line[:, :-1].clone(), targets, lengths


class Pictures(nn.Module):
    """Classifies 16x16 images of bars; batches are (images, labels)."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(2),
        )
        self.head = nn.Linear(128, 4)

    def loss(self, batch: Any) -> torch.Tensor:
        x, y = batch
        return F.cross_entropy(self.head(self.features(x).flatten(1)), y)

    def batch(self, g: torch.Generator, n: int = 24) -> Any:
        y = torch.randint(0, 4, (n,), generator=g)
        x = torch.randn(n, 1, 16, 16, generator=g) * 0.4
        for i, k in enumerate(y.tolist()):
            at = int(torch.randint(2, 14, (1,), generator=g))
            (
                x[i, 0, at]
                if k == 0
                else x[i, 0, :, at]
                if k == 1
                else x[i, 0].diagonal()
                if k == 2
                else x[i, 0].flip(0).diagonal()
            ).add_(2)
        return x, y


class Prices(nn.Module):
    """Regression on log prices from a small table; batches are (features, prices)."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

    def loss(self, batch: Any) -> torch.Tensor:
        x, price = batch
        error = self.net(x).squeeze(1) - torch.log(price)
        return torch.sqrt((error**2).mean())

    def batch(self, g: torch.Generator, n: int = 32) -> Any:
        x = torch.randn(n, 6, generator=g)
        return x, torch.exp(x @ torch.tensor([0.5, -0.3, 0.2, 0.0, 0.1, 0.4]) + 0.1 * torch.randn(n, generator=g))


TASKS = {"gpt": TinyGPT, "pictures": Pictures, "prices": Prices}


# -- runs --------------------------------------------------------------------------------------------------
@dataclass
class Job:
    """A training run in progress, with hooks for faults."""

    task: str
    seed: int
    model: nn.Module
    optimizer: torch.optim.Optimizer
    g: torch.Generator
    rng: random.Random
    autocast: torch.dtype | None = None
    on_batch: Callable[[int, Any], Any] = lambda n, b: b
    between: Callable[[int], None] = lambda n: None
    schedule: Callable[[int], float] | None = None
    loss: Callable[[Any], torch.Tensor] | None = None
    also: list[Any] = field(default_factory=list)

    def step(self, batch: Any) -> torch.Tensor:
        self.optimizer.zero_grad()
        if self.autocast:
            with torch.autocast("cpu", self.autocast):
                value = (self.loss or self.model.loss)(batch)
        else:
            value = (self.loss or self.model.loss)(batch)
        value.backward()
        self.optimizer.step()
        for s in self.also:
            s.step()
        return value


@dataclass(frozen=True)
class Truth:
    cause: str
    culprit: int | None = None
    examples: tuple[int, ...] | None = None
    """None if the fault does not single out examples."""
    op: str | None = None
    """A word that has to appear in the explanation of the first bad number."""


def start(task: str, seed: int, lr: float = 1e-3, optimizer: str = "adam") -> Job:
    torch.manual_seed(seed)
    model = TASKS[task]()
    make = {"adam": lambda p: torch.optim.Adam(p, lr), "sgd": lambda p: torch.optim.SGD(p, lr, momentum=0.9)}[optimizer]
    return Job(
        task, seed, model, make(model.parameters()), torch.Generator().manual_seed(seed + 1), random.Random(seed)
    )


Fault = Callable[[str, int], tuple[Job, Truth]]
FAULTS: dict[str, tuple[str, tuple[str, ...], Fault]] = {}


def fault(name: str, tasks: tuple[str, ...], stage: str = "dev") -> Callable[[Fault], Fault]:
    def keep(f: Fault) -> Fault:
        FAULTS[name] = (stage, tasks, f)
        return f

    return keep


def when(job: Job) -> int:
    return job.rng.randrange(60, 220)


def size(batch: Any) -> int:
    return len(batch[0])


@fault("one corrupt example", ("pictures", "prices"))
def corrupt(task: str, seed: int) -> tuple[Job, Truth]:
    """A NaN in the features of one example."""
    job = start(task, seed)
    at, who = when(job), job.rng.randrange(20)

    def spoil(n: int, b: Any) -> Any:
        if n == at:
            b[0][who].view(-1)[3] = math.nan
        return b

    job.on_batch = spoil
    return job, Truth("data", at, (who,))


@fault("impossible label", ("prices",))
def negative_price(task: str, seed: int) -> tuple[Job, Truth]:
    """A price of zero or less, under a logarithm. Sometimes several in one batch."""
    job = start(task, seed)
    at, who = when(job), tuple(sorted(job.rng.sample(range(32), job.rng.choice([1, 1, 3]))))

    def spoil(n: int, b: Any) -> Any:
        if n == at:
            b[1][list(who)] = job.rng.choice([0.0, -4.0])
        return b

    job.on_batch = spoil
    return job, Truth("data", at, who, "log")


@fault("nothing to attend to", ("gpt",))
def empty_sequence(task: str, seed: int) -> tuple[Job, Truth]:
    """An empty text: the first token has nothing it may look at."""
    job = start(task, seed)
    at, who = when(job), job.rng.randrange(16)

    def spoil(n: int, b: Any) -> Any:
        if n == at:
            b[2][who] = 0
            b[1][who] = -100
        return b

    job.on_batch = spoil
    return job, Truth("data", at, (who,), "masked out")


@fault("no targets", ("gpt",))
def all_ignored(task: str, seed: int) -> tuple[Job, Truth]:
    """Every target in the batch is padding: the mean over nothing."""
    job = start(task, seed)
    at = when(job)

    def spoil(n: int, b: Any) -> Any:
        if n == at:
            b[1][:] = -100
        return b

    job.on_batch = spoil
    return job, Truth("data", at, None, "no targets")


@fault("learning rate too high", ("gpt", "pictures", "prices"))
def too_fast(task: str, seed: int) -> tuple[Job, Truth]:
    """Plain SGD with a learning rate that diverges after some steps."""
    job = start(
        task, seed, lr={"gpt": 30.0, "pictures": 4.0, "prices": 60.0}[task] * (1 + 0.5 * (seed % 3)), optimizer="sgd"
    )
    if task == "pictures":
        # Batch norm hides divergence; without it, squared errors grow without limit.
        net = job.model.features = nn.Sequential(*(m for m in job.model.features if not isinstance(m, nn.BatchNorm2d)))
        job.loss = lambda b: ((job.model.head(net(b[0]).flatten(1)) - F.one_hot(b[1], 4)) ** 2).mean()
    if task == "prices":
        job.loss = lambda b: ((job.model.net(b[0]).squeeze(1) - torch.log(b[1])) ** 2).mean()
    return job, Truth("instability")


@fault("schedule glitch", ("gpt", "pictures", "prices"))
def glitch(task: str, seed: int) -> tuple[Job, Truth]:
    """The learning rate is absurdly high for a single step."""
    job = start(task, seed, optimizer="sgd", lr=0.05)
    at = when(job)
    job.schedule = lambda n: 1e30 if n == at else 0.05
    return job, Truth("learning rate", at)


@fault("half precision overflow", ("prices",))
def overflow(task: str, seed: int) -> tuple[Job, Truth]:
    """Large but legitimate features, squared in float16."""
    job = start(task, seed)
    at, who = when(job), job.rng.randrange(32)
    job.autocast = torch.float16

    def loss(b: Any) -> torch.Tensor:
        energy = (b[0] @ b[0].T).diagonal()  # squared length of each row, standardised over the batch
        usual = (energy - energy.mean()) / (energy.std() + 1)
        return F.mse_loss(job.model.net(torch.tanh(b[0]) + usual[:, None].float()).squeeze(1).float(), torch.log(b[1]))

    def spoil(n: int, b: Any) -> Any:
        if n == at:
            b[0][who] = 200 * torch.sign(b[0][who])
        return b

    job.loss, job.on_batch = loss, spoil
    return job, Truth("precision", at, (who,), "beyond the largest")


@fault("unlucky draw", ("pictures", "prices"))
def unlucky(task: str, seed: int) -> tuple[Job, Truth]:
    """Augmentation rescales each batch by a random factor and divides by it. Once in a while the factor is 0."""
    job = start(task, seed)
    inner = job.model.loss

    def loss(b: Any) -> torch.Tensor:
        factor = torch.clamp(torch.rand(()) - 0.012, min=0)
        return inner((b[0] * factor / factor, *b[1:]))

    job.loss = loss
    return job, Truth("chance", None, None, "0 divided by 0")


@fault("weights changed from outside", ("gpt", "pictures", "prices"))
def outside(task: str, seed: int) -> tuple[Job, Truth]:
    """Something else writes a NaN into the weights between two steps."""
    job = start(task, seed)
    at = when(job)

    def meddle(n: int) -> None:
        if n == at:
            with torch.no_grad():
                list(job.model.parameters())[job.rng.randrange(4)].view(-1)[0] = math.nan

    job.between = meddle
    return job, Truth("interference", at)


@fault("delayed poison", ("gpt", "pictures", "prices"))
def poison(task: str, seed: int) -> tuple[Job, Truth]:
    """One batch with an enormous loss weight wrecks the weights; the loss only turns into NaN later."""
    job = start(task, seed, optimizer="sgd", lr=0.05)
    at = when(job)
    inner = job.model.loss
    job.loss = lambda b: inner(b[:-1]) * b[-1].mean()

    def weigh(n: int, b: Any) -> Any:
        return (*b, torch.full((size(b),), 1e30 if n == at else 1.0))

    job.on_batch = weigh
    return job, Truth("data", at)


# -- held out: written after the rules were frozen ---------------------------------------------------------
@fault("constant feature", ("prices",), "held out")
def constant(task: str, seed: int) -> tuple[Job, Truth]:
    """Features are standardised per batch, and in one batch a feature never varies. No example is to blame."""
    job = start(task, seed)
    at, inner = when(job), job.model.loss
    job.loss = lambda b: inner(((b[0] - b[0].mean(0)) / b[0].std(0), b[1]))

    def spoil(n: int, b: Any) -> Any:
        if n == at:
            b[0][:, 2] = 0.0
        return b

    job.on_batch = spoil
    return job, Truth("data", at, None, "0 divided by 0")


@fault("twins", ("prices",), "held out")
def twins(task: str, seed: int) -> tuple[Job, Truth]:
    """A loss on distances between examples, and two examples that are the same: the loss is fine, its gradient
    is not. Either example alone is harmless."""
    job = start(task, seed)
    at, pair = when(job), tuple(sorted(job.rng.sample(range(32), 2)))
    inner = job.model.loss

    def loss(b: Any) -> torch.Tensor:
        h = job.model.net[0](b[0])
        gap = (h[:, None] - h[None]).pow(2).sum(-1)
        others = ~torch.eye(len(h), dtype=torch.bool)
        return inner(b) + 0.01 * torch.sqrt(gap[others]).mean()

    def spoil(n: int, b: Any) -> Any:
        if n == at:
            b[0][pair[1]] = b[0][pair[0]]
        return b

    job.loss, job.on_batch = loss, spoil
    return job, Truth("data", at, pair, "in the gradient")


@fault("label out of range", ("pictures",), "held out")
def label(task: str, seed: int) -> tuple[Job, Truth]:
    """A fifth class for a classifier with four: an exception instead of a NaN."""
    job = start(task, seed)
    at, who = when(job), job.rng.randrange(24)

    def spoil(n: int, b: Any) -> Any:
        if n == at:
            b[1][who] = 4
        return b

    job.on_batch = spoil
    return job, Truth("data", at, (who,))


@fault("flipped bit", ("gpt", "pictures", "prices"), "held out")
def bit(task: str, seed: int) -> tuple[Job, Truth]:
    """A memory error: the highest exponent bit of one weight flips between two steps."""
    job = start(task, seed)
    at = when(job)

    def meddle(n: int) -> None:
        if n == at:
            with torch.no_grad():
                w = list(job.model.parameters())[-2].view(-1)  # the last layer's weights
                k = int(w.abs().argmax())
                w[k : k + 1] = (w[k : k + 1].view(torch.int32) ^ (1 << 30)).view(torch.float32)

    job.between = meddle
    return job, Truth("interference", at)


@fault("damaged optimizer state", ("gpt", "pictures", "prices"), "held out")
def moments(task: str, seed: int) -> tuple[Job, Truth]:
    """Not the weights but Adam's second moments are overwritten with a negative number."""
    job = start(task, seed)
    at = when(job)

    def meddle(n: int) -> None:
        if n == at:
            state = job.optimizer.state[next(iter(job.model.parameters()))]
            state["exp_avg_sq"].view(-1)[0] = -1.0

    job.between = meddle
    return job, Truth("interference", at)


@fault("confident mistake", ("pictures",), "held out")
def confident(task: str, seed: int) -> tuple[Job, Truth]:
    """A hand-written cross-entropy, log(softmax(x)), and one wildly scaled, mislabelled picture: the probability
    of its label underflows to 0."""
    job = start(task, seed)
    at, who = when(job), job.rng.randrange(24)

    def loss(b: Any) -> torch.Tensor:
        logits = job.model.head(job.model.features(b[0]).flatten(1)) * b[2][:, None]
        return -torch.log(torch.softmax(logits, 1)[torch.arange(len(b[1])), b[1]]).mean()

    def spoil(n: int, b: Any) -> Any:
        scale = torch.ones(len(b[1]))
        if n == at:
            scale[who] = -1000.0
        return (*b, scale)

    job.loss, job.on_batch = loss, spoil
    return job, Truth("data", at, (who,), "log of 0")


@fault("wrong schedule from some step on", ("gpt", "pictures"), "held out")
def restart(task: str, seed: int) -> tuple[Job, Truth]:
    """The learning rate is multiplied by a billion and stays there."""
    job = start(task, seed, optimizer="sgd", lr=0.05)
    at = when(job)
    job.schedule = lambda n: 0.05 * (1e9 if n >= at else 1)
    return job, Truth("learning rate", at)


@fault("momentum above one", ("gpt", "pictures", "prices"), "held out")
def momentum(task: str, seed: int) -> tuple[Job, Truth]:
    """Not the learning rate but another setting is wrong from the start. No batch is to blame."""
    job = start(task, seed, optimizer="sgd", lr=0.05)
    if task == "pictures":
        net = job.model.features = nn.Sequential(*(m for m in job.model.features if not isinstance(m, nn.BatchNorm2d)))
        job.loss = lambda b: ((job.model.head(net(b[0]).flatten(1)) - F.one_hot(b[1], 4)) ** 2).mean()
    for g in job.optimizer.param_groups:
        g["momentum"] = 1.6
    return job, Truth("instability")


@fault("temperature in half precision", ("gpt", "pictures"), "held out")
def temperature(task: str, seed: int) -> tuple[Job, Truth]:
    """Logits are sharpened a little more every step, and at some point no longer fit into float16."""
    job = start(task, seed)
    job.autocast = torch.float16

    def loss(b: Any) -> torch.Tensor:
        *data, t = b
        if task == "gpt":
            logits, y = job.model(data[0], data[2]).flatten(0, 1), data[1].flatten()
        else:
            logits, y = job.model.head(job.model.features(data[0]).flatten(1)), data[1]
        return F.cross_entropy(logits * t.mean().to(logits.dtype), y, ignore_index=-100) / t.mean()

    def sharpen(n: int, b: Any) -> Any:
        return (*b, torch.full((size(b),), 200.0 * 1.04**n))

    job.loss, job.on_batch = loss, sharpen
    return job, Truth("precision")
