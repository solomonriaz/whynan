"""Everything that determines what the next training step will do, saved and put back exactly."""

from __future__ import annotations

import copy
import random
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
from torch.utils._pytree import tree_map

Batch = Any
Step = Callable[[Batch], Any]


@dataclass
class World:
    """The objects a training step reads and changes."""

    model: nn.Module
    optimizers: Sequence[torch.optim.Optimizer]
    others: Sequence[Any] = ()
    """Anything else with ``state_dict`` and ``load_state_dict``: schedulers, gradient scalers, EMA weights."""

    def tensors(self) -> Iterator[torch.Tensor]:
        yield from self.model.parameters()
        yield from self.model.buffers()


@dataclass(frozen=True)
class Dice:
    """The state of every random number generator in use."""

    python: Any
    torch_cpu: torch.Tensor
    numpy: Any = None
    cuda: list[torch.Tensor] = field(default_factory=list)
    mps: torch.Tensor | None = None

    @staticmethod
    def now() -> Dice:
        np = sys.modules.get("numpy")
        return Dice(
            random.getstate(),
            torch.get_rng_state(),
            np.random.get_state() if np else None,
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else [],
            torch.mps.get_rng_state() if torch.backends.mps.is_available() else None,
        )

    def put_back(self) -> None:
        random.setstate(self.python)
        torch.set_rng_state(self.torch_cpu)
        if self.numpy is not None:
            sys.modules["numpy"].random.set_state(self.numpy)
        if self.cuda:
            torch.cuda.set_rng_state_all(self.cuda)
        if self.mps is not None:
            torch.mps.set_rng_state(self.mps)


def clone(tree: Any, device: str | None = None) -> Any:
    """A copy that nothing else can modify."""

    def one(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            x = x.detach()
            return x.to(device, copy=True) if device else x.clone()
        return copy.deepcopy(x) if isinstance(x, (dict, list)) else x

    return tree_map(one, tree)


@dataclass(frozen=True)
class Snapshot:
    step: int
    """Number of steps taken when the snapshot was made."""
    tensors: list[torch.Tensor]
    grads: list[torch.Tensor | None]
    optimizers: list[Any]
    others: list[Any]
    training: list[bool]

    @staticmethod
    def take(world: World, step: int, device: str | None = "cpu") -> Snapshot:
        return Snapshot(
            step,
            [clone(t, device) for t in world.tensors()],
            [None if p.grad is None else clone(p.grad, device) for p in world.model.parameters()],
            [clone(o.state_dict(), device) for o in world.optimizers],
            [clone(o.state_dict(), device) for o in world.others],
            [m.training for m in world.model.modules()],
        )

    @torch.no_grad()
    def put_back(self, world: World) -> None:
        for t, saved in zip(world.tensors(), self.tensors):
            t.copy_(saved)
        for p, g in zip(world.model.parameters(), self.grads):
            p.grad = None if g is None else g.to(p.device, copy=True)
        for o, saved in zip((*world.optimizers, *world.others), (*self.optimizers, *self.others)):
            o.load_state_dict(clone(saved))
        for m, mode in zip(world.model.modules(), self.training):
            m.training = mode

    def nbytes(self) -> int:
        total = 0

        def add(x: Any) -> Any:
            nonlocal total
            total += x.nbytes if isinstance(x, torch.Tensor) else 0
            return x

        tree_map(add, (self.tensors, self.grads, self.optimizers, self.others))
        return total


Settings = list[list[dict[str, Any]]]
"""Learning rates, betas and so on, per optimizer and parameter group."""


def settings(world: World) -> Settings:
    """Training scripts change these between steps, so they are recorded with every step."""
    return [
        [
            {k: copy.copy(v) for k, v in g.items() if k != "params" and not isinstance(v, torch.Tensor)}
            for g in o.param_groups
        ]
        for o in world.optimizers
    ]


def apply_settings(world: World, saved: Settings) -> None:
    for o, groups in zip(world.optimizers, saved):
        for g, values in zip(o.param_groups, groups):
            g.update(copy.deepcopy(values))


@dataclass(frozen=True)
class Record:
    """One step as it happened: what went in, and what came out."""

    step: int
    batch: Batch
    dice: Dice
    settings: Settings
    loss: float
