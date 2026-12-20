import math
import random

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import whynan
from whynan.diagnose import _smallest
from whynan.replay import (
    Player,
    batch_size,
    clip_gradients,
    full_precision,
    loss_value,
    out_of_range,
    scale_learning_rate,
    select,
    settings_in_range,
    transplant,
)
from whynan.state import Dice, Record, Snapshot, World, settings
from whynan.trace import Tracer


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.drop, self.norm, self.b = nn.Linear(5, 16), nn.Dropout(0.3), nn.BatchNorm1d(16), nn.Linear(16, 1)

    def forward(self, x):
        return self.b(self.norm(self.drop(torch.relu(self.a(x))))).squeeze(1)


class Run:
    """A training run whose batches can be tampered with."""

    def __init__(self, seed=0, opt=torch.optim.Adam, lr=1e-2, loss=None, schedule=False):
        torch.manual_seed(seed)
        self.model = Net()
        self.opt = opt(self.model.parameters(), lr)
        self.sched = torch.optim.lr_scheduler.StepLR(self.opt, 10, 0.9) if schedule else None
        self.loss = loss or (lambda m, b: F.mse_loss(m(b[0]), torch.log(b[1])))

    def step(self, batch):
        self.opt.zero_grad()
        loss = self.loss(self.model, batch)
        loss.backward()
        self.opt.step()
        if self.sched:
            self.sched.step()
        return loss

    def batch(self, n=16):
        x = torch.randn(n, 5)
        return x, torch.exp(x[:, 0])

    def watched(self, **kw):
        return whynan.watch(self.step, self.model, self.opt, also=[self.sched] if self.sched else [], **kw)


def weights(model):
    return [t.clone() for t in (*model.parameters(), *model.buffers())]


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


# -- exactness: everything else rests on this ------------------------------------------------------------
@pytest.mark.parametrize(
    "opt",
    [
        torch.optim.Adam,
        torch.optim.AdamW,
        lambda p, lr: torch.optim.SGD(p, lr, momentum=0.9),
        torch.optim.RMSprop,
        torch.optim.Adagrad,
    ],
)
def test_replay_is_exact_to_the_last_bit(opt):
    """Dropout, batch-norm statistics, optimizer state and a schedule all have to come back."""
    run = Run(opt=opt, schedule=True)
    w = run.watched(every=10)
    for _ in range(37):
        w(run.batch())
    end, losses = weights(run.model), [r.loss for r in w.records]
    out = Player(w.world, run.step).play(w.snapshots[0], list(w.records))
    assert [o.loss for o in out.outcomes] == losses and not out.failed
    assert same(weights(run.model), end)


def test_watching_does_not_change_training():
    plain, watched = Run(schedule=True), Run(schedule=True)
    w = watched.watched(every=7)
    for k in range(30):
        torch.manual_seed(100 + k)
        a = plain.step(plain.batch())
        torch.manual_seed(100 + k)
        b = w(watched.batch())
        assert torch.equal(a, b)
    assert same(weights(plain.model), weights(watched.model))


def test_history_is_bounded_and_long_enough():
    run = Run()
    w = run.watched(every=10)
    for _ in range(95):
        w(run.batch())
    steps = [r.step for r in w.records]
    assert steps == list(range(w.snapshots[0].step, 95)) and 10 <= len(steps) <= 20 and w.nbytes() > 0


def test_batches_are_kept_as_they_were():
    run = Run(
        loss=lambda m, b: (b[0].mul_(0), F.mse_loss(m(b[0]), torch.log(b[1])))[1]
    )  # a step that destroys its input
    w = run.watched()
    batch = run.batch()
    before = batch[0].clone()
    w(batch)
    assert torch.equal(w.records[0].batch[0], before)


def test_settings_changed_between_steps_are_replayed():
    run = Run()
    w = run.watched(every=50)
    for k in range(20):
        run.opt.param_groups[0]["lr"] = 0.01 / (k + 1)
        w(run.batch())
    end = weights(run.model)
    Player(w.world, run.step).play(w.snapshots[0], list(w.records))
    assert same(weights(run.model), end)


# -- changes ---------------------------------------------------------------------------------------------
def record(run, batch):
    world = World(run.model, [run.opt])
    return world, Record(0, batch, Dice.now(), settings(world), 0.0)


def test_changes_are_temporary():
    run = Run(opt=torch.optim.SGD, lr=0.5)
    world, r = record(run, run.batch())
    start, player = Snapshot.take(world, 0), Player(world, run.step)
    moved = {}
    for name, change in (("none", None), ("tenth", scale_learning_rate(0.1)), ("clip", clip_gradients(1e-3))):
        player.play(start, [r], change)
        moved[name] = (
            sum(float((a.detach() - b).norm() ** 2) for a, b in zip(run.model.parameters(), start.tensors)) ** 0.5
        )
        assert run.opt.param_groups[0]["lr"] == 0.5
    assert moved["tenth"] == pytest.approx(moved["none"] / 10, rel=1e-3)
    assert moved["clip"] == pytest.approx(0.5e-3, rel=1e-2)
    player.play(start, [r])
    assert not run.opt._optimizer_step_pre_hooks and not run.opt._optimizer_step_post_hooks


def test_settings_out_of_range_are_found_and_repaired_for_the_update_only():
    assert out_of_range([[{"lr": 0.1, "momentum": 0.9, "betas": (0.9, 0.999), "eps": 1e-8}]]) == []
    found = out_of_range([[{"momentum": 1.6, "lr": 0.1}, {"momentum": 1.6}], [{"betas": (0.9, 1.2), "eps": -1e-8}]])
    assert found == [("momentum", 1.6, 0.9), ("betas", (0.9, 1.2), (0.9, 0.999)), ("eps", -1e-8, 1e-8)]

    ends = {}
    for momentum, change in ((1.6, settings_in_range), (0.9, None), (1.6, None)):
        run = Run(opt=torch.optim.SGD, lr=0.1)
        run.opt.param_groups[0]["momentum"] = momentum
        torch.manual_seed(1)
        batches = [run.batch(), run.batch()]
        world = World(run.model, [run.opt])
        rs = [Record(i, b, Dice.now(), settings(world), 0.0) for i, b in enumerate(batches)]
        Player(world, run.step).play(Snapshot.take(world, 0), rs, change)
        assert run.opt.param_groups[0]["momentum"] == momentum
        ends[(momentum, change is None)] = weights(run.model)
    assert same(ends[(1.6, False)], ends[(0.9, True)]) and not same(ends[(1.6, False)], ends[(1.6, True)])


def test_full_precision_switches_autocast_off_and_back_on():
    x, seen = torch.ones(2, 2), []
    world = World(nn.Linear(2, 2), [])
    for context in (full_precision(world), None):
        if context:
            with context, torch.autocast("cpu", torch.bfloat16):
                seen.append((x @ x).dtype)
        else:
            with torch.autocast("cpu", torch.bfloat16):
                seen.append((x @ x).dtype)
    assert seen == [torch.float32, torch.bfloat16]


def test_batches_of_any_structure():
    batch = {
        "x": torch.arange(6).view(3, 2),
        "names": ["a", "b", "c"],
        "nested": [torch.tensor([7, 8, 9])],
        "scale": 2.0,
    }
    assert batch_size(batch) == 3
    part = select(batch, [2, 0])
    assert (
        part["x"].tolist() == [[4, 5], [0, 1]]
        and part["names"] == ["c", "a"]
        and part["nested"][0].tolist() == [9, 7]
        and part["scale"] == 2.0
    )
    assert batch_size((torch.ones(3), torch.ones(4))) is None
    donor = {"x": -batch["x"], "names": ["d", "e", "f"], "nested": [torch.tensor([0, 0, 0])], "scale": 3.0}
    mixed = transplant(batch, donor, [1])
    assert (
        mixed["x"].tolist() == [[0, -1], [2, 3], [-4, -5]]
        and mixed["names"] == ["d", "b", "f"]
        and mixed["nested"][0].tolist() == [0, 8, 0]
    )
    assert transplant(batch, {"x": torch.ones(3, 9)}, [1]) is None


def test_losses_come_in_many_shapes():
    for x in (
        2,
        2.0,
        torch.tensor(2.0),
        torch.tensor([1.0, 3.0]),
        (torch.tensor(2.0), "aux"),
        {"accuracy": 1, "loss": 2.0},
    ):
        assert loss_value(x) == 2
    with pytest.raises(TypeError, match="return the loss"):
        loss_value(None)


def test_smallest_failing_subset():
    r = random.Random(0)
    for _ in range(50):
        n = r.randint(1, 40)
        need = set(r.sample(range(n), r.randint(1, min(3, n))))
        assert set(_smallest(range(n), lambda keep, need=need: need <= set(keep), budget=10_000)) == need


# -- whole investigations ----------------------------------------------------------------------------------
def failing(run, tamper=lambda n, b: b, steps=200, between=lambda n: None, **kw):
    w = run.watched(**{"every": 40, **kw})
    for n in range(steps):
        try:
            w(tamper(n, run.batch()))
        except whynan.TrainingFailed as e:
            return e.report, w
        between(n)
    raise AssertionError("nothing went wrong")


def test_a_bad_example_is_singled_out():
    def tamper(n, b):
        if n == 77:
            b[1][[3, 11]] = -1.0
        return b

    run = Run()
    report, _ = failing(run, tamper)
    assert (report.cause, report.step, report.culprit, report.examples) == ("data", 77, 77, (3, 11))
    assert (
        report.origin.explain() == "log of -1"
        and report.origin.examples == (3, 11)
        and "test_whynan.py" in report.origin.line
    )
    text = str(report)
    assert "Examples 3, 11 of batch 77" in text and "log of -1" in text
    # The model is as it was before step 77, so training can go on.
    assert all(t.isfinite().all() for t in weights(run.model))
    assert math.isfinite(float(run.step(run.batch())))


def test_failures_in_the_backward_pass_point_to_the_forward_line():
    def distance(m, b):
        return torch.sqrt((m.a(b[0]) - m.a(b[0] * b[1][:, None])).pow(2).sum(1)).mean()  # zero distance: no gradient

    def tamper(n, b):
        if n == 50:
            b[1][5] = 1.0
        return b

    report, _ = failing(Run(loss=distance), tamper)
    assert (report.cause, report.examples, report.symptom) == ("data", (5,), "the gradients stopped being finite")
    assert report.origin.phase == "backward" and "torch.sqrt" in report.origin.line


def test_the_first_infinity_is_found_even_if_the_first_nan_is_a_gradient():
    """The loss becomes infinite in the forward pass; NaN only appears on the way back."""

    def loss(m, b):
        return -torch.log(torch.softmax(m.a(b[0]) * b[2][:, None], 1)[:, 0]).mean()

    def tamper(n, b):
        scale = torch.ones(16)
        if n == 48:
            scale[7] = 1e4 if run.model.a(b[0])[7].argmax() else -1e4
        return (*b, scale)

    run = Run(loss=loss)
    report, _ = failing(run, tamper)
    assert (
        (report.cause, report.examples) == ("data", (7,))
        and report.origin.explain() == "log of 0"
        and report.origin.phase == "forward"
    )


def test_exceptions_are_investigated_too():
    def tamper(n, b):
        return (b[0], b[1], torch.tensor([0] * 15 + [9 if n == 60 else 1]))

    table = nn.Embedding(2, 1)
    report, _ = failing(
        Run(loss=lambda m, b: F.mse_loss(m(b[0]) + table(b[2]).squeeze(1).detach(), torch.log(b[1]))), tamper
    )
    assert report.symptom.startswith("raised IndexError") and (report.cause, report.examples) == ("data", (15,))


def test_meddling_between_steps_is_dated():
    run = Run()

    def meddle(n):
        if n == 63:
            with torch.no_grad():
                run.model.b.weight[0, 0] += 1e30

    report, _ = failing(run, between=meddle)
    assert (report.cause, report.culprit) == ("interference", 64)


def test_a_setting_out_of_range_is_named():
    """Momentum above one: the velocity grows whatever the learning rate, and no batch is to blame."""
    run = Run(opt=torch.optim.SGD, lr=1e-3)
    run.opt.param_groups[0]["momentum"] = 1.3
    report, _ = failing(run, steps=600)
    assert report.cause == "instability" and "momentum is 1.3" in report.summary
    assert "optimizer settings in range (momentum 0.9)" in str(report)


def test_unlucky_draws_are_not_blamed_on_the_data():
    def loss(m, b):
        r = torch.clamp(torch.rand(()) - 0.02, min=0)
        return F.mse_loss(m(b[0] * r / r), torch.log(b[1]))

    report, _ = failing(Run(loss=loss), steps=600)
    assert report.cause == "chance" and report.origin.explain() == "0 divided by 0"


def test_spikes_can_count_as_failures():
    """Nothing becomes infinite here; one absurd target makes the loss jump."""

    def tamper(n, b):
        if n == 90:
            b[1][4] = math.exp(60)
        return b

    report, _ = failing(Run(), tamper, spike=50.0)
    assert "jumped" in report.symptom and report.origin is None
    assert (report.cause, report.step, report.examples) == ("data", 90, (4,))


def test_steps_with_hidden_state_are_not_trusted():
    """A step that depends on something whynan cannot restore must not lead to a confident answer."""
    count = [0]

    def loss(m, b):
        count[0] += 1
        return F.mse_loss(m(b[0]), torch.log(b[1])) * (math.inf if count[0] == 70 else 1)

    report, _ = failing(Run(loss=loss))
    assert report.cause in ("unknown", "interference")


def test_recordings_can_be_examined_elsewhere(tmp_path):
    def tamper(n, b):
        if n == 55:
            b[1][2] = 0.0
        return b

    run = Run()
    w = run.watched(every=20, on_failure="record", folder=tmp_path)
    with pytest.raises(RuntimeError, match=r"whynan-step55\.pt"):
        for n in range(100):
            w(tamper(n, run.batch()))
    other = Run(seed=9)  # another process would build the model again
    report = whynan.load(tmp_path / "whynan-step55.pt", other.step, other.model, other.opt)
    assert (report.cause, report.culprit, report.examples) == ("data", 55, (2,))


def test_tracing_does_not_change_the_step():
    """A hook that returned a falsy value once replaced the output of the whole model."""
    run = Run()
    world, r = record(run, run.batch())
    start, player = Snapshot.take(world, 0), Player(world, run.step)
    plain = player.play(start, [r]).outcomes[0]
    after = weights(run.model)
    start.put_back(world)
    tracer = Tracer(world, 16)
    assert player.once(r, during=tracer.watching()) == plain and same(weights(run.model), after) and not tracer.events


def test_deliberate_infinities_are_not_blamed():
    def attention(m, b):
        score = (b[0] @ b[0].T).masked_fill(~b[2], -torch.inf)
        return (torch.softmax(score, -1) @ m(b[0])).mean()

    def tamper(n, b):
        keep = torch.tril(torch.ones(16, 16, dtype=torch.bool))
        if n == 45:
            keep[6] = False
        return (*b, keep)

    report, _ = failing(Run(loss=attention), tamper)
    assert report.cause == "data" and "everything is masked out" in report.origin.explain()
