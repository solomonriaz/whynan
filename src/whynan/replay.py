"""Runs recorded steps again, exactly as they were or with something changed."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any

import torch
from torch.utils._pytree import tree_flatten, tree_map

from .state import Batch, Record, Settings, Snapshot, Step, World, apply_settings

Change = Callable[[World], AbstractContextManager[Any]]


# -- what can be changed ---------------------------------------------------------------------------------
def _before_update(
    world: World,
    hook: Callable[[torch.optim.Optimizer], None],
    after: Callable[[torch.optim.Optimizer], None] | None = None,
) -> Iterator[None]:
    handles = [o.register_step_pre_hook(lambda opt, a, k: hook(opt)) for o in world.optimizers]
    if after:
        handles += [o.register_step_post_hook(lambda opt, a, k: after(opt)) for o in world.optimizers]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def clip_gradients(limit: float) -> Change:
    @contextmanager
    def change(world: World) -> Iterator[None]:
        def clip(opt: torch.optim.Optimizer) -> None:
            torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"] if p.grad is not None], limit
            )

        yield from _before_update(world, clip)

    return change


def scale_learning_rate(factor: float) -> Change:
    @contextmanager
    def change(world: World) -> Iterator[None]:
        kept: dict[int, list[Any]] = {}

        def lower(opt: torch.optim.Optimizer) -> None:
            kept[id(opt)] = [g["lr"] for g in opt.param_groups]
            for g in opt.param_groups:
                g["lr"] = g["lr"] * factor

        def back(opt: torch.optim.Optimizer) -> None:
            for g, lr in zip(opt.param_groups, kept[id(opt)]):
                g["lr"] = lr

        yield from _before_update(world, lower, back)

    return change


def _repaired(key: str, value: Any) -> Any:
    """A value in range for an optimizer setting, or None if ``value`` is in range already. Setting a param group's
    entries directly bypasses the checks that the optimizer's constructor makes."""
    if key == "momentum" and isinstance(value, (int, float)) and not 0 <= value < 1:
        return 0.9
    if key == "betas" and isinstance(value, (tuple, list)) and not all(0 <= b < 1 for b in value):
        return type(value)(b if 0 <= b < 1 else d for b, d in zip(value, (0.9, 0.999)))
    if key in ("lr", "eps", "weight_decay") and isinstance(value, (int, float)) and value < 0:
        return 0.0 if key == "weight_decay" else -value
    return None


def out_of_range(saved: Settings) -> list[tuple[str, Any, Any]]:
    """Optimizer settings that no optimizer can work with, as (name, value, value in range), each named once."""
    found: dict[str, tuple[str, Any, Any]] = {}
    for groups in saved:
        for g in groups:
            for k, v in g.items():
                fixed = _repaired(k, v)
                if fixed is not None:
                    found.setdefault(k, (k, v, fixed))
    return list(found.values())


@contextmanager
def settings_in_range(world: World) -> Iterator[None]:
    """Every optimizer setting that is out of range replaced, for the update only, by a usual value."""
    kept: dict[int, list[dict[str, Any]]] = {}

    def repair(opt: torch.optim.Optimizer) -> None:
        kept[id(opt)] = []
        for g in opt.param_groups:
            old = {k: v for k, v in g.items() if k != "params" and _repaired(k, v) is not None}
            kept[id(opt)].append(old)
            g.update({k: _repaired(k, v) for k, v in old.items()})

    def back(opt: torch.optim.Optimizer) -> None:
        for g, old in zip(opt.param_groups, kept[id(opt)]):
            g.update(old)

    yield from _before_update(world, repair, back)


@contextmanager
def full_precision(world: World) -> Iterator[None]:
    """float32 everywhere: autocast does nothing, and half-precision weights are widened."""
    halves = [p for p in world.tensors() if p.dtype in (torch.float16, torch.bfloat16)]
    kinds = [p.dtype for p in halves]
    enter, leave = torch.autocast.__enter__, torch.autocast.__exit__
    skipped: list[bool] = []

    def no_enter(self: torch.autocast) -> torch.autocast:
        off = self.fast_dtype in (torch.float16, torch.bfloat16)
        skipped.append(off)
        return self if off else enter(self)

    def no_exit(self: torch.autocast, *a: Any) -> Any:
        return None if skipped.pop() else leave(self, *a)

    torch.autocast.__enter__, torch.autocast.__exit__ = no_enter, no_exit  # type: ignore[method-assign]
    for p in halves:
        p.data = p.data.float()
    try:
        yield
    finally:
        torch.autocast.__enter__, torch.autocast.__exit__ = enter, leave  # type: ignore[method-assign]
        for p, kind in zip(halves, kinds):
            p.data = p.data.to(kind)
            if p.grad is not None:
                p.grad = None


# -- batches ---------------------------------------------------------------------------------------------
def batch_size(batch: Batch) -> int | None:
    """Number of examples, if every tensor in the batch agrees on its first dimension."""
    sizes = {t.shape[0] if t.dim() else None for t in tree_flatten(batch)[0] if isinstance(t, torch.Tensor)}
    return sizes.pop() if len(sizes) == 1 else None


def _per_example(x: Any, n: int) -> bool:
    if isinstance(x, torch.Tensor):
        return x.dim() > 0 and x.shape[0] == n
    return isinstance(x, list) and len(x) == n and not any(isinstance(v, (torch.Tensor, dict, list, tuple)) for v in x)


def select(batch: Batch, examples: Sequence[int]) -> Batch:
    """The batch with only these examples."""
    n = batch_size(batch) or -1

    def pick(x: Any) -> Any:
        if _per_example(x, n):
            return (
                x[torch.as_tensor(list(examples), device=x.device)]
                if isinstance(x, torch.Tensor)
                else [x[i] for i in examples]
            )
        if isinstance(x, dict):
            return {k: pick(v) for k, v in x.items()}
        return type(x)(map(pick, x)) if type(x) in (list, tuple) else x

    return pick(batch)


def transplant(batch: Batch, donor: Batch, keep: Sequence[int]) -> Batch | None:
    """``batch`` with every example except ``keep`` replaced by the donor's. Unlike leaving examples out, this keeps
    the size of the batch, on which batch norm and averages depend. None if the two are not built alike."""
    n = batch_size(batch)
    if not n or batch_size(donor) != n:
        return None
    kept = set(keep)

    def mix(x: Any, y: Any) -> Any:
        if type(x) is not type(y):
            raise ValueError
        if _per_example(x, n):
            if isinstance(x, list):
                return [a if i in kept else b for i, (a, b) in enumerate(zip(x, y))]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError
            z = y.clone()
            z[list(keep)] = x[list(keep)]
            return z
        if isinstance(x, dict):
            return {k: mix(v, y[k]) for k, v in x.items()}
        return type(x)(mix(a, b) for a, b in zip(x, y, strict=True)) if type(x) in (list, tuple) else x

    try:
        return mix(batch, donor)
    except (ValueError, KeyError):
        return None


# -- replaying -------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Outcome:
    """What one replayed step did."""

    step: int
    loss: float
    grad_norm: float | None
    lr: float | None
    bad: str | None
    """What went wrong first: "loss", "gradients" or "weights" became non-finite, "spike", or "raised ..."."""

    def resembles(self, other: Outcome) -> bool:
        """Whether this is the same kind of failure. Taking a batch apart can cause new ones."""
        if self.bad is None or other.bad is None:
            return False
        mine, theirs = (o.bad.startswith("raised") for o in (self, other))  # type: ignore[union-attr]
        return mine == theirs and (not mine or self.bad.split(":")[0] == other.bad.split(":")[0])


@dataclass
class Run:
    outcomes: list[Outcome] = field(default_factory=list)

    @property
    def failed(self) -> Outcome | None:
        return next((o for o in self.outcomes if o.bad), None)


def loss_value(result: Any) -> float:
    """The loss in whatever a step function returns: a number, a tensor, or a tuple or dict containing it."""
    if isinstance(result, dict):
        result = result.get("loss", next(iter(result.values()), None))
    elif isinstance(result, (tuple, list)):
        result = result[0] if result else None
    if isinstance(result, torch.Tensor):
        return float(result.detach().float().mean())
    if result is None:
        raise TypeError("the step function has to return the loss")
    return float(result)


class Player:
    """Re-executes recorded steps on the live model and optimizer."""

    def __init__(self, world: World, step: Step, limit: float = math.inf) -> None:
        """limit: a loss above this counts as a failure."""
        self.world, self.step, self.limit = world, step, limit
        self.replayed = 0

    def _finite(self, tensors: Iterator[torch.Tensor]) -> bool:
        floats = [t for t in tensors if t.is_floating_point() and t.numel()]
        return all(bool(torch.isfinite(t).all()) for t in floats)

    def once(
        self, record: Record, batch: Batch | None = None, during: AbstractContextManager[Any] | None = None
    ) -> Outcome:
        """One step from the present state, with the random numbers it had."""
        self.replayed += 1
        norms: list[float] = []
        rates: list[float] = []
        broken = False
        raised: Exception | None = None
        bad: str | None

        def inspect(opt: torch.optim.Optimizer, args: Any, kwargs: Any) -> None:
            nonlocal broken
            rates.extend(float(g["lr"]) for g in opt.param_groups)
            grads = [p.grad for g in opt.param_groups for p in g["params"] if p.grad is not None]
            if grads:
                norms.append(float(torch.stack([g.detach().float().norm().cpu() for g in grads]).norm()))
                broken |= not self._finite(iter(grads))

        hooks = [o.register_step_pre_hook(inspect) for o in self.world.optimizers]
        apply_settings(self.world, record.settings)
        record.dice.put_back()
        given = record.batch if batch is None else batch
        loss = math.nan
        try:
            with during or nullcontext():
                loss = loss_value(self.step(tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, given)))
        except TypeError as e:
            if "has to return the loss" in str(e):
                raise
            raised = e
        except Exception as e:
            raised = e
        finally:
            for h in hooks:
                h.remove()
        if raised is not None:
            bad = f"raised {type(raised).__name__}: {str(raised).splitlines()[0][:120] if str(raised) else ''}"
        elif broken:
            bad = "loss" if not math.isfinite(loss) else "gradients"
        elif not math.isfinite(loss):
            bad = "loss"
        elif loss > self.limit:
            bad = "spike"
        else:
            bad = None if self._finite(self.world.tensors()) else "weights"
        return Outcome(record.step, loss, max(norms) if norms else None, max(rates) if rates else None, bad)

    def play(
        self,
        start: Snapshot,
        records: Sequence[Record],
        change: Change | None = None,
        skip: Sequence[int] = (),
        stop_at_failure: bool = True,
    ) -> Run:
        """Replays records from a snapshot, optionally with a change in force or some steps left out."""
        start.put_back(self.world)
        run = Run()
        with change(self.world) if change else nullcontext():
            for r in records:
                if r.step in skip:
                    continue
                o = self.once(r)
                run.outcomes.append(o)
                if o.bad and stop_at_failure:
                    break
        return run
