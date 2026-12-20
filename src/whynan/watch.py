"""Keeps just enough history to replay the recent past."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn

from .diagnose import Detective, Report, uses_half_precision
from .replay import Player, loss_value
from .state import Batch, Dice, Record, Snapshot, Step, World, clone, settings


class TrainingFailed(RuntimeError):
    """Training broke down. ``report`` says why. The model and optimizer have been put back to the state before the
    damage, so a caller may catch this, skip ``report.culprit``, and go on."""

    def __init__(self, report: Report) -> None:
        super().__init__(f"\n\n{report}\n")
        self.report = report


class Watched:
    """A training step that remembers. Call it exactly like the original."""

    def __init__(
        self,
        step: Step,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | Sequence[torch.optim.Optimizer],
        also: Sequence[Any] = (),
        every: int = 100,
        spike: float | None = None,
        on_failure: Literal["diagnose", "record"] = "diagnose",
        folder: str | Path = ".",
    ) -> None:
        optimizers = [optimizer] if isinstance(optimizer, torch.optim.Optimizer) else list(optimizer)
        self.step, self.world = step, World(model, optimizers, list(also))
        self.every, self.spike, self.on_failure, self.folder = every, spike, on_failure, Path(folder)
        self.count = 0
        self.snapshots: deque[Snapshot] = deque(maxlen=2)
        self.records: deque[Record] = deque()
        self.recent: deque[float] = deque(maxlen=50)
        self.saw_autocast = False
        self.limit = math.inf

    def __call__(self, batch: Batch) -> Any:
        if self.count % self.every == 0:
            self.snapshots.append(Snapshot.take(self.world, self.count))
            while self.records and self.records[0].step < self.snapshots[0].step:
                self.records.popleft()
        kept, dice, knobs = clone(batch), Dice.now(), settings(self.world)
        enter = torch.autocast.__enter__

        def noticed(ctx: torch.autocast) -> Any:
            self.saw_autocast |= ctx.fast_dtype in (torch.float16, torch.bfloat16)
            return enter(ctx)

        if not self.saw_autocast:
            torch.autocast.__enter__ = noticed  # type: ignore[method-assign]
        problem = None
        try:
            result = self.step(batch)
            loss = loss_value(result)
        except Exception as e:
            problem, loss, result = e, math.nan, None
        finally:
            torch.autocast.__enter__ = enter  # type: ignore[method-assign]
        self.records.append(Record(self.count, kept, dice, knobs, loss))
        self.count += 1
        symptom = self._symptom(loss) if problem is None else f"raised {type(problem).__name__}: {problem}"
        if symptom is None:
            self.recent.append(loss)
            return result
        if self.on_failure == "record":
            path = self.save(self.folder / f"whynan-step{self.count - 1}.pt", symptom)
            raise RuntimeError(
                f"training failed at step {self.count - 1} ({symptom}); the last {len(self.records)} steps are in {path}"
            ) from problem
        raise TrainingFailed(self.diagnose(symptom)) from problem

    def _symptom(self, loss: float) -> str | None:
        if not math.isfinite(loss):
            return f"the loss is {'NaN' if math.isnan(loss) else 'infinite'}"
        if self.spike and len(self.recent) >= 20:
            usual = sorted(self.recent)[len(self.recent) // 2]
            self.limit = self.spike * max(usual, 1e-12)
            if loss > self.limit:
                return f"the loss jumped from about {usual:.3g} to {loss:.3g}"
        return None

    def diagnose(self, symptom: str = "asked to look") -> Report:
        """Investigates the recorded steps. Afterwards the model is as it was before the failure."""
        start = self.snapshots[0]
        records = [r for r in self.records if r.step >= start.step]
        if not records:
            raise RuntimeError("nothing has been recorded yet")
        half = uses_half_precision(self.world.model, self.saw_autocast)
        return Detective(Player(self.world, self.step, self.limit), start, records, half).investigate(symptom)

    def save(self, path: str | Path, symptom: str = "") -> Path:
        """Writes the recording to a file, to be examined elsewhere with :func:`load`."""
        torch.save(
            dict(
                version=1,
                symptom=symptom,
                limit=self.limit,
                snapshot=self.snapshots[0],
                records=list(self.records),
                saw_autocast=self.saw_autocast,
            ),
            path,
        )
        return Path(path)

    def nbytes(self) -> int:
        """Memory held by the recording."""
        batches = sum(
            t.nbytes
            for r in self.records
            for t in torch.utils._pytree.tree_flatten(r.batch)[0]
            if isinstance(t, torch.Tensor)
        )
        return batches + sum(s.nbytes() for s in self.snapshots)


def watch(step: Step, model: nn.Module, optimizer: Any, **options: Any) -> Watched:
    """Wraps a training step. When it fails, the exception says why.

    step: takes a batch, does the forward pass, backward pass and update, and returns the loss.
    also: other things with a ``state_dict`` that the step changes: schedulers, gradient scalers, EMA weights.
    every: steps between snapshots. At least this many steps can be replayed.
    spike: also treat a loss this many times the recent median as a failure.
    on_failure: "diagnose" right away, or "record" to a file in ``folder`` for later.
    """
    return Watched(step, model, optimizer, **options)


def load(path: str | Path, step: Step, model: nn.Module, optimizer: Any, also: Sequence[Any] = ()) -> Report:
    """Diagnoses a recording made by ``on_failure="record"``, given the same step, model and optimizer."""
    data = torch.load(path, weights_only=False)
    w = Watched(step, model, optimizer, also)
    w.snapshots.append(data["snapshot"])
    w.records.extend(data["records"])
    w.saw_autocast, w.limit = data["saw_autocast"], data["limit"]
    return w.diagnose(data["symptom"])
