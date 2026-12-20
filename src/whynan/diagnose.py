"""Works out why training failed, by experiment.

Each question below is answered by replaying recorded steps with one thing changed. A cause is only named if
changing it makes the failure go away, and what is left unchanged does not.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from statistics import median
from typing import Literal

import torch

from .replay import (
    Outcome,
    Player,
    Run,
    batch_size,
    clip_gradients,
    full_precision,
    out_of_range,
    scale_learning_rate,
    select,
    settings_in_range,
    transplant,
)
from .state import Record, Snapshot
from .trace import Event, Tracer

Cause = Literal["data", "chance", "precision", "learning rate", "instability", "interference", "unknown"]
ENCORE = 12  # steps to keep going after the point of failure, to see whether a change really helps


@dataclass(frozen=True)
class Experiment:
    question: str
    answer: str
    survived: bool


@dataclass
class Report:
    step: int
    """The step that failed."""
    symptom: str
    cause: Cause = "unknown"
    summary: str = ""
    advice: str = ""
    culprit: int | None = None
    """The step whose batch or settings did the damage. Not always the step that failed."""
    examples: tuple[int, ...] = ()
    """Examples of the culprit's batch that are enough to cause the failure."""
    origin: Event | None = None
    chain: list[Event] = field(default_factory=list)
    experiments: list[Experiment] = field(default_factory=list)
    replayed: int = 0

    def __str__(self) -> str:
        out = [f"step {self.step} failed: {self.symptom}", "", f"Cause: {self.summary}"]
        if self.origin:
            out += ["", "First bad number", f"  {self.origin.explain()}"]
            where = "  ".join(
                x for x in (f"in {self.origin.module}" if self.origin.module else "", self.origin.line) if x
            )
            out += [f"  {where}"] if where else []
        if self.experiments:
            width = max(len(e.question) for e in self.experiments)
            out += ["", f"Experiments ({self.replayed} steps replayed)"]
            out += [f"  {'ok  ' if e.survived else 'FAIL'} {e.question:{width}s}  {e.answer}" for e in self.experiments]
        if self.advice:
            out += ["", f"Try: {self.advice}"]
        return "\n".join(out)


def _smallest(items: Sequence[int], fails: Callable[[Sequence[int]], bool], budget: int = 60) -> tuple[int, ...]:
    """A minimal subset that still fails (Zeller's delta debugging)."""
    current, parts, tried = list(items), 2, 0
    while len(current) > 1 and tried < budget:
        size = math.ceil(len(current) / parts)
        chunks = [current[i : i + size] for i in range(0, len(current), size)]
        for chunk in chunks:
            tried += 1
            if fails(chunk):
                current, parts = chunk, 2
                break
        else:
            for chunk in chunks if len(chunks) > 2 else []:
                rest = [i for i in current if i not in chunk]
                tried += 1
                if fails(rest):
                    current, parts = rest, max(parts - 1, 2)
                    break
            else:
                if parts >= len(current):
                    break
                parts = min(len(current), parts * 2)
    return tuple(current)


def _steps(n: int) -> str:
    return f"{n} step{'s' * (n != 1)}"


class Detective:
    """Holds the evidence for one failure."""

    def __init__(self, player: Player, start: Snapshot, records: Sequence[Record], half_precision: bool) -> None:
        self.player, self.world, self.start = player, player.world, start
        self.records, self.half = list(records), half_precision
        self.notes: list[Experiment] = []
        self.batch_matters = self.unlucky = False
        self.wrong_settings: list[tuple[str, object, object]] = []

    # -- small experiments -------------------------------------------------------------------------------
    def note(self, question: str, answer: str, survived: bool) -> bool:
        self.notes.append(Experiment(question, answer, survived))
        return survived

    def state_before(self, step: int) -> Snapshot:
        """The model as it was just before ``step``."""
        self.player.play(self.start, [r for r in self.records if r.step < step])
        return Snapshot.take(self.world, step, None)

    def try_batch(self, state: Snapshot, settings: Record, batch: object = None) -> Outcome:
        state.put_back(self.world)
        return self.player.once(settings, batch)

    def whole_run(self, change: object = None, skip: Sequence[int] = ()) -> Run:
        """The recorded steps, and then some of them again: surviving has to mean more than reaching the point where
        the recording stops."""
        encore = [r for r in self.records if r.step not in skip and r.step < self.failed.step][:ENCORE]
        return self.player.play(self.start, [*self.records, *encore], change, skip)  # type: ignore[arg-type]

    def verdict(self, question: str, run: Run) -> bool:
        f = run.failed
        n = len(run.outcomes)
        return self.note(
            question,
            f"survives all {_steps(n)}"
            if f is None
            else f"fails {'again' if f.step == self.failed.step else f'at step {f.step}'}",
            f is None,
        )

    # -- the investigation -------------------------------------------------------------------------------
    def investigate(self, symptom: str) -> Report:
        report = Report(self.records[-1].step, symptom)
        first = self.player.play(self.start, self.records)
        failure = first.failed
        differs = next(
            (
                o
                for o, r in zip(first.outcomes, self.records)
                if o.loss != r.loss and not (math.isnan(o.loss) and math.isnan(r.loss))
            ),
            None,
        )
        if failure is None or (differs and differs.step < failure.step):
            again = self.player.play(self.start, self.records)
            repeatable = [o.loss for o in again.outcomes if not math.isnan(o.loss)] == [
                o.loss for o in first.outcomes if not math.isnan(o.loss)
            ]
            if failure is None and repeatable and differs:
                return self._interference(report, differs.step)
            if failure is None:
                self.note("the same steps again", "no failure", True)
                report.summary = "not found. Replaying the same steps does not fail, " + (
                    "so the failure did not come from them."
                    if repeatable
                    else "and the replay itself gives different losses each time: the step function is not deterministic."
                )
                report.experiments = self.notes
                report.replayed = self.player.replayed
                return report
        assert failure is not None
        self.failed, report.step = failure, failure.step
        if failure.bad and failure.bad.startswith("raised"):
            report.symptom = failure.bad
        elif failure.bad not in ("loss", "spike"):
            report.symptom = f"the {failure.bad} stopped being finite"
        same = sum(
            o.loss == r.loss or (math.isnan(o.loss) and math.isnan(r.loss))
            for o, r in zip(first.outcomes, self.records)
        )
        self.note(
            "nothing changed", f"fails again; {same} of {len(first.outcomes)} losses identical to the last bit", False
        )

        record = next(r for r in self.records if r.step == failure.step)
        before = self.state_before(failure.step)
        report.origin, report.chain = self._trace(before, record)

        earlier = [r for r in self.records if r.step < failure.step]
        others = earlier[:: max(1, len(earlier) // 3)][:3]
        healthy = sum(self.try_batch(before, o).bad is None for o in others)
        if others:
            self.note("other batches, same weights", f"{healthy} of {len(others)} work", healthy == len(others))
        weights_fine = healthy == len(others) if others else True

        if weights_fine:
            self._blame_batch(report, before, record, earlier)
        else:
            self._blame_weights(report, first, others)
        self._general_remedies(report, first)
        self._conclude(report, first)
        before.put_back(self.world)  # leave the model as it was before anything went wrong
        report.experiments, report.replayed = self.notes, self.player.replayed
        return report

    def _interference(self, report: Report, step: int) -> Report:
        self.note("the same steps again", f"no failure; the losses differ from step {step} on", True)
        report.cause, report.culprit = "interference", step
        report.summary = (
            f"something outside the training step. Replaying every step from {self.start.step} reproduces the recorded losses to the last bit "
            f"until step {step}, and then does not. Before that loss was computed, the model or the optimizer was changed by something that is not part of the step."
        )
        report.advice = "look for code that touches the weights between steps (loading, averaging, evaluation, another process), or a hardware fault."
        self.start.put_back(self.world)
        self.player.play(self.start, [r for r in self.records if r.step < step])
        report.experiments, report.replayed = self.notes, self.player.replayed
        return report

    def _trace(self, before: Snapshot, record: Record) -> tuple[Event | None, list[Event]]:
        before.put_back(self.world)
        tracer = Tracer(self.world, batch_size(record.batch))
        outcome = self.player.once(record, during=tracer.watching())
        if outcome.bad != self.failed.bad:
            raise RuntimeError(
                f"whynan: watching the step changed it ({outcome.bad!r} instead of {self.failed.bad!r}); please report this"
            )
        found = tracer.origin()
        return found if found else (None, [])

    def _blame_batch(self, report: Report, before: Snapshot, record: Record, earlier: list[Record]) -> None:
        """The weights work with other data. Is it the whole batch, or a few examples?"""
        report.culprit = record.step
        if earlier:
            old = self.try_batch(self.start, record).bad is None
            self.note("this batch, weights from the start of the recording", "works" if old else "fails too", old)
            # Dropout, augmentation, noise: perhaps the batch was fine and the draw was not.
            draws = earlier[-5:]
            lucky = sum(self.try_batch(before, replace(record, dice=r.dice)).bad is None for r in draws)
            self.unlucky = lucky > len(draws) / 2
            if lucky:
                self.note("this batch, other random numbers", f"{lucky} of {len(draws)} work", self.unlucky)
            if self.unlucky:
                return
        n = batch_size(record.batch)
        if not n or n == 1:
            return
        # Try parts of the batch. The rest is filled up with examples from a healthy batch, or left out if there
        # is none of the same build.
        donor = next(
            (r.batch for r in reversed(earlier) if transplant(record.batch, r.batch, range(n)) is not None), None
        )

        def fails(keep: Sequence[int]) -> bool:
            part = select(record.batch, keep) if donor is None else transplant(record.batch, donor, keep)
            return self.try_batch(before, record, part).resembles(self.failed)

        if not fails(range(n)) or (donor is not None and fails([])):
            return
        guilty: set[int] = set()
        while len(guilty) <= n // 2:  # there may be several, each sufficient on its own: collect them one by one
            rest = [i for i in range(n) if i not in guilty]
            if not fails(rest):
                break
            guilty |= set(_smallest(rest, fails))
        else:
            return  # it is the batch as a whole
        report.examples = tuple(sorted(guilty))
        names = ", ".join(map(str, report.examples[:6])) + (", …" if len(guilty) > 6 else "")
        how = "without" if donor is None else "with a replacement for"
        self.note(f"this batch {how} example{'s' * (len(guilty) > 1)} {names}", "works", True)

    def _blame_weights(self, report: Report, first: Run, others: list[Record]) -> None:
        """Every batch fails, so the weights were ruined earlier. After which step?"""
        good, steps = 0, [r for r in self.records if r.step < self.failed.step]

        def ruined(after: int) -> bool:
            """Whether the weights are unusable once the first ``after`` steps have been taken."""
            state = self.state_before(steps[after].step if after < len(steps) else self.failed.step)
            return sum(self.try_batch(state, o).bad is not None for o in others) > len(others) / 2

        if ruined(0):
            self.note(
                "any batch, weights from the start of the recording",
                "fails: the damage is older than the recording",
                False,
            )
            return
        bad = len(steps)
        while bad - good > 1:
            middle = (good + bad) // 2
            good, bad = (good, middle) if ruined(middle) else (middle, bad)
        guilty = steps[bad - 1]
        report.culprit = guilty.step
        self.note(
            "the last step after which the weights still work", f"step {steps[good - 1].step}" if good else "none", True
        )
        # Same step, same learning rate, other data: is it what was learned from, or how?
        state = self.state_before(guilty.step)
        stand_in = next((o for o in others if o.step != guilty.step), others[0])
        self.try_batch(state, guilty, stand_in.batch)
        after = Snapshot.take(self.world, guilty.step + 1, None)
        fine = all(self.try_batch(after, o).bad is None for o in others)
        self.batch_matters = fine
        self.note(
            f"step {guilty.step} with another batch",
            "the weights stay usable" if fine else "ruins the weights as well",
            fine,
        )

    def _general_remedies(self, report: Report, first: Run) -> None:
        norms = [
            o.grad_norm for o in first.outcomes if o.grad_norm is not None and math.isfinite(o.grad_norm) and not o.bad
        ]
        self.remedies = {}
        if report.culprit is not None:
            self.remedies["skip"] = self.verdict(
                f"skipping step {report.culprit}", self.whole_run(skip=[report.culprit])
            )
        if norms:
            limit = float(f"{median(norms):.2g}")
            self.remedies["clip"] = self.verdict(
                f"clipping gradients at {limit:g}, their median", self.whole_run(clip_gradients(limit))
            )
            self.remedies["lr"] = self.verdict("a tenth of the learning rate", self.whole_run(scale_learning_rate(0.1)))
        if self.half:
            self.remedies["fp32"] = self.verdict("full precision", self.whole_run(full_precision))
        failing = next(r for r in self.records if r.step == self.failed.step)
        self.wrong_settings = out_of_range(failing.settings)
        if self.wrong_settings:
            fixes = ", ".join(f"{k} {fixed}" for k, _, fixed in self.wrong_settings)
            self.remedies["settings"] = self.verdict(
                f"optimizer settings in range ({fixes})", self.whole_run(settings_in_range)
            )

    def _conclude(self, report: Report, first: Run) -> None:
        r = self.remedies
        step, n = report.culprit, len(report.examples)
        history = [o for o in first.outcomes if o.lr is not None]
        at = next((i for i, o in enumerate(history) if o.step == step), None)
        usual = median(o.lr for o in history[:at]) if at else None  # type: ignore[type-var]
        spike = at is not None and usual and history[at].lr > 5 * usual  # type: ignore[operator]
        which = (
            f"example{'s' * (n > 1)} {', '.join(map(str, report.examples[:6]))}{', …' if n > 6 else ''} of "
            if n
            else ""
        )

        if r.get("settings"):
            report.cause = "instability"
            wrong = "; ".join(f"{k} is {v}" for k, v, _ in self.wrong_settings)
            report.summary = (
                f"an optimizer setting out of range: {wrong}. With "
                + ", ".join(f"{k} {fixed}" for k, _, fixed in self.wrong_settings)
                + " the same steps survive."
            )
            report.advice = (
                "find where that setting is changed: an optimizer's constructor would have refused the value."
            )
        elif r.get("fp32") and not (r.get("clip") and r.get("lr")):
            report.cause = "precision"
            report.summary = "a number too large for half precision. The same steps survive in float32" + (
                f". It is set off by {which}batch {step}." if n else "."
            )
            report.advice = "keep the operation above in float32 (torch.autocast(enabled=False) around it), use bfloat16, or scale its inputs down."
        elif self.unlucky:
            report.cause = "chance"
            report.summary = f"the random numbers drawn in step {step}, by dropout, augmentation or noise. The same batch on the same weights works with others."
            report.advice = "guard the operation above against what the random part of the step can produce."
        elif spike and not self.batch_matters:
            report.cause = "learning rate"
            report.summary = f"the learning rate, which jumped from {usual:.3g} to {history[at].lr:.3g} at step {step}. The batch is not to blame: any other batch does the same damage."  # type: ignore[index]
            report.advice = "check the learning-rate schedule at that step."
        elif step == self.failed.step and (n or not r.get("lr")):
            report.cause = "data"
            report.summary = f"the data. {which[:1].upper() + which[1:]}{'batch' if n else 'Batch'} {step} break{'' if n > 1 else 's'} the step; everything else works on the same weights."
            report.advice = (
                "look at "
                + (f"{'those examples' if n > 1 else 'that example'}" if n else "that batch")
                + ", and guard the operation above against such input."
            )
        elif step != self.failed.step and self.batch_matters and r.get("skip"):
            report.cause = "data"
            report.summary = f"the data, with a delay. Batch {step} ruined the weights, {_steps(self.failed.step - step)} before the failure showed. Any other batch in its place would have been fine."  # type: ignore[operator]
            report.advice = "look at that batch" + (
                "; clipping gradients also prevents the damage." if r.get("clip") else "."
            )
        elif r.get("lr") or r.get("clip"):
            report.cause = "instability"
            report.summary = (
                "unstable optimisation. No single batch is to blame, and "
                + ("a lower learning rate" if r.get("lr") else "gradient clipping")
                + " prevents the failure."
            )
            report.advice = "lower the learning rate, warm it up more slowly, or clip gradients."
        elif r.get("fp32"):
            report.cause = "precision"
            report.summary = "half precision. The same steps survive in float32."
            report.advice = "use bfloat16, or keep the operation above in float32."
        else:
            report.summary = "not found. None of the changes below prevents the failure."
            report.advice = "record a longer history (every=...), since the damage may be older than the recording."


def uses_half_precision(model: torch.nn.Module, saw_autocast: bool) -> bool:
    return saw_autocast or any(p.dtype in (torch.float16, torch.bfloat16) for p in model.parameters())
