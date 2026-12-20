"""Finds the operation in which the first bad number was born."""

from __future__ import annotations

import os
import traceback
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from .state import World

TORCH = os.path.dirname(torch.__file__)
HERE = os.path.dirname(__file__)

# Operations that put infinities in place on purpose, usually to mask something out.
DELIBERATE = {
    "masked_fill",
    "masked_fill_",
    "full",
    "full_like",
    "fill_",
    "scalar_tensor",
    "where",
    "new_full",
    "lift_fresh",
}


@dataclass(frozen=True)
class Seen:
    """A tensor in one line."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    low: float
    high: float
    nan: bool
    inf: bool
    has_zero: bool

    @staticmethod
    def of(t: torch.Tensor) -> Seen | None:
        if not t.is_floating_point() or t.is_sparse:
            return None
        t = t.detach()
        if not t.numel():
            return Seen(tuple(t.shape), t.dtype, 0, 0, False, False, False)
        ok = t[torch.isfinite(t)].float()
        low, high = (float(ok.min()), float(ok.max())) if ok.numel() else (0.0, 0.0)
        return Seen(
            tuple(t.shape), t.dtype, low, high, bool(t.isnan().any()), bool(t.isinf().any()), bool((t == 0).any())
        )

    @property
    def finite(self) -> bool:
        return not (self.nan or self.inf)


@dataclass(frozen=True)
class Event:
    """An operation that produced a number that is not finite."""

    op: str
    phase: str
    """"forward", "backward" or "update"."""
    module: str
    line: str
    """The user's own line of code behind it, if it could be found."""
    inputs: tuple[Seen, ...]
    output: Seen
    examples: tuple[int, ...]
    """Examples of the batch whose values are affected, if the output has one row per example."""
    note: str = ""
    cause: int | None = None
    """Index of the earlier event that supplied the bad input."""

    def explain(self) -> str:
        """What happened, in words."""
        x = self.inputs[0] if self.inputs else None
        y = self.inputs[1] if len(self.inputs) > 1 else None
        kind = "NaN" if self.output.nan else "infinity"
        big = f"{self.output.dtype}".removeprefix("torch.")
        op = self.op.rstrip("_")
        if self.note:
            text = self.note
        elif op in ("div", "true_divide") and y and y.has_zero:
            text = "0 divided by 0" if self.output.nan and x and x.has_zero else "division by 0"
        elif op in ("log", "log2", "log10", "log1p") and x and x.finite:
            edge = -1 if op == "log1p" else 0
            text = f"{op} of {x.low:.3g}" if x.low < edge else f"{op} of {edge}"
        elif op in ("sqrt", "rsqrt") and x and x.low < 0:
            text = f"{op} of a negative number ({x.low:.3g})"
        elif op == "rsqrt" or (op == "reciprocal" and x and x.has_zero):
            text = "division by 0"
        elif op in ("exp", "expm1", "exp2", "cosh", "sinh") and x and x.finite:
            text = f"{op}({x.high:.3g}) is too large for {big}"
        elif op in ("add", "sub") and x and (x.inf or (y and y.inf)) and self.output.nan:
            text = "infinity minus infinity"
        elif op == "mul" and self.output.nan and not any(i.nan for i in self.inputs):
            text = "0 times infinity"
        elif op in ("mean", "std", "var") and x and 0 in x.shape:
            text = f"{op} of nothing (an empty tensor)"
        elif self.output.inf and not self.output.nan and all(i.finite for i in self.inputs):
            text = f"{op} gives a number beyond the largest {big} ({torch.finfo(self.output.dtype).max:.3g})"
        else:
            text = f"{op} turns {'finite numbers' if all(i.finite for i in self.inputs) else 'infinity'} into {kind}"
        return (
            "in the gradient: " if self.phase == "backward" else "in the optimizer: " if self.phase == "update" else ""
        ) + text


def _user_line(stack: Sequence[traceback.FrameSummary | str]) -> str:
    for frame in reversed(stack):
        if isinstance(frame, str):  # from autograd's own records: 'File "x.py", line 3, in f\n    code\n'
            head, _, code = frame.strip().partition("\n")
            path = head.split('"')[1] if '"' in head else ""
            number = head.split("line ")[1].split(",")[0] if "line " in head else "?"
            text = code.strip()
        else:
            path, number, text = frame.filename, str(frame.lineno), frame.line or ""
        if path and not path.startswith((TORCH, HERE, "<frozen")) and "/contextlib.py" not in path:
            return f"{os.path.basename(path)}:{number}  {text}".rstrip()
    return ""


class Tracer(TorchDispatchMode):
    """Watches every operation of one training step, backward pass and update included."""

    def __init__(self, world: World, examples: int | None) -> None:
        super().__init__()
        self.world, self.batch = world, examples
        self.events: list[Event] = []
        self.born: dict[int, int] = {}
        self.path: list[str] = []
        self.updating = 0

    @contextmanager
    def watching(self) -> Iterator[Tracer]:
        hooks: list[Any] = []

        # A hook's return value replaces the module's input or output, unless it is None.
        def enter(name: str, module: Any, args: Any) -> None:
            self.path.append(name)

        def leave(module: Any, args: Any, output: Any) -> None:
            self.path.pop()

        for name, m in self.world.model.named_modules():
            hooks.append(m.register_forward_pre_hook(partial(enter, name or type(m).__name__)))
            hooks.append(m.register_forward_hook(leave, always_call=True))
        for o in self.world.optimizers:
            hooks.append(o.register_step_pre_hook(lambda *_: setattr(self, "updating", self.updating + 1)))
            hooks.append(o.register_step_post_hook(lambda *_: setattr(self, "updating", self.updating - 1)))
        try:
            # Anomaly mode makes autograd remember which line created each backward operation.
            with torch.autograd.set_detect_anomaly(True, check_nan=False), self:
                yield self
        finally:
            for h in hooks:
                h.remove()

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        before = [t for t in tree_flatten((args, kwargs))[0] if isinstance(t, torch.Tensor)]
        inplace = func._schema.is_mutable
        seen_before = [Seen.of(t) for t in before] if inplace else None
        out = func(*args, **(kwargs or {}))
        results = [
            t for t in tree_flatten(out)[0] if isinstance(t, torch.Tensor) and t.is_floating_point() and not t.is_sparse
        ]
        for t in results:
            key = t.untyped_storage()._cdata
            if not t.numel() or bool(torch.isfinite(t).all()):
                if not (
                    t.numel()
                    and func._schema.name.startswith(
                        ("aten::view", "aten::select", "aten::slice", "aten::detach", "aten::alias")
                    )
                ):
                    self.born.pop(key, None)
                continue
            inputs = [s for s in (seen_before or [Seen.of(x) for x in before]) if s]
            bad = (
                [x for x in before if x.is_floating_point() and x.numel() and not bool(torch.isfinite(x).all())]
                if not inplace
                else []
            )
            cause = next((self.born[k] for x in bad if (k := x.untyped_storage()._cdata) in self.born), None)
            if inplace and cause is None:
                cause = self.born.get(key)
            self.events.append(self._event(func, inputs, t, results, cause, before))
            self.born[key] = len(self.events) - 1
        return out

    def _event(
        self,
        func: Any,
        inputs: list[Seen],
        t: torch.Tensor,
        results: list[torch.Tensor],
        cause: int | None,
        args: list[torch.Tensor],
    ) -> Event:
        node: Any = torch._C._current_autograd_node()
        if node is not None:
            phase, line = "backward", _user_line(node.metadata.get("traceback_", []))
        else:
            phase, line = "update" if self.updating else "forward", _user_line(list(traceback.extract_stack()))
        out = Seen.of(t)
        assert out is not None
        name = func._schema.name.removeprefix("aten::")
        return Event(
            name,
            phase,
            self.path[-1] if self.path and phase == "forward" else "",
            line,
            tuple(inputs),
            out,
            self._rows(t),
            _note(name, args, results),
            cause,
        )

    def _rows(self, t: torch.Tensor) -> tuple[int, ...]:
        n = self.batch
        if not n or not t.dim() or t.shape[0] == 0 or t.shape[0] % n:
            return ()
        each = t.shape[0] // n  # rows per example, as after flattening (batch, time, ...)
        rows = (~torch.isfinite(t)).reshape(t.shape[0], -1).any(1).nonzero().flatten().tolist()
        return tuple(sorted({r // each for r in rows}))

    def origin(self) -> tuple[Event, list[Event]] | None:
        """The event that started it, and the chain from there to the first NaN. Infinities that were put in place
        on purpose (a mask) are not to blame for what a later operation makes of them."""
        first = next((i for i, e in enumerate(self.events) if e.output.nan), None)
        if first is None:
            first = next(
                (
                    i
                    for i, e in enumerate(self.events)
                    if e.op.rstrip("_") + "_" not in DELIBERATE and e.op not in DELIBERATE
                ),
                None,
            )
        if first is None:
            return None
        chain = [self.events[first]]
        while chain[0].cause is not None:
            earlier = self.events[chain[0].cause]
            if earlier.op in DELIBERATE or earlier in chain:
                break
            chain.insert(0, earlier)
        return chain[0], chain


def _note(op: str, args: list[torch.Tensor], results: list[torch.Tensor]) -> str:
    """Special cases that need to look at the numbers themselves."""
    if "softmax" in op and args and args[0].is_floating_point() and args[0].dim():
        x = args[0].detach()
        if bool((x == -torch.inf).all(-1).any()):
            return "softmax over a row in which everything is masked out (all -infinity)"
        if bool((x == torch.inf).any()):
            return "softmax of infinity"
    if op.startswith("nll_loss") and len(results) > 1 and float(results[1].sum()) == 0:
        return "cross-entropy with no targets left (all ignored)"
    return ""
