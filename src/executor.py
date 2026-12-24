"""Restricted calculator for one- and two-step FinQA arithmetic programs.

The parser never calls eval or exec. It accepts only add, subtract, multiply
and divide, numeric literals, known constants, and backward references such
as #0. Results are rounded to 5 decimal places to match FinQA exe_ans.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

ALLOWED_OPS = ("add", "subtract", "multiply", "divide")
ALLOWED_CONSTANTS = {
    "const_1": 1.0,
    "const_2": 2.0,
    "const_3": 3.0,
    "const_4": 4.0,
    "const_5": 5.0,
    "const_6": 6.0,
    "const_7": 7.0,
    "const_8": 8.0,
    "const_9": 9.0,
    "const_10": 10.0,
    "const_100": 100.0,
    "const_1000": 1000.0,
    "const_10000": 10000.0,
    "const_100000": 100000.0,
    "const_1000000": 1000000.0,
    "const_10000000": 10000000.0,
    "const_1000000000": 1000000000.0,
    "const_m1": -1.0,
}
MAX_STEPS = 2
MAX_PROGRAM_CHARS = 200
ROUND_DECIMALS = 5

STEP_RE = re.compile(
    r"^(add|subtract|multiply|divide)\(\s*([^,]+?)\s*,\s*([^,]+?)\s*\)$"
)
NUMBER_RE = re.compile(r"^-?(?:\d+(?:\.\d*)?|\.\d+)$")
PERCENT_RE = re.compile(r"^-?(?:\d+(?:\.\d*)?|\.\d+)%$")
REF_RE = re.compile(r"^#(\d+)$")
STEP_SPLIT_RE = re.compile(r"\)\s*,\s*")


@dataclass
class Step:
    op: str
    arg1: str
    arg2: str


@dataclass
class ExecutionResult:
    raw: str
    status: str
    program: Optional[str] = None
    steps: List[Step] = field(default_factory=list)
    intermediates: List[float] = field(default_factory=list)
    value: Optional[float] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def round_finqa(value: float) -> float:
    return round(float(value), ROUND_DECIMALS)


def parse_atom(token: str) -> Tuple[str, Optional[float], Optional[int]]:
    """Return (kind, number, ref_index). kind is number, ref, or invalid."""
    text = token.strip()
    if not text:
        return "invalid", None, None
    ref = REF_RE.fullmatch(text)
    if ref:
        return "ref", None, int(ref.group(1))
    if text in ALLOWED_CONSTANTS:
        return "number", ALLOWED_CONSTANTS[text], None
    if PERCENT_RE.fullmatch(text):
        return "number", float(text[:-1]) / 100.0, None
    if NUMBER_RE.fullmatch(text):
        return "number", float(text), None
    return "invalid", None, None


def split_steps(program: str) -> List[str]:
    parts = STEP_SPLIT_RE.split(program.strip())
    steps = []
    for i, part in enumerate(parts):
        piece = part.strip()
        if i < len(parts) - 1 and not piece.endswith(")"):
            piece += ")"
        steps.append(piece)
    return steps


def parse_program(text: str) -> ExecutionResult:
    raw = text if isinstance(text, str) else ""
    stripped = raw.strip()
    if not stripped:
        return ExecutionResult(raw=raw, status="empty", error="empty program")
    if len(stripped) > MAX_PROGRAM_CHARS:
        return ExecutionResult(raw=raw, status="too_long", error="program exceeds length limit")
    if "\n" in stripped or "\r" in stripped:
        return ExecutionResult(raw=raw, status="parse_error", error="program contains a line break")

    steps_text = split_steps(stripped)
    if not steps_text or len(steps_text) > MAX_STEPS:
        return ExecutionResult(
            raw=raw,
            status="unsupported_length",
            error=f"expected 1 or 2 operations, got {len(steps_text)}",
        )

    steps: List[Step] = []
    for i, step_text in enumerate(steps_text):
        match = STEP_RE.fullmatch(step_text)
        if not match:
            return ExecutionResult(
                raw=raw,
                status="parse_error",
                error=f"could not parse step {i}: {step_text}",
            )
        op, arg1, arg2 = match.group(1), match.group(2).strip(), match.group(3).strip()
        for arg in (arg1, arg2):
            kind, _, ref_idx = parse_atom(arg)
            if kind == "invalid":
                if arg.startswith("const_"):
                    return ExecutionResult(
                        raw=raw,
                        status="unknown_constant",
                        error=f"unknown constant: {arg}",
                    )
                return ExecutionResult(
                    raw=raw,
                    status="parse_error",
                    error=f"invalid argument: {arg}",
                )
            if kind == "ref" and (ref_idx is None or ref_idx >= i):
                return ExecutionResult(
                    raw=raw,
                    status="bad_reference",
                    error=f"reference {arg} is not a completed earlier step",
                )
        steps.append(Step(op=op, arg1=arg1, arg2=arg2))

    normalized = ", ".join(f"{s.op}({s.arg1}, {s.arg2})" for s in steps)
    return ExecutionResult(raw=raw, status="parsed", program=normalized, steps=steps)


def _resolve(arg: str, intermediates: Sequence[float]) -> float:
    kind, number, ref_idx = parse_atom(arg)
    if kind == "ref":
        return intermediates[ref_idx]  # type: ignore[index]
    if number is None:
        raise ValueError(f"unresolved argument: {arg}")
    return number


def execute_program(text: str) -> ExecutionResult:
    parsed = parse_program(text)
    if parsed.status != "parsed":
        return parsed

    intermediates: List[float] = []
    for i, step in enumerate(parsed.steps):
        left = _resolve(step.arg1, intermediates)
        right = _resolve(step.arg2, intermediates)
        if step.op == "add":
            value = left + right
        elif step.op == "subtract":
            value = left - right
        elif step.op == "multiply":
            value = left * right
        else:
            if right == 0:
                return ExecutionResult(
                    raw=parsed.raw,
                    status="division_by_zero",
                    program=parsed.program,
                    steps=parsed.steps,
                    intermediates=intermediates,
                    error=f"division by zero at step {i}",
                )
            value = left / right
        if not math.isfinite(value):
            return ExecutionResult(
                raw=parsed.raw,
                status="non_finite",
                program=parsed.program,
                steps=parsed.steps,
                intermediates=intermediates,
                error=f"non-finite result at step {i}",
            )
        intermediates.append(value)

    return ExecutionResult(
        raw=parsed.raw,
        status="ok",
        program=parsed.program,
        steps=parsed.steps,
        intermediates=intermediates,
        value=round_finqa(intermediates[-1]),
    )


def numbers_match(predicted: Optional[float], gold: float) -> bool:
    if predicted is None:
        return False
    return round_finqa(predicted) == round_finqa(gold)
