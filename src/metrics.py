"""Strict and wrapper-removal scoring for program predictions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .executor import ExecutionResult, execute_program, numbers_match, round_finqa

FENCE_RE = re.compile(r"^```\r?\n(.*?)\r?\n```$", re.DOTALL)
DIRECT_NUMBER_RE = re.compile(r"^-?(?:\d+(?:\.\d*)?|\.\d+)$")
DIRECT_PERCENT_RE = re.compile(r"^-?(?:\d+(?:\.\d*)?|\.\d+)%$")


@dataclass
class ScoreResult:
    rule: str
    status: str  # F, W, or C
    execution: ExecutionResult
    recovered: bool = False  # A wrapper was removed and the program executed.
    predicted_value: Optional[float] = None
    wrapper_removed: bool = False

    @property
    def recovered_correct(self) -> bool:
        return self.recovered and self.status == "C"


def strip_wrapper(text: str) -> Optional[str]:
    """Remove exactly one allowed wrapper. Return None if no single wrapper applies."""
    stripped = text.strip()
    if stripped.startswith("Program:"):
        inner = stripped[len("Program:") :].strip()
        return inner or None
    fence = FENCE_RE.fullmatch(stripped)
    if fence:
        inner = fence.group(1).strip()
        return inner or None
    return None


def _status_from_execution(result: ExecutionResult, gold: float) -> str:
    if not result.ok:
        return "F"
    if numbers_match(result.value, gold):
        return "C"
    return "W"


PARSE_FAILURES = {"parse_error", "empty", "too_long"}


def score_program(prediction: str, gold_exe_ans: float, rule: str = "strict") -> ScoreResult:
    if rule not in {"strict", "wrapper"}:
        raise ValueError(f"unknown scoring rule: {rule}")

    strict_exec = execute_program(prediction)
    if rule == "strict" or strict_exec.status not in PARSE_FAILURES:
        return ScoreResult(
            rule=rule,
            status=_status_from_execution(strict_exec, gold_exe_ans),
            execution=strict_exec,
            predicted_value=strict_exec.value,
        )

    recovered = strip_wrapper(prediction)
    if recovered is None:
        return ScoreResult(
            rule=rule,
            status=_status_from_execution(strict_exec, gold_exe_ans),
            execution=strict_exec,
            predicted_value=strict_exec.value,
        )

    wrapped_exec = execute_program(recovered)
    return ScoreResult(
        rule=rule,
        status=_status_from_execution(wrapped_exec, gold_exe_ans),
        execution=wrapped_exec,
        wrapper_removed=True,
        recovered=wrapped_exec.ok,
        predicted_value=wrapped_exec.value,
    )


def parse_direct_answer(text: str) -> Optional[float]:
    """Parse an E1 numeric answer. A trailing % is converted to a decimal."""
    stripped = text.strip()
    if DIRECT_PERCENT_RE.fullmatch(stripped):
        return round_finqa(float(stripped[:-1]) / 100.0)
    if DIRECT_NUMBER_RE.fullmatch(stripped):
        return round_finqa(float(stripped))
    return None


def score_direct_answer(prediction: str, gold_exe_ans: float) -> ScoreResult:
    value = parse_direct_answer(prediction)
    execution = ExecutionResult(
        raw=prediction,
        status="ok" if value is not None else "parse_error",
        value=value,
        error=None if value is not None else "direct answer is not a single number",
    )
    if value is None:
        status = "F"
    elif numbers_match(value, gold_exe_ans):
        status = "C"
    else:
        status = "W"
    return ScoreResult(
        rule="direct",
        status=status,
        execution=execution,
        predicted_value=value,
    )
