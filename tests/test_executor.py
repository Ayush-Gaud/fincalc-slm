import math

from src.executor import execute_program, numbers_match, parse_program


def test_percent_literal_and_rounding():
    result = execute_program("divide(9896, 23.6%)")
    assert result.ok
    assert result.value == 41932.20339


def test_one_step_subtract():
    result = execute_program("subtract(2309.9, 2303.0)")
    assert result.ok
    assert result.value == 6.9


def test_percent_unit_trap_executes_to_exe_ans():
    result = execute_program("divide(100, 100), divide(3.8, #0)")
    assert result.ok
    assert result.value == 3.8


def test_constant_unit_conversion():
    result = execute_program("multiply(1327657, 42.61), divide(#0, const_1000000)")
    assert result.ok
    assert result.value == 56.57146


def test_negative_denominator():
    result = execute_program("divide(6.1, -2.5)")
    assert result.ok
    assert result.value == -2.44


def test_leading_dot_decimal():
    result = execute_program("divide(285.7, .76)")
    assert result.ok
    assert numbers_match(result.value, 375.92105)


def test_const_m1():
    result = execute_program("multiply(16.5, const_m1), divide(#0, 22.1)")
    assert result.ok
    assert result.value == -0.74661


def test_wrong_denominator_still_executes():
    right = execute_program("subtract(440.9, 442.3), divide(#0, 442.3)")
    wrong = execute_program("subtract(440.9, 442.3), divide(#0, 440.9)")
    assert right.ok and wrong.ok
    assert right.value == -0.00317
    assert wrong.value != right.value


def test_forward_reference_is_rejected():
    result = execute_program("divide(#0, 2), add(1, 1)")
    assert result.status == "bad_reference"


def test_unknown_constant_is_rejected():
    result = execute_program("add(const_11, 1)")
    assert result.status == "unknown_constant"


def test_division_by_zero_fails():
    result = execute_program("divide(10, 0)")
    assert result.status == "division_by_zero"


def test_three_steps_are_rejected():
    parsed = parse_program("add(1, 2), add(#0, 3), add(#1, 4)")
    assert parsed.status == "unsupported_length"


def test_extra_parenthesis_between_operations_is_not_repaired():
    assert execute_program("add(1, 2)), multiply(#0, 4)").status == "parse_error"
    assert execute_program("add(1, 2) , multiply(#0, 4)").value == 12


def test_extra_text_is_rejected():
    parsed = parse_program("the answer is divide(10, 2)")
    assert parsed.status == "parse_error"


def test_eval_is_not_used_for_code_like_text():
    result = execute_program("__import__('os').system('echo hi')")
    assert not result.ok
    assert result.value is None


def test_non_finite_guard():
    # Huge exponentiation is outside the grammar; this just checks finite arithmetic.
    result = execute_program("multiply(1e308, 1e308)")
    assert result.status in {"non_finite", "parse_error"}
    if result.status == "non_finite":
        assert result.value is None
        assert not math.isfinite(1e308 * 1e308)
