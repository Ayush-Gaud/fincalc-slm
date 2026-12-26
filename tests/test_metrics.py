from src.metrics import score_direct_answer, score_program, strip_wrapper

GOLD = 0.5
CORRECT = "subtract(150, 100), divide(#0, 100)"
WRONG_DENOM = "subtract(150, 100), divide(#0, 150)"


def test_bare_program_is_correct_under_both_rules():
    for rule in ("strict", "wrapper"):
        scored = score_program(CORRECT, GOLD, rule=rule)
        assert scored.status == "C"
        assert scored.recovered is False


def test_labelled_correct_program_needs_wrapper_rule():
    text = "Program: " + CORRECT
    assert score_program(text, GOLD, rule="strict").status == "F"
    recovered = score_program(text, GOLD, rule="wrapper")
    assert recovered.status == "C"
    assert recovered.recovered is True


def test_labelled_wrong_denominator_stays_wrong():
    text = "Program: " + WRONG_DENOM
    assert score_program(text, GOLD, rule="strict").status == "F"
    recovered = score_program(text, GOLD, rule="wrapper")
    assert recovered.status == "W"
    assert recovered.predicted_value != GOLD


def test_fenced_program_is_recovered_once():
    text = "```\n" + CORRECT + "\n```"
    assert score_program(text, GOLD, rule="strict").status == "F"
    recovered = score_program(text, GOLD, rule="wrapper")
    assert recovered.status == "C"


def test_two_alternative_answers_are_not_recovered():
    text = CORRECT + "\n" + WRONG_DENOM
    assert score_program(text, GOLD, rule="strict").status == "F"
    assert score_program(text, GOLD, rule="wrapper").status == "F"


def test_division_by_zero_still_fails_after_wrapper():
    text = "Program: divide(10, 0)"
    assert score_program(text, 10, rule="strict").status == "F"
    recovered = score_program(text, 10, rule="wrapper")
    assert recovered.status == "F"
    assert recovered.execution.status == "division_by_zero"


def test_wrapper_does_not_search_inside_prose():
    text = "The program is " + CORRECT
    assert strip_wrapper(text) is None
    assert score_program(text, GOLD, rule="wrapper").status == "F"


def test_removal_is_distinct_from_execution_and_correctness():
    for body in ("gibberish", "divide(1, 0)", "Program: " + CORRECT):
        score = score_program("Program: " + body, GOLD, "wrapper")
        assert score.wrapper_removed and not score.recovered
        assert not score.recovered_correct
    wrong = score_program("Program: " + WRONG_DENOM, GOLD, "wrapper")
    assert wrong.recovered and not wrong.recovered_correct
    assert score_program("Program: " + CORRECT, GOLD, "wrapper").recovered_correct


def test_only_plain_fences_are_accepted():
    assert strip_wrapper("```python\n" + CORRECT + "\n```") is None
    assert strip_wrapper("```\r\n" + CORRECT + "\r\n```") == CORRECT


def test_direct_answer_percent_converts_to_decimal():
    scored = score_direct_answer("53%", 0.53)
    assert scored.status == "C"


def test_direct_answer_does_not_equate_20_with_0_20():
    scored = score_direct_answer("20", 0.20)
    assert scored.status == "W"
