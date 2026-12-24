import json
from pathlib import Path

from src.executor import execute_program, numbers_match

PAIRS_PATH = Path(__file__).resolve().parents[1] / "data" / "diagnostic_pairs.jsonl"


def load_pairs():
    rows = []
    with PAIRS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def test_twelve_pairs_and_group_balance():
    pairs = load_pairs()
    assert len(pairs) == 12
    groups = {}
    for pair in pairs:
        groups[pair["group"]] = groups.get(pair["group"], 0) + 1
        for side in ("a", "b"):
            executed = execute_program(pair[side]["program"])
            assert executed.ok, pair["pair_id"]
            assert numbers_match(executed.value, pair[side]["exe_ans"]), pair["pair_id"]
    assert groups == {"value": 4, "direction": 4, "distractor": 4}


def test_diagnostic_questions_are_not_empty():
    for pair in load_pairs():
        assert pair["a"]["question"]
        assert pair["b"]["question"]
        assert pair["a"]["evidence"]
        assert pair["b"]["evidence"]
