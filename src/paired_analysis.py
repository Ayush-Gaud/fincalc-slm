"""Compare E3 and E4 on pairs of test questions that share the same evidence."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .report import assess


def find_pairs(cases):
    """Find evidence used by exactly two different questions with different answers."""
    groups = defaultdict(list)
    for case in cases:
        groups[case["evidence"]].append(case)
    return [
        (group[0]["id"], group[1]["id"]) for group in groups.values()
        if len(group) == 2
        and group[0]["question"] != group[1]["question"]
        and group[0]["exe_ans"] != group[1]["exe_ans"]
    ]


def same_evidence_pairs(cases, e3, e4):
    """Score the raw outputs, then count the pairs where both answers are correct."""
    scores = {}
    for run, rows in (("E3", e3), ("E4", e4)):
        raw = {row["id"]: row["raw"] for row in rows}
        scores[run] = {case["id"]: assess(run, case, raw[case["id"]])["strict"] for case in cases}

    def count(pairs):
        return dict(pairs=len(pairs), **{
            run: sum(all(status[key] == "C" for key in pair) for pair in pairs)
            for run, status in scores.items()
        })

    pairs = find_pairs(cases)
    both_ran = [pair for pair in pairs
                if all(status[key] != "F" for status in scores.values() for key in pair)]
    return {"all": count(pairs), "jointly_executable": count(both_ran)}


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    from .prepare_eval import prepare

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="folder with test_E3.jsonl and test_E4.jsonl")
    folder = parser.parse_args().predictions
    result = same_evidence_pairs(prepare()["test"], read_jsonl(folder / "test_E3.jsonl"),
                                 read_jsonl(folder / "test_E4.jsonl"))
    print(json.dumps(result, indent=2))
