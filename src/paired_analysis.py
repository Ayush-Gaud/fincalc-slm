"""Post-hoc analysis of saved predictions for questions sharing the same evidence."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .report import assess


def index_rows(rows, label):
    indexed = {}
    for row in rows:
        key = row.get("id")
        if not isinstance(key, str) or key in indexed:
            raise ValueError(f"Missing or duplicate ID in {label}: {key}")
        indexed[key] = row
    return indexed


def same_evidence_pairs(cases, e3, e4):
    reference = index_rows(cases, "cases")
    runs = {"E3": index_rows(e3, "E3"), "E4": index_rows(e4, "E4")}
    scores = {"E3": {}, "E4": {}}
    for name, rows in runs.items():
        if rows.keys() != reference.keys():
            raise ValueError(f"{name} prediction IDs do not match the evaluation cases.")
        for key, row in rows.items():
            case = reference[key]
            if row.get("run") != name:
                raise ValueError(f"Unexpected run for {key} in {name}.")
            if (row.get("gold_exe_ans") != case["exe_ans"]
                    or row.get("gold_program") != case["program"]):
                raise ValueError(f"{name} reference does not match case {key}.")
            if row.get("strict") not in ("C", "W", "F"):
                raise ValueError(f"Invalid {name} status for {key}.")
            if row.get("split") != "test":
                raise ValueError(f"{name} prediction for {key} is not from the test split.")
            raw = row.get("raw")
            if not isinstance(raw, str):
                raise ValueError(f"{name} raw output for {key} must be a string.")
            fresh = assess(name, case, raw)["strict"]
            if row["strict"] != fresh:
                raise ValueError(
                    f"{name} saved status for {key} is {row['strict']}, "
                    f"but rescoring gives {fresh}."
                )
            scores[name][key] = fresh

    groups = defaultdict(list)
    for key, case in reference.items():
        groups[case["evidence"]].append(key)

    pairs = []
    for keys in groups.values():
        if len(keys) != 2:
            continue
        a, b = (reference[key] for key in keys)
        if a["question"] != b["question"] and a["exe_ans"] != b["exe_ans"]:
            pairs.append(tuple(keys))

    joint = [
        pair for pair in pairs
        if all(scores[name][key] != "F" for name in scores for key in pair)
    ]

    def count(selected):
        return {
            "pairs": len(selected),
            **{
                name: sum(all(rows[key] == "C" for key in pair) for pair in selected)
                for name, rows in scores.items()
            },
        }

    return {"all": count(pairs), "jointly_executable": count(joint)}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    from .prepare_eval import prepare

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Folder containing test_E3.jsonl and test_E4.jsonl")
    args = parser.parse_args()
    result = same_evidence_pairs(
        prepare()["test"],
        read_jsonl(args.predictions / "test_E3.jsonl"),
        read_jsonl(args.predictions / "test_E4.jsonl"),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
