"""Build the development, test and diagnostic questions used in the evaluation."""

import json
import random
from collections import defaultdict

from .executor import split_steps
from .preprocessing import (
    ROOT, SPLITS, build_manifest, eligible_examples, format_evidence, load_manifest,
)


def task(example):
    qa = example["qa"]
    return dict(id=example["id"], question=qa["question"].strip(),
                evidence=format_evidence(example), program=qa["program"], exe_ans=qa["exe_ans"])


def input_key(row):
    return row["question"], row["evidence"]


def sample_dev(train, dev, policy):
    """Sample development questions, leaving out pilot questions and repeated inputs."""
    pilot = set(policy["pilot_dev_ids"])
    seen = {input_key(r) for r in train}
    seen.update(input_key(r) for r in dev if r["id"] in pilot)
    by_steps = defaultdict(list)
    for row in dev:
        if input_key(row) not in seen:
            seen.add(input_key(row))
            by_steps[str(len(split_steps(row["program"])))].append(row)

    rng = random.Random(policy["seed"])
    sample = []
    for steps, count in policy["dev_by_steps"].items():
        sample.extend(rng.sample(by_steps[steps], count))
    rng.shuffle(sample)
    return sample


def load_diagnostic():
    rows = []
    for line in (ROOT / "data/diagnostic_pairs.jsonl").read_text(encoding="utf-8").splitlines():
        pair = json.loads(line)
        for side in ("a", "b"):
            rows.append(dict(id=f"{pair['pair_id']}-{side}", group=pair["group"], **pair[side]))
    return rows


def prepare():
    if build_manifest() != load_manifest():
        raise ValueError("FinQA doesn't match data/split_manifest.json. Check the FinQA commit.")
    policy = json.loads((ROOT / "data/evaluation.json").read_text(encoding="utf-8"))
    splits = {split: [task(e) for e in eligible_examples(split)] for split in SPLITS}
    train = {row["id"]: row for row in splits["train"]}
    return dict(
        dev=sample_dev(splits["train"], splits["dev"], policy),
        test=splits["test"],
        diagnostic=load_diagnostic(),
        demos=[train[key] for key in policy["demonstrations"]],
    )
