"""Prepare a small offline evaluation input without model weights or private notes."""

import json
import random
import zipfile
from collections import defaultdict

from .executor import split_steps
from .preprocessing import (
    RAW_DIR, ROOT, SOURCE_COMMIT, SPLITS, build_manifest, eligible_examples,
    format_evidence, load_manifest,
)


def task(ex):
    qa = ex["qa"]
    return dict(id=ex["id"], question=qa["question"].strip(), evidence=format_evidence(ex),
                program=qa["program"], exe_ans=qa["exe_ans"])


def input_key(row):
    return row["question"], row["evidence"]


def audit(splits):
    stats, keys = {}, {}
    for name, rows in splits.items():
        answers = defaultdict(set)
        for row in rows:
            answers[input_key(row)].add(row["exe_ans"])
        keys[name] = set(answers)
        stats[name] = dict(
            examples=len(rows), distinct_inputs=len(answers),
            conflicting_inputs=sum(len(values) > 1 for values in answers.values()),
            percent_or_constant=sum("%" in r["program"] or "const_" in r["program"] for r in rows)
        )
    stats["exact_overlap"] = {
        f"{a}_{b}": len(keys[a] & keys[b])
        for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))
    }
    return stats


def prepare():
    if build_manifest() != load_manifest():
        raise ValueError("FinQA differs from the committed split manifest. Check the raw revision.")
    policy = json.loads((ROOT / "data/evaluation.json").read_text(encoding="utf-8"))
    sets = {s: [task(e) for e in eligible_examples(s)] for s in SPLITS}
    train = {r["id"]: r for r in sets["train"]}
    blocked = {input_key(r) for r in sets["train"]}
    pilot = set(policy["pilot_dev_ids"])
    blocked.update(input_key(r) for r in sets["dev"] if r["id"] in pilot)
    groups = defaultdict(list)
    for row in sets["dev"]:
        key = input_key(row)
        if key not in blocked:
            groups[str(len(split_steps(row["program"])))].append(row)
            blocked.add(key)
    rng = random.Random(policy["seed"])
    dev = []
    for steps, count in policy["dev_by_steps"].items():
        dev.extend(rng.sample(groups[steps], count))
    rng.shuffle(dev)
    probes = []
    for line in (ROOT / "data/diagnostic_pairs.jsonl").read_text(encoding="utf-8").splitlines():
        pair = json.loads(line)
        for side in ("a", "b"):
            probes.append(dict(id=pair["pair_id"] + "-" + side, group=pair["group"],
                               **pair[side]))
    return dict(revision=SOURCE_COMMIT, evidence_format="ordered-text-only-v2",
                audit=audit(sets), policy=policy, dev=dev,
                test=sets["test"], diagnostic=probes,
                demos=[train[i] for i in policy["demonstrations"]])


def bundle(data, destination):
    # Distinct package name avoids a stale src import in a running training notebook.
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for module in ("__init__", "executor", "metrics", "prompts", "report", "kaggle"):
            z.write(ROOT / "src" / f"{module}.py", f"fincalc_eval_v2/{module}.py")
        z.writestr("fincalc_eval_v2/cases.json", json.dumps(data, ensure_ascii=False))
        z.write(RAW_DIR.parent / "LICENSE", "fincalc_eval_v2/FinQA-LICENSE.txt")


if __name__ == "__main__":
    data = prepare()
    destination = ROOT / "FinCalc-eval.zip"
    bundle(data, destination)
    print(json.dumps(data["audit"], indent=2))
    print(destination, {k: len(data[k]) for k in ("dev", "test", "diagnostic")})
