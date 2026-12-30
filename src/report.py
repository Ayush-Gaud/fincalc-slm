"""Score model outputs and write the result tables."""

import csv
from collections import Counter, defaultdict

from .executor import parse_program, split_steps
from .metrics import score_direct_answer, score_program


def assess(run, case, raw):
    gold = case["exe_ans"]
    direct = run == "E1"
    strict = score_direct_answer(raw, gold) if direct else score_program(raw, gold)
    wrapper = strict if direct else score_program(raw, gold, "wrapper")
    return dict(
        run=run, id=case["id"], steps=len(split_steps(case["program"])),
        group=case.get("group"), gold_exe_ans=gold, gold_program=case["program"],
        raw=raw, strict=strict.status, strict_value=strict.predicted_value,
        wrapper=wrapper.status, wrapper_value=wrapper.predicted_value,
        parsed=strict.execution.program is not None,
        wrapper_parsed=wrapper.execution.program is not None,
        exact_program=(not direct and strict.execution.program == parse_program(case["program"]).program),
        error=strict.execution.status if strict.status == "F" else None,
    )


def summarize(rows):
    statuses = Counter(r["strict"] for r in rows)
    n = len(rows)
    correct = statuses["C"]
    result = dict(
        run=rows[0]["run"], n=n, correct=correct, wrong=statuses["W"], failed=statuses["F"],
        accuracy=correct / n, success_rate=(correct + statuses["W"]) / n,
        parsed=None, exact_program=None, newly_parsed=None, recovered_correct=None,
        wrapper_accuracy=None,
        hit_token_limit=sum(r["hit_limit"] for r in rows) if "hit_limit" in rows[0] else None,
    )
    if result["run"] != "E1":
        result.update(
            parsed=sum(r["parsed"] for r in rows),
            exact_program=sum(r["exact_program"] for r in rows),
            newly_parsed=sum(r["wrapper_parsed"] and not r["parsed"] for r in rows),
            recovered_correct=sum(r["wrapper"] == "C" and r["strict"] != "C" for r in rows),
            wrapper_accuracy=sum(r["wrapper"] == "C" for r in rows) / n,
        )
    return result


def paired(before, after):
    """Count how each question's result changed between two runs."""
    first = {r["id"]: r["strict"] for r in before}
    second = {r["id"]: r["strict"] for r in after}
    if first.keys() != second.keys():
        raise ValueError("Both runs must answer the same questions")
    changes = Counter((first[key], second[key]) for key in first)
    return {f"{i}_to_{j}": changes[i, j] for i in "FWC" for j in "FWC"}


def choose_epoch(dev):
    """Pick the epoch with more correct development answers. Epoch 1 wins a tie."""
    return max(("epoch_1", "epoch_2"), key=lambda epoch: summarize(dev[epoch])["correct"])


def diagnostic(rows):
    """Count the pairs where both questions were answered correctly."""
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["id"].rsplit("-", 1)[0]].append(r)
    counts = Counter(pair[0]["group"] for pair in pairs.values()
                     if all(r["strict"] == "C" for r in pair))
    return dict(run=rows[0]["run"], pairs=len(pairs), both_correct=sum(counts.values()),
                **{g: counts[g] for g in ("value", "direction", "distractor")})


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_results(folder, split, runs):
    rows = [summarize(records) for records in runs.values()]
    write_csv(folder / f"{split}_metrics.csv", rows)
    for r in rows:
        print(f"{split} {r['run']}: {r['correct']}/{r['n']} correct "
              f"({r['accuracy']:.1%}), {r['wrong']} wrong, {r['failed']} failed")
    if split == "diagnostic":
        write_csv(folder / "pairs.csv", [diagnostic(records) for records in runs.values()])
        return
    by_steps = []
    for run in runs.values():
        for steps in (1, 2):
            subset = [r for r in run if r["steps"] == steps]
            if subset:
                by_steps.append(dict(steps=steps, **summarize(subset)))
    write_csv(folder / f"{split}_by_steps.csv", by_steps)
    tuned = ("epoch_1", "epoch_2") if split == "dev" else ("E4",)
    changes = [dict(baseline=base, tuned=target, **paired(runs[base], runs[target]))
               for base in ("E2", "E3") for target in tuned]
    write_csv(folder / f"{split}_transitions.csv", changes)
