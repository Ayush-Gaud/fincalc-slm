"""Score raw generations. Use the same rules on development and held-out data."""

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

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
        wrapper_removed=wrapper.wrapper_removed,
        exact_program=(not direct and strict.execution.program == parse_program(case["program"]).program),
        error=strict.execution.status if strict.status == "F" else None,
        trace=strict.execution.intermediates,
    )


def summarize(rows):
    if not rows or len({r["run"] for r in rows}) != 1:
        raise ValueError("Expected one non-empty run")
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
    first = {r["id"]: r for r in before}
    second = {r["id"]: r for r in after}
    if not first or first.keys() != second.keys() or len(first) != len(before) or len(second) != len(after):
        raise ValueError("Need one prediction per matched ID")
    changes = Counter()
    for key, a in first.items():
        b = second[key]
        if a["gold_exe_ans"] != b["gold_exe_ans"]:
            raise ValueError("Reference mismatch")
        if a["run"] == "E2" and a["prompt_hash"] != b["prompt_hash"]:
            raise ValueError("E2 and E4 inputs differ")
        changes[a["strict"] + "_to_" + b["strict"]] += 1
    return {f"{i}_to_{j}": changes[f"{i}_to_{j}"] for i in "FWC" for j in "FWC"}


def choose_epoch(dev):
    # Tie goes to epoch 1. Reject incomplete or non-matching comparisons.
    for run in ("epoch_1", "epoch_2"):
        paired(dev["E2"], dev[run])
    return max(("epoch_1", "epoch_2"), key=lambda k: summarize(dev[k])["correct"])


def diagnostic(rows):
    pairs = defaultdict(dict)
    for r in rows:
        pair, side = r["id"].rsplit("-", 1)
        pairs[pair][side] = r
    if len(pairs) * 2 != len(rows) or any(set(v) != {"a", "b"} for v in pairs.values()):
        raise ValueError("Incomplete diagnostic pairs")
    counts = Counter(p["a"]["group"] for p in pairs.values()
                     if p["a"]["strict"] == p["b"]["strict"] == "C")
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


def training_report(run_dir, output):
    """Describe scheduled steps. An AMP overflow can skip a weight update."""
    run_dir, output = Path(run_dir), Path(output)
    history = [json.loads(line) for line in (run_dir / "history.jsonl").read_text().splitlines()]
    summary = json.loads((run_dir / "summary.json").read_text())
    if [r["step"] for r in history] != list(range(1, summary["steps"] + 1)):
        raise ValueError("History and summary disagree. Check that training finished.")
    stats = []
    for epoch in (1, 2):
        rows = [r for r in history if r["epoch"] == epoch]
        stats.append(dict(epoch=epoch, steps=len(rows),
                          mean_logged_loss=statistics.mean(r["loss"] for r in rows),
                          missing_gradient_norms=sum(r["grad_norm"] is None for r in rows)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "training_epochs.csv", stats)
    print(summary, stats)
    return history


def plot_history(history, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
    steps = [r["step"] for r in history]
    for ax, field, title in zip(axes, ("loss", "lr", "grad_norm"),
                                ("Training loss", "Learning rate", "Gradient norm before clipping")):
        values = [r[field] for r in history]
        ax.plot(steps, values, color="#376b91", alpha=0.35 if field == "loss" else 0.85)
        if field == "loss":
            smooth = [statistics.mean(values[max(0, i - 19):i + 1]) for i in range(len(values))]
            ax.plot(steps, smooth, color="#143753", label="20-step mean")
            ax.legend(frameon=False)
        ax.axvline(max(r["step"] for r in history if r["epoch"] == 1), ls="--", color="#bc6123")
        ax.set(title=title, xlabel="Scheduled step")
    fig.savefig(path, dpi=170)
    plt.close(fig)
