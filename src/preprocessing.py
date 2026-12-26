"""Load FinQA, filter the one- and two-step arithmetic subset, and freeze IDs."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from src.executor import ALLOWED_OPS, execute_program, numbers_match, split_steps

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "FinQA" / "dataset"
MANIFEST_PATH = ROOT / "data" / "split_manifest.json"
SOURCE_COMMIT = "0f16e2867befa6840783e58be38c9efb9229d742"
SPLITS = ("train", "dev", "test")
OP_RE = re.compile(r"([A-Za-z_]+)\(")


def load_split(split: str) -> List[dict]:
    path = RAW_DIR / f"{split}.json"
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def program_ops(program: str) -> List[str]:
    return OP_RE.findall(program or "")


def exclusion_reason(example: dict) -> Optional[str]:
    qa = example.get("qa") or {}
    program = qa.get("program")
    if not isinstance(program, str) or not program.strip():
        return "missing_program"
    ops = program_ops(program)
    if not ops:
        return "no_operations"
    unsupported = sorted({op for op in ops if op not in ALLOWED_OPS})
    if unsupported:
        return "unsupported:" + ",".join(unsupported)
    steps = split_steps(program)
    if len(ops) != len(steps):
        return "malformed_program"
    if len(ops) not in (1, 2):
        return f"steps:{len(ops)}"
    gold = qa.get("gold_inds") or {}
    if not gold:
        return "missing_gold_inds"
    if qa.get("exe_ans") is None:
        return "missing_exe_ans"
    return None


def is_eligible(example: dict) -> bool:
    return exclusion_reason(example) is None


def evidence_sort_key(example: dict, key: str) -> Tuple[int, int]:
    kind, raw_idx = key.split("_", 1)
    idx = int(raw_idx)
    if kind == "text":
        pre_len = len(example.get("pre_text") or [])
        if idx < pre_len:
            return (0, idx)
        return (2, idx)
    return (1, idx)


def ordered_gold_evidence(example: dict) -> List[Tuple[str, str]]:
    gold = example["qa"]["gold_inds"]
    keys = sorted(gold, key=lambda key: evidence_sort_key(example, key))
    return [(key, gold[key]) for key in keys]


def format_evidence(example: dict) -> str:
    """Match E4 inputs. Source keys control order but never appear as labels."""
    return "\n".join(text.strip() for _, text in ordered_gold_evidence(example))


def eligible_examples(split: str) -> List[dict]:
    return [example for example in load_split(split) if is_eligible(example)]


def summarize_split(split: str) -> dict:
    data = load_split(split)
    reasons = Counter()
    eligible_ids = []
    step_counts = Counter()
    op_counts = Counter()
    gold_mismatches = []
    for example in data:
        reason = exclusion_reason(example)
        if reason is not None:
            reasons[reason] += 1
            continue
        eligible_ids.append(example["id"])
        ops = program_ops(example["qa"]["program"])
        step_counts[str(len(ops))] += 1
        op_counts.update(ops)
        executed = execute_program(example["qa"]["program"])
        gold = example["qa"]["exe_ans"]
        if not executed.ok or not numbers_match(executed.value, gold):
            gold_mismatches.append(
                {
                    "id": example["id"],
                    "program": example["qa"]["program"],
                    "exe_ans": gold,
                    "executed": executed.value,
                    "status": executed.status,
                }
            )
    return {
        "all": len(data),
        "eligible": len(eligible_ids),
        "excluded": len(data) - len(eligible_ids),
        "exclusion_reasons": dict(sorted(reasons.items())),
        "step_counts": dict(sorted(step_counts.items())),
        "op_counts": dict(sorted(op_counts.items())),
        "gold_execution_mismatches": gold_mismatches,
        "ids": eligible_ids,
    }


def build_manifest() -> dict:
    splits = {split: summarize_split(split) for split in SPLITS}
    mismatches = {
        split: splits[split]["gold_execution_mismatches"] for split in SPLITS
    }
    if any(mismatches[split] for split in SPLITS):
        raise RuntimeError(f"gold programs failed to reproduce exe_ans: {mismatches}")
    return {
        "source": {
            "repository": "https://github.com/czyssrs/FinQA",
            "commit": SOURCE_COMMIT,
            "license": "MIT",
            "local_path": "data/raw/FinQA",
        },
        "task": "program generation given question and gold_inds",
        "filter": {
            "keep_ops": list(ALLOWED_OPS),
            "keep_steps": [1, 2],
            "require_gold_inds": True,
            "score_field": "exe_ans",
        },
        "scoring": {
            "round_decimals": 5,
            "match": "exact equality after rounding both sides to 5 decimals",
            "percent_literal": "divide by 100",
            "const_m1": -1,
            "primary_rule": "strict",
            "secondary_rule": "wrapper",
        },
        "splits": {
            split: {k: v for k, v in summary.items() if k != "gold_execution_mismatches"}
            for split, summary in splits.items()
        },
    }


def write_manifest(path: Path = MANIFEST_PATH) -> dict:
    manifest = build_manifest()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return manifest


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def eligible_ids(split: str, manifest: Optional[dict] = None) -> List[str]:
    data = manifest if manifest is not None else load_manifest()
    return list(data["splits"][split]["ids"])


if __name__ == "__main__":
    written = write_manifest()
    for split in SPLITS:
        info = written["splits"][split]
        print(f"{split}: keep {info['eligible']} / {info['all']}")
