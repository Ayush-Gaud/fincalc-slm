# FinCalc

Fine-tune a small language model to generate short calculation programs from a financial question and the annotated supporting evidence.

This is a first supervised fine-tuning experiment. The model sees a FinQA question and its gold supporting sentences or table rows. It must emit one or two arithmetic operations. A restricted calculator executes that program. The score is whether the executed number matches `exe_ans`.

**Research question.** How often does QLoRA change a wrong calculation into a correct one, and how often does it only make the output easier to parse?

## Scope

In scope:

- Filtered FinQA programs with one or two `add` / `subtract` / `multiply` / `divide` steps
- Gold evidence, so retrieval is held fixed
- Zero-shot, three-shot, and one QLoRA adapter comparison

Out of scope:

- Full-report retrieval
- Table aggregation, comparisons, and programs longer than two steps
- Using the written `answer` field as the primary label

## Current status

The calculator and frozen subset are in place. No model has been trained yet.

```text
python -m src.preprocessing
python -m pytest
```

The first command writes `data/split_manifest.json`. The tests check that every kept gold program reproduces `exe_ans`.

## Layout

- `src/executor.py` — strict parser and calculator
- `src/metrics.py` — strict scoring and wrapper removal
- `src/preprocessing.py` — filter, evidence order, frozen IDs
- `data/split_manifest.json` — eligible IDs
- `data/diagnostic_pairs.jsonl` — 12 held-out probe pairs
- `notes/tonight_trace.md` — worked FinQA records used to fix the scoring rules
