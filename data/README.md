# Data

FinQA is stored locally at `data/raw/FinQA` and is not copied into this folder.

- Source: https://github.com/czyssrs/FinQA
- Commit: `0f16e2867befa6840783e58be38c9efb9229d742`
- License: MIT

Download:

```text
git clone --depth 1 https://github.com/czyssrs/FinQA.git data/raw/FinQA
```

The clone used for this project is pinned to the commit above.

## Frozen subset

`split_manifest.json` keeps official train, development, and public test membership. An example is eligible when its gold program has one or two operations from `add`, `subtract`, `multiply`, and `divide`, and when `gold_inds` and `exe_ans` are present.

| Split | All examples | Eligible |
|---|---:|---:|
| Train | 6,251 | 5,424 |
| Dev | 883 | 767 |
| Test | 1,147 | 1,004 |

The model input is the question plus `gold_inds`, ordered by source position: pre-text, table rows, then post-text. `program`, `exe_ans`, `answer`, and `steps` stay hidden at evaluation time except as training targets or scoring references.

Pages do not overlap across the official splits. The same company and year can still appear on different pages.

## Scoring conventions

- Score against `exe_ans`, the rounded result of executing the gold program.
- Round executed results to 5 decimal places, matching the official FinQA evaluator.
- Parse `23.6%` as `0.236`.
- Parse `const_1000000` as `1000000` and `const_m1` as `-1`.
- `answer` is the annotator's written result. It may be rounded, written as a percent, empty, or missing a sign.

`diagnostic_pairs.jsonl` holds 12 original probe pairs. They are not FinQA questions and must stay out of training, prompting, and checkpoint selection.
