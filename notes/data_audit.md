# FinQA data audit

The audit uses the exact model-visible question and ordered evidence after trimming outer whitespace. The source is the filtered manifest. Counts describe eligible data before any training notebook token limits or extra filtering. Recompute with `python -m src.prepare_eval`.

| Split | Eligible IDs | Distinct inputs | Inputs with different reference numbers | Programs with a percent literal or constant |
|---|---:|---:|---:|---:|
| Train | 5,424 | 5,383 | 5 | 718 |
| Development | 767 | 762 | 0 | 130 |
| Public test | 1,004 | 997 | 0 | 131 |

Two exact inputs appear in both training and development. No exact training or development inputs recur in the filtered public test set. This check cannot rule out paraphrases. The final metric gives each original test ID one vote, including repeated inputs.

### Conflicting references

`UNP/2006/page_33.pdf-2` and `UNP/2006/page_33.pdf-3` have identical questions and evidence. One reference computes `subtract(145, 88)` and the other `subtract(118, 145)`. Matching the reference result is a measurable benchmark objective, with some annotation noise. The manifest retains the original records.

### Percentage scaling

In the pilot, `DRE/2007/page_59.pdf-2` uses `divide(14722, 867558), multiply(#0, const_100)` with a reference of 1.69695. The model returned the underlying ratio, 0.01697. Another percentage question, `GS/2012/page_165.pdf-2`, uses a decimal ratio of 0.23618 directly. A universal instruction to express percentages as decimals can conflict with some references. Keep the saved training prompt for the matched comparison and flag scaling errors in the review. Do not automatically multiply or divide predictions by 100 to make them match.

### Scoring checks

- A reference such as `divide(9896, 23.6%)` treats the percentage operand as 0.236. `const_m1` denotes −1. Rounding occurs at the end of the program.
- The restricted calculator reproduces `exe_ans` for all 7,195 filtered IDs. This verifies execution of the reference programs, not the accuracy of their annotations.
- For each program pair, count transitions among failure (F), executed but wrong (W), and correct (C). In particular, review W→C and C→W by hand. F→C alone does not distinguish formatting from calculation changes.
- Secondary scoring strips only one leading `Program:` label or a single pair of plain Markdown fences. Language tags, prose and multiple candidate programs remain invalid.
- Diagnostic D4 was reworded before scoring to request signed differences explicitly. The two original programs and numerical targets were retained.
