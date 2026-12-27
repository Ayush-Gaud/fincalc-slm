# Post-hoc analysis of questions with the same evidence

This analysis was added after the original evaluation. It uses saved test predictions and did not affect checkpoint selection or the primary metrics.

The filtered test questions were grouped by identical evidence text. A group was included when it contained exactly two question IDs, the questions differed, and their reference results differed. A pair counts as correct only when both answers are correct.

| Subset | Pairs | E3: both correct | E4: both correct |
|---|---:|---:|---:|
| All eligible pairs | 111 | 13 | 79 |
| E3 and E4 executed both questions | 84 | 13 | 59 |

E4 answered both questions correctly more often on these pairs. This is a descriptive comparison and does not establish why the models differed. These pairs are separate from the 12 hand-authored diagnostic pairs.

With the local FinQA data and saved predictions, run:

```shell
python -m src.paired_analysis results/private/fincalc-eval-v2
```

The command prints aggregate counts only.
