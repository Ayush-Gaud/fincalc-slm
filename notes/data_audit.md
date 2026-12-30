# FinQA data audit

These are the things I found while checking the filtered questions. An "input" here means the question together with its evidence, exactly as the model sees them.

| Split | Questions | Distinct inputs | Inputs with different reference numbers | Programs with a percent sign or constant |
|---|---:|---:|---:|---:|
| Train | 5,424 | 5,383 | 5 | 718 |
| Development | 767 | 762 | 0 | 130 |
| Test | 1,004 | 997 | 0 | 131 |

Two inputs appear in both training and development, and the evaluation leaves them out. No test input appears in training or development. This check only finds exact matches, so it can't rule out reworded questions.

## Conflicting references

`UNP/2006/page_33.pdf-2` and `UNP/2006/page_33.pdf-3` have the same question and evidence, but one reference is `subtract(145, 88)` and the other is `subtract(118, 145)`. I kept records like these as they are, so the references contain some noise.

## Percentages

FinQA isn't consistent about percentages. `DRE/2007/page_59.pdf-2` multiplies by 100 and has a reference of 1.69695, while `GS/2012/page_165.pdf-2` keeps the decimal, 0.23618. My prompt asks for decimals, so it conflicts with some references. I didn't rescale any predictions to make them match.

## Checks on the references

- The calculator reproduces the reference answer for all 7,195 filtered questions. This shows that the programs run correctly, not that every annotation is right.
- A value such as `23.6%` is read as 0.236, and `const_m1` means −1. Only the final result is rounded.
