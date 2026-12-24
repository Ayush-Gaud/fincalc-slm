# Tonight: trace 10 FinQA training records

Do this before any model code. Fill the blank lines yourself. Compare your number with `exe_ans`, not with `answer`. The two fields often use different units.

Dataset is already downloaded at `data/raw/FinQA/dataset/train.json`.

Filter check on the official splits, before any extra cleaning:

| Split | All examples | Keep 1–2 step add/subtract/multiply/divide |
|---|---:|---:|
| Train | 6,251 | 5,424 |
| Dev | 883 | 767 |
| Test | 1,147 | 1,004 |

That is a first count, not the frozen subset. Constants, negatives, and percent strings still need a scoring rule.

## What the model may see later

- `question`
- `gold_inds` supporting sentences

## What must stay hidden at evaluation time

- `program`
- `exe_ans`
- `answer`
- `steps`
- `explanation`

## Records to trace

For each record write: evidence used, your program, your number, whether it matches `exe_ans`, and anything confusing.

### 1. One-step divide
- id: `AAL/2018/page_13.pdf-2`
- question: what was the total operating expenses in 2018 in millions
- program: `divide(9896, 23.6%)`
- exe_ans: `41932.20339`
- answer: `41932`
- gold: year the 2018 of aircraft fuel expense is $9896; percent of total operating expenses is 23.6%
- your work:

### 2. One-step subtract
- id: `GIS/2008/page_83.pdf-1`
- question: what is the change in net assets from 2007 to 2008?
- program: `subtract(2309.9, 2303.0)`
- exe_ans: `6.9`
- gold: net assets of $2309.9 million as of may 25, 2008 and $2303.0 million as of may 27, 2007
- your work:

### 3. Two-step, and a unit trap
- id: `ADI/2009/page_49.pdf-1`
- question: what is the the interest expense in 2009?
- program: `divide(100, 100), divide(3.8, #0)`
- exe_ans: `3.8`
- answer: `380`
- gold: if libor changes by 100 basis points, our annual interest expense would change by $3.8 million
- your work:
- note: compute the program yourself. Then explain why `exe_ans` and `answer` differ.

### 4. Constant for unit conversion
- id: `CDNS/2018/page_32.pdf-2`
- question: how is net change in cash from financing activity affected by the share repurchase during december 20018, (in millions)?
- program: `multiply(1327657, 42.61), divide(#0, const_1000000)`
- exe_ans: `56.57146`
- answer: `56.6`
- gold: total shares purchased 1327657; average price $42.61
- your work:

### 5. Negative number
- id: `FBHS/2017/page_46.pdf-2`
- question: in 2015 what was the ratio of the defined benefit plan income to defined benefit plan recognition of actuarial losses
- program: `divide(6.1, -2.5)`
- exe_ans: `-2.44`
- answer: `2.44`
- gold: 2015 income 6.1; 2015 actuarial losses -2.5
- your work:

### 6. One-step add
- id: `PNC/2012/page_110.pdf-3`
- question: in millions, what is the total of home equity lines of credit?
- program: `add(15553, 7376)`
- exe_ans: `22929.0`
- gold: interest-only 15553; principal-and-interest 7376
- your work:

### 7. One-step multiply
- id: `CDW/2014/page_55.pdf-1`
- question: if you held 1000 shares on may 30, 2014, how much would you receive in dividends?
- program: `multiply(0.0425, 1000)`
- exe_ans: `42.5`
- gold: dividend amount $0.0425
- your work:

### 8. Percentage from two table facts
- id: `INTC/2013/page_71.pdf-4`
- question: what percentage of total cash and investments as of dec. 29 2012 was comprised of available-for-sale investments?
- program: `divide(14001, 26302)`
- exe_ans: `0.53232`
- answer: `53%`
- gold: available-for-sale 14001; total cash and investments 26302
- your work:

### 9. Constant in the numerator
- id: `KHC/2017/page_21.pdf-4`
- question: what percent of total facilities are leased?
- program: `divide(const_3, 83)`
- exe_ans: `0.03614`
- answer: `3.61%`
- gold: US leased 1; rest of world leased 2; 83 manufacturing facilities
- your work:
- note: `const_3` is not written in the evidence as the number 3. You have to add 1 + 2.

### 10. Two-step percent change, mixed evidence
- id: `ETR/2008/page_376.pdf-2`
- question: what is the percent change in net revenue between 2007 and 2008?
- program: `subtract(440.9, 442.3), divide(#0, 442.3)`
- exe_ans: `-0.00317`
- answer: `0.3%`
- gold: 2008 net revenue 440.9; 2007 net revenue 442.3
- your work:
- note: this is the wrong-denominator lesson. Dividing by 440.9 would also run, and it would be wrong.

## After the 10 traces

Write four sentences:

1. Which field will you score against?
I will score against exe_ans
2. How should `23.6%` and `const_1000000` be parsed?
They should be parsed using the pre-defined rules as percentage and constant, 0.236 and 1000000 in our case
3. Why can a valid program still be the wrong calculation?
If the numbers extracted from the context or their sequence in the formula are incorrect
4. Why does giving the model `gold_inds` change what the score measures?
Provides the same context holds evidence finding fixed so that the scorer can measure what the model computes from that evidence

Stop there tonight. Do not load a model.
