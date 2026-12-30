# Data

The questions come from [FinQA](https://github.com/czyssrs/FinQA) (MIT licence). The dataset isn't copied into this repository. To download the version I used, run this from the main folder:

```shell
git clone https://github.com/czyssrs/FinQA.git data/raw/FinQA
git -C data/raw/FinQA checkout --detach 0f16e2867befa6840783e58be38c9efb9229d742
```

## Which questions I kept

I kept a question if its reference program has one or two steps using `add`, `subtract`, `multiply` or `divide`, and if FinQA marks the facts needed to answer it. I used FinQA's own train, development and test splits.

| Split | All questions | Kept |
|---|---:|---:|
| Train | 6,251 | 5,424 |
| Development | 883 | 767 |
| Test | 1,147 | 1,004 |

## What the model sees

The model sees the question and the facts, in the order they appear in the report. FinQA's labels, such as `text_0` and `table_2`, are only used for sorting. The answer and the reference program are never shown for the question being asked. In E3, the prompt also has three solved examples from the training set.

## How answers are compared

- The model's result is compared with FinQA's `exe_ans`, which is the result of running the reference program.
- Results are rounded to five decimal places.
- `23.6%` is read as 0.236, `const_1000000` as 1,000,000 and `const_m1` as -1.

## Files

| File | What it contains |
|---|---|
| `split_manifest.json` | The IDs of the questions I kept |
| `evaluation.json` | The three examples used in E3, the settings for picking 200 development questions, and the 20 questions I used to try out prompts |
| `diagnostic_pairs.jsonl` | The 12 pairs of questions I wrote. They were not used for training or for choosing the epoch |
