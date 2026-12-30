# Fine-Tuning-Qwen

Can fine-tuning teach a small language model to pick the right calculation for a financial question? Or does it only teach the model to write its answer in the right format?

To find out, I fine-tuned [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) on questions from [FinQA](https://github.com/czyssrs/FinQA), a dataset made from company financial reports.

The model reads a question and the facts needed to answer it. It then writes a short program, such as `subtract(711, 438), divide(#0, 438)`, where `#0` is the result of the first step. A small Python calculator runs the program, so the model never does the maths itself.

On 1,004 test questions, the fine-tuned model got **76.0%** right. The base model got **25.5%** right, even with three solved examples in its prompt.

The [Kaggle notebook](https://www.kaggle.com/code/ayushgaud0410/fine-tuning-qwen) shows the full run with its outputs.

## Results

| Run | Setup | Correct | Wrong | Failed | Accuracy |
|---|---|---:|---:|---:|---:|
| E1 | Base model, asked for the number | 12 | 493 | 499 | 1.2% |
| E2 | Base model, asked for a program | 16 | 45 | 943 | 1.6% |
| E3 | Base model, asked for a program after three examples | 256 | 551 | 197 | 25.5% |
| E4 | Fine-tuned model, same prompt as E2 | 763 | 240 | 1 | 76.0% |

*Wrong* means the model gave a number, but not the right one. *Failed* means the output wasn't a number or a program that could run.

**Did the model only learn the format?** No. To check this, I split the test questions by whether both programs ran:

| Questions | Total | E3 correct | E4 correct |
|---|---:|---:|---:|
| Both programs ran | 806 | 256 | 618 |
| At least one program failed | 198 | 0 | 145 |
| All test questions | 1,004 | 256 | 763 |

The first row is the important one. Both models got the format right there, but E4 still got many more answers right. In that row, fine-tuning fixed 391 of E3's wrong answers and broke 29 that E3 had right.

**Two steps are harder than one.** E4 got 477 of the 597 one-step questions right (79.9%), and 286 of the 407 two-step questions (70.3%).

**Small changes in a question.** I wrote 12 pairs of similar questions. Between the two, I changed a number, swapped the direction of a comparison or added a fact that isn't needed. E4 got both questions right in 10 pairs, and E3 in 7.

All the result tables are in [results/summary](results/summary). I also [compared test questions that use the same facts](notes/paired_analysis.md).

### An answer it fixed

*What is the expected percentage change in aggregate principal payments of long-term debt from 2004 to 2005?*

| | Program | Result |
|---|---|---:|
| E3 | `divide(109435, 73684)` | 1.48519 |
| E4 (correct) | `subtract(109435, 73684), divide(#0, 73684)` | 0.48519 |

E3 only divided one year by the other. E4 found the change first, then divided by the earlier year.

### An answer it broke

*What was the percentage growth in the dividend yield from 2007 to 2008?*

| | Program | Result |
|---|---|---:|
| E3 (correct) | `subtract(2.9, 1.5), divide(#0, 1.5)` | 0.93333 |
| E4 | `subtract(2.9%, 1.5%)` | 0.014 |

E4 found the difference but didn't divide by the 2007 yield. The same mistake, on questions about the change in a rate, explains 8 of the 29 answers it broke.

## How it works

**Data.** I kept the questions that need one or two steps of adding, subtracting, multiplying or dividing. That gave 5,424 questions for training, 767 for development and 1,004 for testing. FinQA marks the facts needed for each question, and I give those to every setup. See [data](data/README.md) for details.

**Training.** I used QLoRA. The base model is loaded in 4-bit to save memory and its weights stay frozen. Only a small set of added weights is trained, about 1.18% of the model. I trained for two epochs, which took about 70 minutes on a Kaggle T4 GPU.

**Choosing the epoch.** I tried out the prompts on 20 development questions. I then tested both epochs on 200 others, before running the test set. Epoch 1 got 142 right and epoch 2 got 153, so I used epoch 2.

**Scoring.** An answer is correct if it matches the FinQA answer to five decimal places.

## Run it

Import the [training notebook](notebooks/fincalc_training.ipynb) into Kaggle, turn on the GPU and internet, and run it from top to bottom. It downloads the code and data itself.

To run the tests, use Python 3.10 or newer, download FinQA as shown in [data](data/README.md), and run:

```shell
python -m pip install -r requirements.txt
python -m pytest -q
```

## Limitations

- The model is given the right facts. A real system would have to find them first.
- I only used one-step and two-step questions, so these scores can't be compared with scores on all of FinQA.
- Results change a little between runs. I trained the model twice with the same settings. The first run got 74.3% on the test set, and the second got 76.0%. This page shows the second run, which is the one in the notebook.
- E1 and E2 score very low partly because the format rules are strict. E3 is the fairer comparison.
- E4 still got 240 questions wrong with programs that ran without any error.
- Some FinQA answers are inconsistent, for example in how they write percentages. I list some in the [data notes](notes/data_audit.md).
- FinQA is public, so the base model may have seen some of it before.

## Code

| File | What it does |
|---|---|
| [`src/preprocessing.py`](src/preprocessing.py) | Picks the questions and prepares the facts |
| [`src/prompts.py`](src/prompts.py) | The two prompts |
| [`src/executor.py`](src/executor.py) | The calculator |
| [`src/metrics.py`](src/metrics.py) | Marks an answer correct, wrong or failed |
| [`src/prepare_eval.py`](src/prepare_eval.py) | Builds the development and test questions |
| [`src/kaggle.py`](src/kaggle.py) | Runs the four setups |
| [`src/report.py`](src/report.py) | Writes the result tables |
| [`src/paired_analysis.py`](src/paired_analysis.py) | Compares questions that use the same facts |
