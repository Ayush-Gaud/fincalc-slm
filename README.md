# FinCalc

**Does fine-tuning help a small language model choose the right calculation, or mainly help it produce a program that runs?**

FinCalc uses [FinQA](https://github.com/czyssrs/FinQA) to compare prompting and QLoRA for short arithmetic programs. Each input includes the question and annotated supporting facts. The model selects operands and operations. A restricted Python calculator executes them.

Fine-tuning [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) raised accuracy on 1,004 filtered test questions from **25.5% with three-shot prompting to 74.3%**. On 385 of those questions, the three-shot model produced an executable but incorrect program and the fine-tuned model produced the correct result.

## Results

### Final test

All four systems were evaluated on the same 1,004 public test questions.

| Run | Method | Correct | Accuracy | Executable or numeric but wrong | Failed |
|---|---|---:|---:|---:|---:|
| E1 | Base model, direct numerical answer | 12 | 1.2% | 493 | 499 |
| E2 | Base model, zero-shot program | 16 | 1.6% | 45 | 943 |
| E3 | Base model, three-shot program | 256 | 25.5% | 551 | 197 |
| E4 | QLoRA, epoch 2 | 746 | 74.3% | 257 | 1 |

E3 receives three [fixed training demonstrations](data/evaluation.json). E2 and E4 receive identical prompts. "Failed" means the output could not be parsed or executed under the strict scoring rules.

E1 reached the 96-token generation limit on 429 of 1,004 questions, so its score reflects this fixed output budget and strict parsing rule. E4 matched the normalised reference program exactly on 695 questions and matched the reference number on 746.

The primary score uses strict parsing. A secondary check removes one leading `Program:` label or one pair of plain Markdown fences. This recovered no additional correct answers for any program-based run, so accuracy after wrapper removal is the same as the strict accuracy above.

### Changes on the same questions

| Comparison | Failure → correct | Wrong → correct | Correct → wrong | Failure → wrong |
|---|---:|---:|---:|---:|
| E2 → E4 | 707 | 27 | 4 | 235 |
| E3 → E4 | 134 | 385 | 29 | 62 |

Compared with E3, E4 corrected 519 questions and regressed on 29, a net gain of 490 questions (48.8 percentage points). Both systems were correct on 227 questions. See the [full transition counts](results/summary/test_transitions.csv).

E3 and E4 both produced executable programs on **807 questions**. On this subset, E3 got **256 (31.7%)** correct and E4 got **612 (75.8%)**. E4 corrected 385 of E3's incorrect answers, while 29 answers that E3 got right became incorrect with E4. Both were wrong on the remaining 166. This indicates that fine-tuning improved calculation selection even when both outputs could already execute.

This subset is defined by the outputs of both models, and E3 also receives three demonstrations. The full 1,004-question comparison remains the primary result. The other 134 questions that E4 corrected were failures for E3; those changes can reflect formatting, calculation, or both.

### Accuracy by number of reference steps

| Run | One step (597) | Two steps (407) |
|---|---:|---:|
| E1 | 11 (1.8%) | 1 (0.2%) |
| E2 | 16 (2.7%) | 0 (0.0%) |
| E3 | 194 (32.5%) | 62 (15.2%) |
| E4 | 478 (80.1%) | 268 (65.8%) |

### Examples

**Correction.** The question asks for the expected percentage change in aggregate principal payments of long-term debt from 2004 to 2005. The payments are 73,684 in 2004 and 109,435 in 2005.

| | Program | Result |
|---|---|---:|
| E3 | `divide(109435, 73684)` | 1.48519 |
| E4 and reference | `subtract(109435, 73684), divide(#0, 73684)` | 0.48519 |

E3 returned the ratio between the two years. E4 computed the change relative to the earlier year.

**Regression.** The question asks for the percentage growth in dividend yield from 2007 to 2008. The yield was 1.5% in 2007 and 2.9% in 2008.

| | Program | Result |
|---|---|---:|
| E3 and reference | `subtract(2.9, 1.5), divide(#0, 1.5)` | 0.93333 |
| E4 | `subtract(2.9%, 1.5%)` | 0.014 |

E4 returned the difference in percentage points and stopped before dividing by the original yield.

### Diagnostic pairs

Twelve separate hand-authored pairs change a value, reverse a comparison, or add a distractor. A pair passes only when both answers are correct.

| Run | Correct answers | Both answers correct | Value | Direction | Distractor |
|---|---:|---:|---:|---:|---:|
| E2 | 2/24 | 0/12 | 0/4 | 0/4 | 0/4 |
| E3 | 15/24 | 7/12 | 2/4 | 2/4 | 3/4 |
| E4 | 21/24 | 10/12 | 3/4 | 3/4 | 4/4 |

All aggregate tables are in [results/summary](results/summary). A separate [post-hoc analysis](notes/paired_analysis.md) compares test questions that share the same evidence.

## Training

The base model was loaded in 4-bit NF4 with double quantization and FP16 computation. LoRA adapters were attached to the attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and MLP projections (`gate_proj`, `up_proj`, `down_proj`), with rank 16, alpha 32, and dropout 0.05. This gave 18,464,768 trainable parameters, about 1.18% of the model.

Training used 5,424 examples for two epochs (678 scheduled updates), with an effective batch size of 16 (microbatch 2, gradient accumulation 8), learning rate 2e-4, cosine decay, 5% warmup, and seed 42. The loss covered only the target program and the end-of-turn token. The [training configuration](results/summary/training_config.json) records the model revision and package versions.

A short trial on 32 examples checked the training loop. Full training then started from the original base model with a fresh adapter. It took about 71 minutes on one NVIDIA T4 and peaked at 4.45 GiB of allocated GPU memory. Mean training loss was 0.1235 in epoch 1 and 0.0489 in epoch 2.

![Training loss, learning rate, and gradient norm](results/summary/training_curves.png)

### Checkpoint selection

| Run | Correct on 200 development questions |
|---|---:|
| E2 | 5 (2.5%) |
| E3 | 52 (26.0%) |
| E4, epoch 1 | 148 (74.0%) |
| E4, epoch 2 | 149 (74.5%) |

Epoch 2 was selected using development accuracy before running the test set. It answered only one more development question correctly than epoch 1.

## Evaluation protocol

- **Scope.** One or two steps using `add`, `subtract`, `multiply`, or `divide`. Every system receives the annotated evidence, which removes retrieval from the comparison. The source keys determine ordering. Only the evidence text appears in the prompts, including all three E3 demonstrations.
- **Selection.** The development subset contains 125 one-step and 75 two-step cases. It excludes pilot inputs and exact training overlaps. The checkpoint with higher strict execution accuracy is selected, with ties going to epoch 1.
- **Generation.** Greedy decoding in batches of four, with at most 96 new tokens.
- **Final score.** Compare numbers to `exe_ans` rounded to five decimal places. Invalid programs count as incorrect.
- **Diagnostics.** The diagnostic pairs were kept separate from training, prompting, and checkpoint selection.

See the [data documentation](data/README.md) and [data audit](notes/data_audit.md) for details.

## Development pilot

The pilot covered 20 development questions. The table records the original 60 outputs rescored with the current evaluator. These observations informed prompt development. The pilot is excluded from checkpoint selection and used different demonstrations from the final evaluation.

| Method | Correct | Returned a number but wrong | Failed to return a usable number |
|---|---:|---:|---:|
| Direct numeric answer | 2 | 5 | 13 |
| Zero-shot program | 0 | 0 | 20 |
| Three-shot program | 4 | 13 | 3 |

In one pilot example, total capital fell from 121.6 billion in 2007 to 108.4 billion in 2008. The question asks for the signed change in billions. The reference is `subtract(108.4, 121.6)`, which gives −13.2. The three-shot model returned `subtract(121.6, 108.4)`, which gives +13.2. Both programs execute, but the model reversed the years.

## Reproduce

With Python 3.10+ and the [pinned FinQA checkout](data/README.md), run from this directory:

```shell
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.prepare_eval
```

The builder checks the stored manifest against the source dataset and creates `FinCalc-eval.zip`.

To reproduce training and evaluation, import the [Kaggle notebook](notebooks/fincalc_kaggle.ipynb) into Kaggle and enable a GPU and internet. The first code cell defaults to the reviewed source commit [`943e3606832289960fb3b52e26eb7f075b9dee87`](https://github.com/Ayush-Gaud/fincalc-slm/commit/943e3606832289960fb3b52e26eb7f075b9dee87). The notebook published in the following documentation commit loads this revision automatically. Run the cells from top to bottom. The notebook checks out that commit, installs the recorded library versions while preserving Kaggle's PyTorch build, and reports any version differences. It builds the evaluation inputs from the same checkout and writes new evaluation results to `/kaggle/working/fincalc-eval-v3`.

GPU dependencies are listed separately in [requirements-eval.txt](requirements-eval.txt); [requirements.txt](requirements.txt) contains the CPU test dependency. The current evaluator requires a new output folder when starting from an archive created by the original evaluator. Historical predictions can still be rescored offline.

### Verification status

- The original training and evaluation were completed in one interactive Kaggle session. The original final evaluation took about 63 minutes.
- In a separate fresh Kaggle session on a Tesla T4, the saved epoch 2 adapter was loaded onto a fresh base model. All recorded library versions matched. All four development prompts matched the original inputs, and all four generated outputs matched with the adapter disabled and all four with it enabled. This checks repeatability on one batch.
- The cleaned sequential notebook and the updated evaluation checks have been checked locally on CPU. They have not been run end to end on Kaggle.

Model weights and individual predictions are kept outside this repository.

## Limitations

- Results apply to a filtered subset of FinQA with one- or two-step arithmetic and annotated supporting evidence. They are not directly comparable to results on the full FinQA benchmark.
- Training used one model and one random seed.
- The zero-shot baselines scored very low under strict output parsing, so the three-shot baseline is the more informative comparison.
- E4 still produced 257 executable but incorrect test answers. An executable program can use the wrong operands, constants, or operations.
- Some FinQA references express percentages as decimals, while others multiply by 100. The [data audit](notes/data_audit.md) also describes duplicate inputs and annotation inconsistencies.
- Public benchmark data may have appeared in the base model's pretraining data. This experiment does not measure that possibility.
- These results show improved agreement with reference calculations on this task. They do not by themselves establish general reasoning ability.

## Code map

- [Preprocessing](src/preprocessing.py) and [evaluation inputs](src/prepare_eval.py) define the splits, evidence order, and demonstration IDs.
- [Calculator](src/executor.py) and [metrics](src/metrics.py) validate the grammar, execute arithmetic, and rescore wrappers.
- [Kaggle evaluation](src/kaggle.py) switches adapters on the same backbone and stores completions, input hashes, token counts, and execution traces.
- [Reporting](src/report.py) computes transitions, per-step accuracy, paired diagnostics, and the training curves.
