# Questions that use the same facts

Some test questions use exactly the same facts but ask for different things. To get both right, the model has to follow the question and not just the numbers it sees.

I looked for facts shared by exactly two questions with different answers. A pair counts only if the model got both questions right.

| Pairs | Total | E3 got both right | E4 got both right |
|---|---:|---:|---:|
| All pairs | 111 | 13 | 80 |
| Pairs where every program ran | 84 | 13 | 61 |

I added this check after seeing the main results, and it wasn't used to choose the epoch. It shows that E4 did better on these pairs, but not why.

To run it on the `results` folder saved by the notebook:

```shell
python -m src.paired_analysis path/to/results
```
