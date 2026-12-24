# Small models on a laptop: what worked and what did not

I tried to make small open language models (0.8B to 9B) better at maths and science with one laptop, a balance of Colab units and Kaggle's weekly GPU hours. This is the report and the evidence. The full write-up is in [`paper/paper.pdf`](paper/paper.pdf). Its appendices give the methods in detail, every experiment including the failed ones, and the reading behind the plans.

**Short answer: yes, there are gains, with a catch.** The largest came from longer answers. Pair training added a small one on the final exam, but only when the model has room for long answers. Nothing new was discovered, and no public record was beaten.

![Main comparisons with 95% ranges](paper/figures/fig_main_changes.png)

## What helped

| Step | Model | Before | After | Change (95% range) |
|---|---|---|---|---|
| More room to answer (4,096 to 16,384 tokens), science | Qwen3.5-2B, untrained | 43.4% | 58.2% | +14.8 [+11.9, +17.7] |
| More room to answer, unseen maths | Qwen3.5-2B, untrained | 65.6% | 77.5% | +11.9 [+9.4, +14.4] |
| Votes weighted by a small trained judge, harder + science questions | Qwen3.5-2B, untrained | plain vote | judged vote | +6.3 [+4.7, +7.9] |
| Training on its own right answers, unseen maths | Qwen3.5-0.8B | 32.6% | 39.4% | +6.8 [+4.3, +9.2] |
| **Training on pairs of its own right and wrong answers, final exam used once** | Qwen3.5-2B | 79.3% | **81.7%** | **+2.5 [+0.5, +4.4]** |

The pair training was kept by a rule fixed in advance. A control trained on only the right half of the same pairs showed no gain on the earlier tests (it did not take the exam), so the gain came with the wrong answers (one training run). It has a price: answers are 1.5 to 2.1 times as long, and on the harder test 24.9% do not finish (2.6% before). The exam gain came from word problems only.

**The catch.** If answers are stopped at 8,192 tokens, the pair-trained model is 13.3 points *worse* than the untrained one on harder maths and science. There the two cross near 14,000 tokens. On the exam they cross near 6,700, and a gain is shown from about 10,000. And on science, two untrained answers picked by the trained judge beat one answer of the pair-trained model by 4.4 points [+1.1, +7.7] for about the same generated tokens. Both were worked out from the saved answers after the results were known.

![Score against answer limit, before and after pair training](paper/figures/fig_score_by_token_limit.png)

## What did not work, or could not be shown

| Step | Result |
|---|---|
| Training on 8,580 or 19,785 outside reference solutions (0.8B) | No gain on unseen maths, about 13 points worse on brand-new questions |
| Training on the right half of the pairs, or on 2,700 own right answers (2B) | No gain shown |
| The same pairs on a second family (Nanbeige 3B) | +1.2 [-1.1, +3.6] over 1,454 questions: not shown |
| The same pairs on SmolSwarm-9B | Test unfinished. The untrained model already gets 92.4% right, so the test is too easy for it |
| Models writing search rules for an open grid puzzle | 155 rules tested in the search loop, none kept |
| Search without a model on that puzzle | Equal to the public leaderboard for one size (63 points, n = 33), one to three points short for 19 others |
| Teams of mixed models | Not shown to beat their strongest member on two small tasks. An early win came from a faulty prompt |

![The 0.8B model trained on its own right answers or on outside solutions](paper/figures/fig_small_model_sources.png)

Outside solutions taught the small model to finish its answers, not to get them right.

## Check it yourself

```bash
python3 -m pip install numpy
python3 check.py
```

This takes a few seconds. It recomputes the main numbers above from `results/` and checks with whole-number arithmetic that no four points of any grid in `grids/` lie on a line or a circle.

| Path | What it is |
|---|---|
| `paper/` | The paper (PDF and source) |
| `results/answers.csv.gz` | 52,574 graded answers: model, test, question id, right or wrong, cut off, tokens. No question text |
| `results/judge.csv` | The votes with and without the judge, per question |
| `grids/` | Best point sets found, sizes 31 to 50 |
| `train/` | The training code. `train_pref.py` is the pair trainer |
| `check.py` | Recomputes the numbers |

## Limits

- Each arm was trained once, with one seed.
- The gain from pair training holds at a 16,384-token limit. At lower limits it shrinks or turns into a loss, and on science the same number of generated tokens did better as two answers and a judge.
- Two of the test sets were written by an AI model. They are not published, so that they stay unseen.
- Trained weights are not released.
- The paper is not peer reviewed.

I worked alone with AI tools. They helped plan, write and review the code, check the statistics, check answer keys and write the text. The paper's disclosure section has the details. I am responsible for the content.

Code: MIT licence. The public leaderboard values for the grid puzzle come from [MinMax Arena](https://minmaxarena.com/problems/no-four-on-a-circle) (CC BY 4.0), read on 22 December 2026.
