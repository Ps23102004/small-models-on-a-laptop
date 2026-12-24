# Small models on a laptop: what worked and what did not

I tried to make small open language models (0.8B to 9B) better at maths and science with one laptop, a balance of Colab units and Kaggle's weekly GPU hours. This is the report and the evidence. The full write-up is in [`paper/paper.pdf`](paper/paper.pdf). Its appendices give the methods in detail, every experiment including the failed ones, and the reading behind the plans.

**Short answer: yes, there are gains.** The largest came from longer answers. Pair training added a small one on the final exam. Nothing new was discovered, and no public record was beaten.

## What helped

| Step | Model | Before | After | Change (95% range) |
|---|---|---|---|---|
| More room to answer (4,096 to 16,384 tokens), science | Qwen3.5-2B, untrained | 43.4% | 58.2% | +14.8 [+11.9, +17.7] |
| More room to answer, unseen maths | Qwen3.5-2B, untrained | 65.6% | 77.5% | +11.9 [+9.4, +14.4] |
| Votes weighted by a small trained judge, harder + science questions | Qwen3.5-2B, untrained | plain vote | judged vote | +6.3 [+4.7, +7.9] |
| Training on its own right answers, unseen maths | Qwen3.5-0.8B | 32.6% | 39.4% | +6.8 [+4.3, +9.2] |
| **Training on pairs of its own right and wrong answers, final exam used once** | Qwen3.5-2B | 79.3% | **81.7%** | **+2.5 [+0.5, +4.4]** |

The pair training was kept by a rule fixed in advance. A control trained on only the right half of the same pairs showed no gain on the earlier tests (it did not take the exam), so the wrong answers matter. It has a price: answers are 1.5 to 2.1 times as long, and on the harder test 24.9% do not finish (2.6% before). The exam gain came from word problems only.

## What did not work, or could not be shown

| Step | Result |
|---|---|
| Training on 8,580 or 19,785 outside reference solutions (0.8B) | No gain on unseen maths, about 13 points worse on brand-new questions |
| Training on the right half of the pairs, or on 2,700 own right answers (2B) | No gain shown |
| The same pairs on a second family (Nanbeige 3B) | +1.2 [-1.1, +3.6] over 1,454 questions: not shown |
| The same pairs on SmolSwarm-9B | Test unfinished. The untrained model already gets 92.4% right, so the test is too easy for it |
| Models writing search rules for an open grid puzzle | 155 rules tested in the search loop, none kept |
| Search without a model on that puzzle | Equal to the public leaderboard for one size (63 points, n = 33), one to three points short for 19 others |
| Teams of mixed models | Beat a single 9B model on one of two small tasks, but not shown to beat their strongest member |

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
- The gain from pair training holds at a 16,384-token limit and was not tested at equal token use.
- Two of the test sets were written by an AI model. They are not published, so that they stay unseen.
- Trained weights are not released.
- The paper is not peer reviewed.

I worked alone with AI tools. They helped plan, write and review the code, check the statistics, check answer keys and write the text. The paper's disclosure section has the details. I am responsible for the content.

Code: MIT licence. The public leaderboard values for the grid puzzle come from [MinMax Arena](https://minmaxarena.com/problems/no-four-on-a-circle) (CC BY 4.0), read on 22 December 2026.
