# Week 6 Findings

## 1. Labeled examples and breakouts in training seasons (2021–2023)

810 player-seasons qualified (≥ 40 games, age ≤ 27, with a known next season).
40 of those were breakouts (≥ +5 PPG the following year), a rate of **4.9%**.
The class imbalance is significant: roughly 19 non-breakouts for every breakout.

## 2. Age cohorts and breakout rates

| Age group    | Players | Breakouts | Rate  |
|---|---|---|---|
| 22 or younger | 198    | 26        | 13.1% |
| 23–24         | 162    | 7         | 4.3%  |
| 25–27         | 194    | 7         | 3.6%  |

The youngest cohort (22 or younger) had the highest historical breakout rate at 13.1% —
roughly 3× higher than the 23–24 group and 3.6× higher than the 25–27 group.
However, 22-and-under players are also the smallest cohort relative to the others,
so the rate estimate carries more uncertainty (small sample caveat).

## 3. TS% and breakout outcomes

The TS% distributions for breakout and non-breakout players were nearly identical
in the training seasons:
- **No breakout:** median 0.575, mean 0.577
- **Breakout:** median 0.573, mean 0.571

Starting-season shooting efficiency does not appear to separate future breakouts
from non-breakouts on its own. This does not mean TS% is useless — it may
interact with other features — but it is not a strong standalone signal.

## 4. Baseline validation results (2023–24 season)

The historical-frequency baseline predicts "no breakout" for every player
(because breakouts are rare, the most common label dominates).

- Precision: 0.00 | Recall: 0.00 | F1: 0.00 | Average Precision: 0.042

This confirms that raw accuracy would be misleading — predicting zero breakouts
achieves ~95.8% accuracy but is useless as a scouting tool.

## 5. Logistic Regression validation results (2023–24 season)

- Precision: 0.063 | Recall: 0.545 | F1: 0.113 | Average Precision: 0.092

The model identifies 6 of the 11 actual 2024 breakouts (recall = 54.5%) but
generates many false positives (precision = 6.3%). Average precision improved
from 0.042 to 0.092 versus baseline — a meaningful improvement in ranking
ability even though raw precision is low.

## 6. Key limitation

The model is overfitted to age: with `class_weight="balanced"` and young players
breaking out at 13%, it assigns very high scores to 22-year-olds regardless of
their actual stats. The top 9 of 10 predictions are young players who did NOT
break out. This suggests age alone is driving most of the score, and the model
needs age-conditional features or a threshold calibration before it is usable
for real scouting.

A second limitation: 74 total breakouts across five seasons is a small positive
class. Validation on one season (11 breakouts) makes precision/F1 estimates noisy.

## 7. Features used and why next-season fields were excluded

**Features in X:** `age`, `g`, `mp_per_game`, `pts_per_game`, `ts_percent`
These are all statistics known at the end of the starting season.

**Excluded:** `next_ppg`, `next_mpg`, `next_games`, `next_ts`, `ppg_change`, `ts_change`
These columns describe what happened *after* the season being predicted. Using
them as inputs would give the model direct knowledge of the answer (data leakage),
making validation metrics artificially perfect and the model worthless in practice.
