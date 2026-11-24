# Project D — Week 8 Progress Notes

Research question: Which player characteristics—age, playing time, scoring volume,
and shooting efficiency—are the strongest predictors of an NBA scoring breakout
in the following season?

Data source / seasons / eligibility:
- Kaggle dataset by Sumitro Datta (Basketball Reference player-season data)
- NBA seasons 2021–2026 (2020–21 through 2025–26)
- Eligibility: ≥ 40 games played in both the starting season and the following season
- Age cutoff: ≤ 27 in the starting season
- Breakout definition: PPG increase ≥ 5.0 from one season to the next
- Traded players: combined rows (e.g. "2TM") used instead of individual team rows

Historical eligible observations: 1,335
Number of historical breakouts: 74
Breakout rate: 5.5%

---

EDA finding 1 (breakout rate by age group — chart: reports/week_06/breakout_rate_by_age.png):
Players aged 22 or younger broke out at 13.1%, compared to 4.3% for ages 23–24
and 3.6% for ages 25–27. Youth is by far the strongest single predictor in
the training data, though the ≤22 group is also the smallest cohort (most
uncertainty in its rate estimate).

EDA finding 2 (TS% by breakout outcome — chart: reports/week_06/ts_by_breakout.png):
Starting-season true shooting percentage was nearly identical for breakout (median
0.573) and non-breakout (median 0.575) players. TS% alone is not a useful
standalone separator; it may still interact with other features in the models.

---

Models completed:
- Baseline (historical-frequency DummyClassifier)
- Logistic Regression (SimpleImputer → StandardScaler → LR, class_weight="balanced")
- Random Forest (SimpleImputer → RF, n_estimators=200, min_samples_leaf=5,
  class_weight="balanced_subsample")

Validation results (input season 2024, 265 players, 11 breakouts):

| Model               | AP    | F1    | Precision | Recall |
|---------------------|-------|-------|-----------|--------|
| Baseline            | 0.042 | 0.000 | 0.000     | 0.000  |
| Logistic Regression | 0.092 | 0.113 | 0.063     | 0.545  |
| Random Forest       | 0.079 | 0.074 | 0.063     | 0.091  |

Final held-out test results (input season 2025, 260 players, 23 breakouts):

| Model               | AP    | F1    | Precision | Recall |
|---------------------|-------|-------|-----------|--------|
| Logistic Regression | 0.189 | 0.256 | 0.160     | 0.652  |

Confusion matrix (test): TN=158, FP=79, FN=8, TP=15

Best model so far: Logistic Regression (selected on validation AP; confirmed on test)
Did it beat the simple baseline? Yes — validation AP 0.092 vs. baseline 0.042 (2.2×
improvement); test AP 0.189 is notably stronger than the baseline would achieve.

---

Main limitation:
Small positive class (74 total historical breakouts) makes all metrics noisy.
The model heavily weights youth — top predictions are almost all ≤22-year-old players,
regardless of their actual statistics. This is a known age-confounding issue.
One validation season (11 breakouts) makes the LR vs. RF comparison unstable;
results may not generalize to future seasons. Missing context: injuries, role
changes, contract incentives, and team situation are not modeled.

Remaining tasks before Week 10:
- Build a more complete Streamlit leaderboard (Week 9)
- Investigate age-conditional features or calibration to reduce age bias
- Final presentation slides with complete research story
- Both members practice explaining all project decisions
