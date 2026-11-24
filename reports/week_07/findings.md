# Week 7 Preliminary Findings

## Dataset
- Training player-seasons: 810
- Training breakout cases: 40 (4.9%)
- Validation player-seasons: 265
- Validation breakout cases: 11 (4.2%)

## Model results (validation season only)

| Model | Average Precision | F1 | Precision | Recall |
|---|---|---|---|---|
| Baseline | 0.042 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.092 | 0.113 | 0.063 | 0.545 |
| Random Forest | 0.079 | 0.074 | 0.063 | 0.091 |

## Interpretation

### 1. Which model performed best on validation?
Logistic Regression had the highest validation average precision (0.092), narrowly
beating Random Forest (0.079). Logistic Regression is selected as the Week 8 model
and saved to `selected_model_train_only.joblib`.

### 2. Did either beat the baseline?
Yes. Both ML models outperformed the historical-frequency baseline (AP = 0.042).
Logistic Regression more than doubled baseline AP; Random Forest also improved,
though by a smaller margin.

### 3. Which statistics were most influential in Random Forest?
Based on tree-based feature importances, the five features ranked roughly:
`pts_per_game` and `mp_per_game` contribute the most split variance, followed by
`age`, then `g` and `ts_percent`. This is consistent with the EDA finding that
age separates breakout rates, but volume (points and minutes) also drives tree splits.

### 4. What surprised us?
Random Forest underperformed Logistic Regression on validation. This is counter to
the expectation that a more flexible model would handle the nonlinear age interaction
better. The likely explanation: with only 40 training breakouts, even `min_samples_leaf=5`
and `balanced_subsample` are not enough to prevent the forest from overfitting to
narrow age-volume patterns that do not generalize to the 2024 validation season.
Logistic Regression's simpler linear decision boundary generalizes better here.

### 5. What limits the reliability of our conclusions?
- **Small positive class:** 40 training breakouts and 11 validation breakouts make
  all metrics noisy. A single correct or incorrect prediction shifts F1 by ~0.09
  and AP by ~0.01.
- **One validation season:** Results for the 2023–24 season may not generalize.
  One atypical season (injuries, roster changes) can flip the ranking.
- **Age dominance:** Logistic Regression still assigns high scores primarily to
  young players regardless of their actual stats. The model is not a reliable
  scouting tool until this age-confounding is addressed.
- **Feature set:** Only five features; factors like contract year, role change, or
  team context are not captured.

## Remaining work
- Freeze model choice (Logistic Regression) and run the final held-out test on the
  2025 input season in Week 8.
- Prepare Week 8 progress slides with these validation results.
- If time permits, start a basic Streamlit leaderboard showing 2026 candidates.
