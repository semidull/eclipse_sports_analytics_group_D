# Project D — Week 7: Random Forest & Model Comparison

**Project:** NBA Breakout Radar  
**Group:** Eclipse Analytics — Project D  
**Week:** 7 (November 9–15, 2026)  
**Team:** 2 members + Project Manager  
**Focus:** Finalize Logistic Regression, train Random Forest, and compare models on the **same validation season**  
**Estimated effort:** 4–6 hours per member, depending on Week 6 progress

## Objective

Our question is: **Which player characteristics—age, playing time, scoring volume, and shooting efficiency—are the strongest predictors of an NBA scoring breakout in the following season?**

In Week 6, we explored historical breakouts and started Logistic Regression. In Week 7, we will **finish that first model**, train a **Random Forest classifier**, and compare their performance with a simple baseline. The goal is not to claim a model is perfect; it is to show which approach works better on historical data it did not train on.

> **Minimum finish line:** A working Logistic Regression model, a working Random Forest model, one honest validation comparison table, and 2–3 preliminary findings for the Week 8 progress presentation. **Do not build KNN, K-means, or a complex dashboard.**

### Before you begin

Confirm the following Week 5–6 files exist:

- `data/processed/labeled_breakouts.csv` — historical player-seasons with `breakout_next_year` labels.
- `src/train_logistic.py` — the Week 6 baseline and Logistic Regression implementation.
- `reports/week_06/validation_metrics.csv` — if Week 6 modeling is complete.
- `reports/week_06/breakout_rate_by_age.png` and `reports/week_06/ts_by_breakout.png` — or documented reasons they could not be created.

If the Week 6 model is **not finished**, complete that first. Do not rush through mislabeled data. Verify that the age cutoff is consistent throughout the project (the earlier materials alternated between age ≤26 and ≤27).

### Project structure

```text
NBA-Breakout-Radar/
├── assignments/
│   ├── week_06.md
│   └── week_07.md
├── data/
│   └── processed/
│       └── labeled_breakouts.csv
├── src/
│   ├── train_logistic.py
│   └── train_random_forest.py
├── reports/
│   ├── week_06/
│   └── week_07/
│       ├── validation_model_comparison.csv
│       ├── validation_predictions.csv
│       ├── validation_model_comparison.png
│       ├── random_forest_feature_importance.png
│       ├── selected_model.json
│       ├── selected_model_train_only.joblib
│       └── findings.md
└── requirements.txt
```

Install required libraries (if not already installed):

```bash
python -m pip install pandas numpy matplotlib scikit-learn joblib
```

---

## Assignment 1 — Finalize and check Logistic Regression

Before starting a new model, both members should run the Week 6 Logistic Regression script and confirm:

- [ ] `labeled_breakouts.csv` was built from **verified historical labels**.
- [ ] There are breakout (`1`) **and** non-breakout (`0`) examples in the training data.
- [ ] All input features come from the **starting season only**.
- [ ] Training is on input seasons ending in **2021–2023**.
- [ ] Validation is on the input season ending in **2024**.
- [ ] The input season ending in **2025 is untouched** (reserved for final testing in Week 8).
- [ ] The baseline and Logistic Regression both produce validation predictions.

**Key idea:** You cannot meaningfully compare two models if one gets different seasons, labels, or input features.

**Quick teach-back:** What does `.fit(X_train, y_train)` do? Why can't `next_ppg` be in `X_train`?

---

## Assignment 2 — Understand Random Forest

**Random Forest** is a classification algorithm made of many decision trees. Each tree learns statistical splits in the historical data, and the forest combines their predictions. Unlike Logistic Regression's weighted linear score, trees can capture nonlinear patterns and interactions among features.

For example, a tree might learn that different combinations of **age**, **minutes**, and **efficiency** have different historical breakout frequencies. We do **not** hand-code these basketball rules; the algorithm learns them from the training data.

**Important:** Random Forest is **not automatically better** than Logistic Regression. With relatively few historical breakouts, a flexible model can overfit. We have to check its results on the validation season.

**Questions to discuss:**

1. What is a decision tree?
2. Why does Random Forest combine many trees?
3. What does *overfitting* mean in this project?
4. Why should the two models use the same training and validation data?

---

## Assignment 3 — Train Random Forest and compare models

Create **`src/train_random_forest.py`**. This is a complete starter script; run it from the **repository root**.

```python
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score, recall_score
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data/processed/labeled_breakouts.csv")
OUT = Path("reports/week_07")
OUT.mkdir(parents=True, exist_ok=True)

# Keep features identical to Week 6 so comparisons are fair.
FEATURES = ["age", "g", "mp_per_game", "pts_per_game", "ts_percent"]
TARGET = "breakout_next_year"

df = pd.read_csv(DATA)
required = FEATURES + ["player", "season", TARGET]
missing = sorted(set(required) - set(df.columns))
if missing:
    raise ValueError(f"Missing columns: {missing}")

for col in FEATURES + ["season", TARGET]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[TARGET].isna().any():
    raise ValueError("Check missing breakout labels before training")

# 2021 = the 2020-21 NBA season. Keep 2025 held out for Week 8.
train = df.loc[df["season"].between(2021, 2023)].copy()
val = df.loc[df["season"].eq(2024)].copy()

if train.empty or val.empty:
    raise ValueError("Training/validation rows are missing")
if train[TARGET].nunique() != 2 or val[TARGET].nunique() != 2:
    raise ValueError("Both training and validation need breakout and non-breakout cases; investigate or expand seasons")

X_train = train[FEATURES]
y_train = train[TARGET].astype(int)
X_val = val[FEATURES]
y_val = val[TARGET].astype(int)

models = {
    "Baseline": DummyClassifier(strategy="prior"),
    "Logistic Regression": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    ),
    "Random Forest": make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
    )
}

def evaluate(name, true, predicted, probabilities):
    return {
        "model": name,
        "precision": precision_score(true, predicted, zero_division=0),
        "recall": recall_score(true, predicted, zero_division=0),
        "f1": f1_score(true, predicted, zero_division=0),
        "average_precision": average_precision_score(true, probabilities)
    }

rows = []
validation_predictions = val[["player", "season", TARGET]].copy()

for name, model in models.items():
    model.fit(X_train, y_train)
    predicted = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]
    rows.append(evaluate(name, y_val, predicted, probabilities))
    short_name = name.lower().replace(" ", "_")
    validation_predictions[f"{short_name}_score"] = probabilities

comparison = pd.DataFrame(rows)
print(comparison.to_string(index=False))
comparison.to_csv(OUT / "validation_model_comparison.csv", index=False)
validation_predictions.to_csv(OUT / "validation_predictions.csv", index=False)

ax = comparison.plot.bar(
    x="model", y="average_precision", legend=False, rot=0
)
ax.set_ylim(0, 1)
ax.set_ylabel("Average precision (validation)")
ax.set_title("Breakout model comparison — validation season")
plt.tight_layout()
plt.savefig(OUT / "validation_model_comparison.png", dpi=160)
plt.close()

# Feature importance is exploratory, NOT proof of cause and effect.
forest = models["Random Forest"].named_steps["randomforestclassifier"]
importance = pd.Series(forest.feature_importances_, index=FEATURES)
importance.sort_values().plot.barh(title="Random Forest feature importance")
plt.xlabel("Relative importance (tree-based)")
plt.tight_layout()
plt.savefig(OUT / "random_forest_feature_importance.png", dpi=160)
plt.close()

# Choose between the two ML models using validation AP ONLY.
# The historical-frequency baseline remains a reference for comparison.
ml_comparison = comparison.loc[comparison["model"] != "Baseline"]
selected_name = ml_comparison.sort_values(
    "average_precision", ascending=False
).iloc[0]["model"]

joblib.dump(models[selected_name], OUT / "selected_model_train_only.joblib")
(OUT / "selected_model.json").write_text(
    json.dumps({
        "selected_model": selected_name,
        "selection_metric": "validation average_precision",
        "features": FEATURES,
        "training_input_seasons": [2021, 2022, 2023],
        "validation_input_season": 2024,
        "test_input_season_untouched": 2025
    }, indent=2),
    encoding="utf-8"
)
print("Selected for Week 8 final testing:", selected_name)
```

### Syntax explained

| Code | Meaning |
|---|---|
| `RandomForestClassifier(...)` | Creates the Random Forest classification model. |
| `n_estimators=200` | Trains 200 decision trees. |
| `min_samples_leaf=5` | Requires at least 5 training rows in each terminal leaf, helping reduce overfitting. |
| `class_weight="balanced_subsample"` | Accounts for different class frequencies within tree bootstrap samples. It does not guarantee better results. |
| `random_state=42` | Makes the random training procedure reproducible. |
| `make_pipeline(...)` | Fits missing-value handling and the estimator together, using training data only. |
| `.fit(X_train, y_train)` | Learns patterns from historical training examples. |
| `.predict(X_val)` | Predicts `0` or `1` for the validation season. |
| `.predict_proba(X_val)[:, 1]` | Gets the model's score for class `1`, breakout. |
| `average_precision_score(...)` | Measures precision–recall ranking performance; helpful when breakouts are uncommon. |
| `.feature_importances_` | Shows which input features the trees used most for their splits; **not** causal proof. |
| `joblib.dump(...)` | Saves the fitted model so we can use the **same selected model** for Week 8's final test. |

**Note on probabilities:** Scores such as `0.70` are model estimates; they are **not necessarily calibrated 70% real-world probabilities**. Avoid claiming otherwise in the presentation.

### What to inspect

1. Which model has the highest **average precision** on the same validation season?
2. Does that model also have reasonable **precision, recall, and F1**?
3. Do either of the ML models improve over the **Baseline**? If neither does, report that honestly.
4. Which predictors look important in Random Forest? Are they consistent with the EDA charts?
5. Are there too few actual breakout cases to draw strong conclusions?

> **Do not evaluate on the 2025 input season yet.** That is the untouched final test. Do not tune models by looking at final test results.

---

## Assignment 4 — Write findings for Week 8

Create **`reports/week_07/findings.md`**. Fill in the actual results—**do not invent scores**.

```markdown
# Week 7 Preliminary Findings

## Dataset
- Training player-seasons: 
- Training breakout cases: 
- Validation player-seasons: 
- Validation breakout cases: 

## Model results (validation season only)
- Baseline average precision: 
- Logistic Regression average precision / F1: 
- Random Forest average precision / F1: 

## Interpretation
1. Which model performed best on validation?
2. Did either beat the baseline?
3. Which statistics were most influential in Random Forest?
4. What surprised us?
5. What limits the reliability of our conclusions?

## Remaining work
- Freeze model choice and run the final held-out test in Week 8.
- Prepare Week 8 progress slides.
- If time permits, start a basic Streamlit leaderboard.
```

**The model with the highest validation score is not guaranteed to be the best real-world model.** With few positive examples, the difference may be unstable. Say this clearly if the results are close.

---

## End-of-Week 7 Checklist

- [ ] Week 5 label data verified, including the agreed age cutoff.
- [ ] Week 6 Logistic Regression works and has validation results.
- [ ] Random Forest successfully trained on the **same training seasons** and **same features**.
- [ ] Baseline, Logistic Regression, and Random Forest compared using the **same validation season**.
- [ ] Precision, recall, F1, and average precision saved.
- [ ] `validation_model_comparison.csv` and `validation_predictions.csv` created.
- [ ] `validation_model_comparison.png` and `random_forest_feature_importance.png` created.
- [ ] Selected model saved to `selected_model_train_only.joblib` with metadata.
- [ ] Final test season **not used** for model selection.
- [ ] `reports/week_07/findings.md` contains actual findings and limitations.
- [ ] Both members can explain the models and contribute to GitHub.


### Week 8 preview

Prepare the **Eclipse mid-progress slides**, choose the final model based on **validation**, run **one held-out test**, and begin a **minimal Streamlit leaderboard** only if the research outputs are stable. Final presentation target: **Week 10 (November 30)**.
