# Project D — Week 6: Exploratory Analysis & First ML Model

**Project:** NBA Breakout Radar  
**Group:** Eclipse Analytics — Project D  
**Week:** 6 (November 2–8, 2026)  
**Focus:** Exploratory data analysis (EDA), chronological data splits, baseline predictions, and Logistic Regression  
**Expected effort:** About 5–7 hours per member (2 members; shared learning)

## Objective

Use the labeled player-season dataset from Week 5 to **investigate what past breakout players have in common** and train our **first supervised machine learning model**. Everyone should understand where the labels come from, what the model sees, and how we check whether it works on unseen seasons.

> **This week's finish line:** At least **2 useful EDA charts**, a simple non-ML baseline, **one working Logistic Regression model**, and **honest validation results**. **Do not build Random Forest or the Streamlit website yet.** Those come later.

### Before you start

You need the Week 5 output:

- `data/processed/labeled_breakouts.csv` — known historical outcomes, including `breakout_next_year`.
- `data/processed/prediction_inputs_2025_26.csv` — future prediction candidates; **do not use these for model training or validation**.
- `src/build_breakout_labels.py` — the reproducible Week 5 processing script.

**Expected column names in `labeled_breakouts.csv`:** `player_id`, `player`, `season`, `age`, `g`, `mp_per_game`, `pts_per_game`, `ts_percent`, `breakout_next_year`. Week 5 also kept `next_ppg`, `next_mpg`, `next_games`, `next_ts`, `ppg_change`, and `ts_change` for *checking labels only*.

**Confirm the team's age cutoff:** The Week 5 instructions use starting age **27 or younger**. If your research proposal says **26 or younger**, decide on **one definition**, update Week 5, and recreate the labels before starting Week 6.

### This week's folder structure

```text
NBA-Breakout-Radar/
├── assignments/
│   ├── week_05.md
│   └── week_06.md
├── data/
│   └── processed/
│       ├── labeled_breakouts.csv
│       └── prediction_inputs_2025_26.csv
├── src/
│   ├── build_breakout_labels.py
│   ├── week06_eda.py
│   └── train_logistic.py
├── reports/
│   └── week_06/
│       ├── breakout_rate_by_age.png
│       ├── ts_by_breakout.png
│       ├── age_cohort_summary.csv
│       ├── validation_metrics.csv
│       ├── validation_predictions.csv
│       └── findings.md
└── requirements.txt
```

If packages are missing, install the required libraries from the repository root:

```bash
python -m pip install pandas numpy matplotlib scikit-learn
```

Keep dependencies in `requirements.txt` as well. Only commit data files to GitHub if the source license permits redistribution; otherwise commit scripts, figures, and instructions.

---

## Assignment 1 — Load and check the labeled dataset

Create `src/week06_eda.py`. Run it from the **repository root**.

```python
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA = Path("data/processed/labeled_breakouts.csv")
OUT = Path("reports/week_06")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA, dtype={"player_id": "string"})
df.columns = df.columns.str.strip()

required = [
    "player_id", "player", "season", "age", "g",
    "mp_per_game", "pts_per_game", "ts_percent", "breakout_next_year"
]
missing = sorted(set(required) - set(df.columns))
if missing:
    raise ValueError(f"Missing Week 5 columns: {missing}")

for col in ["season", "age", "g", "mp_per_game", "pts_per_game", "ts_percent", "breakout_next_year"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("Rows and columns:", df.shape)
print("Rows by season:\n", df.groupby("season").size())
print("Missing values:\n", df[required].isna().sum())
print("Breakout labels:\n", df["breakout_next_year"].value_counts(dropna=False))

assert not df.duplicated(["player_id", "season"]).any()
assert df["breakout_next_year"].isin([0, 1]).all()
assert df["season"].between(2021, 2025).all()
```

**Syntax explained**

- `Path(...)`: A cross-platform way to specify file locations.
- `mkdir(parents=True, exist_ok=True)`: Makes the report folder if it does not exist.
- `pd.read_csv(...)`: Loads the labeled examples as a DataFrame.
- `pd.to_numeric(..., errors="coerce")`: Turns values into numbers; invalid text becomes missing.
- `.groupby("season").size()`: Counts examples from each input season.
- `.value_counts()`: Counts breakout (`1`) versus non-breakout (`0`) examples.
- `assert`: Stops the program if an important integrity condition is false.

**Check before continuing:** If the Week 5 dataset is empty, contains only one label (`0` or `1`), or is missing seasons, **report that issue instead of forcing the model to run**. There may be too few breakouts under the +5 PPG definition.

### Our ML target and features

- **Target (`y`)**: `breakout_next_year`, where `1` means a historical breakout and `0` means no breakout.
- **Features (`X`)**: Statistics from the **starting season** only.
- **Not allowed in X**: `next_ppg`, `next_mpg`, `next_games`, `next_ts`, `ppg_change`, `ts_change`, or any other next-season information.

> **Why?** Predicting whether a player *will* break out cannot require knowing what they scored *after* the breakout. Using future information as an input is called **data leakage**.

---

## Assignment 2 — EDA: Who breaks out historically?

**EDA** means **exploratory data analysis**. Before training ML, look at how breakout outcomes differ across age groups and shooting efficiency. These are *associations*, not proof of cause and effect.

For exploratory comparisons that might influence feature selection, work from **training seasons only**, so the team does not use later evaluation seasons to design the model.

Add the following **after Assignment 1** in `src/week06_eda.py`.

### A. Compare breakout rates across age groups

```python
train_eda = df.loc[df["season"].between(2021, 2023)].copy()

train_eda["age_group"] = pd.cut(
    train_eda["age"],
    bins=[-float("inf"), 22, 24, 27],
    labels=["22 or younger", "23–24", "25–27"]
)

age_summary = (
    train_eda.groupby("age_group", observed=True)["breakout_next_year"]
    .agg(total="size", breakouts="sum", breakout_rate="mean")
)
print("Breakouts by age group:\n", age_summary)
age_summary.to_csv(OUT / "age_cohort_summary.csv")

ax = (age_summary["breakout_rate"] * 100).plot(kind="bar")
ax.set_title("Historical breakout rate by age group (training seasons)")
ax.set_xlabel("Starting-season age")
ax.set_ylabel("Breakout rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUT / "breakout_rate_by_age.png", dpi=160)
plt.close()
```

**Syntax explained**

- `.loc[...].copy()`: Creates a separate DataFrame for the early training seasons.
- `pd.cut(...)`: Places numerical ages into categories (age cohorts).
- `bins=[-float("inf"), 22, 24, 27]`: Sets the age boundaries; with the default right-closed intervals, the groups cover ages 22 and younger, 23–24, and 25–27.
- `.agg(total="size", breakouts="sum", breakout_rate="mean")`: Counts players, counts `1` labels, and computes the fraction that broke out.
- `* 100`: Converts a fraction such as `0.08` to a percentage such as `8%`.
- `.savefig(...)`: Saves a shareable graph for the Week 8 slides.

**Questions to answer:** Which age cohort had the highest historical breakout rate? How many examples were in each cohort? If a group is small, could that rate be misleading?

### B. Compare shooting efficiency

```python
shooting_groups = [
    train_eda.loc[train_eda["breakout_next_year"].eq(0), "ts_percent"].dropna(),
    train_eda.loc[train_eda["breakout_next_year"].eq(1), "ts_percent"].dropna()
]

if all(len(group) > 0 for group in shooting_groups):
    plt.boxplot(shooting_groups, tick_labels=["No breakout", "Breakout"])
    plt.title("Starting-season TS% by next-year outcome (training seasons)")
    plt.ylabel("True shooting percentage (0–1 scale)")
    plt.tight_layout()
    plt.savefig(OUT / "ts_by_breakout.png", dpi=160)
    plt.close()
else:
    print("Cannot make TS% comparison: one label group has no valid values.")
```

**Syntax explained**

- `.eq(0)` / `.eq(1)`: Selects the two outcome groups.
- `.dropna()`: Excludes missing shooting percentages for *this chart only*.
- `plt.boxplot(...)`: Shows the distributions of TS% for both groups.
- `if all(...)`: Prevents plotting an empty group.

**Questions to answer:** Are the TS% distributions different? Is the difference large, small, or unclear? **Do not claim TS% causes breakouts.**

### C. Report the overall breakout rate

```python
print("Training examples:", len(train_eda))
print("Training breakouts:", int(train_eda["breakout_next_year"].sum()))
print("Training breakout rate:", f"{train_eda['breakout_next_year'].mean():.1%}")
```

A rare positive class is an important finding. If only a small fraction of observations are breakouts, **accuracy by itself will be misleading**.

**EDA deliverables:** Two PNG charts, `age_cohort_summary.csv`, and **2–3 short observations** explaining what the charts do or do not suggest. If a chart cannot be produced because the data has too few positives, document that instead of inventing results.

---

## Assignment 3 — Split data chronologically (avoid future leakage)

Create `src/train_logistic.py`. Start with this code:

```python
from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score

DATA = Path("data/processed/labeled_breakouts.csv")
OUT = Path("reports/week_06")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
df["season"] = pd.to_numeric(df["season"], errors="coerce")

# Inputs available BEFORE the following season. No next-year columns.
features = ["age", "g", "mp_per_game", "pts_per_game", "ts_percent"]
target = "breakout_next_year"

required = features + ["season", target, "player"]
missing = sorted(set(required) - set(df.columns))
if missing:
    raise ValueError(f"Missing columns: {missing}")

for col in features + [target]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[target].isna().any():
    raise ValueError("Breakout labels must not be missing")

# Season is the ending year: 2021 = 2020–21.
train = df.loc[df["season"].between(2021, 2023)].copy()
val = df.loc[df["season"].eq(2024)].copy()
test = df.loc[df["season"].eq(2025)].copy()  # Leave untouched until Week 7.

print("Train:", len(train), "Validation:", len(val), "Held-out test:", len(test))
print("Train label counts:\n", train[target].value_counts())
print("Validation label counts:\n", val[target].value_counts())

if train.empty or val.empty:
    raise ValueError("Training or validation seasons have no labeled observations")
if train[target].nunique() < 2:
    raise ValueError("Training data needs both breakout and non-breakout examples")

X_train = train[features]
y_train = train[target].astype(int)
X_val = val[features]
y_val = val[target].astype(int)
```

### Why these seasons?

| Split | Starting-season years | What we use it for |
|---|---|---|
| **Training** | 2020–21, 2021–22, 2022–23 (`2021–2023`) | Teach the models historical patterns |
| **Validation** | 2023–24 (`2024`) | Check models without training on these cases |
| **Test (hold out)** | 2024–25 (`2025`) | Final evaluation after comparing models in Week 7 |
| **2026–27 candidates** | 2025–26 (`2026`) | Future predictions, not labeled model training |

Each labeled row uses its starting season's features and the **next season's known result**. No 2024 or 2025 player-season features are used to train this week's model.

**Syntax explained**

- `.between(2021, 2023)`: Chooses early years for training.
- `.eq(2024)`: Selects one later season for validation.
- `.copy()`: Keeps the original historical table unchanged.
- `X_train` / `X_val`: Player statistics for training and validation.
- `y_train` / `y_val`: Known breakout outcomes for those historical rows.
- `.nunique()`: Checks that training data includes both classes.

> **Important:** Do **not** randomly split rows here. Chronological evaluation is more realistic for a next-season forecasting project. Do not look at test-set performance to select the Week 6 or Week 7 model.

---

## Assignment 4 — Create a simple non-ML baseline

A **baseline** is a simple reference point. If an ML model cannot beat it, the model may not be adding useful predictive information.

Add the following code **after Assignment 3** in `src/train_logistic.py`.

```python
baseline = DummyClassifier(strategy="prior")
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_val)
baseline_prob = baseline.predict_proba(X_val)[:, 1]

print("Training breakout frequency:", f"{y_train.mean():.1%}")
print("Baseline predicted breakouts:", int(baseline_pred.sum()))
```

**Syntax explained**

- `DummyClassifier(strategy="prior")`: Predicts the most frequent training label and uses the training class frequencies for probabilities.
- `.fit(X_train, y_train)`: Learns the training breakout frequency (not player-specific patterns).
- `.predict(X_val)`: Produces `0`/`1` predictions for validation rows.
- `.predict_proba(X_val)[:, 1]`: Returns the estimated probability for class `1` (breakout).

**Question:** If breakouts are rare, why might a model that predicts “no breakout” for almost everyone still have high accuracy?

---

## Assignment 5 — Train Logistic Regression

**Logistic Regression** is a supervised **binary classification** model. It learns weights relating current player statistics to historical breakout outcomes and outputs a score that can be converted into a predicted probability.

Add the following **after Assignment 4** in `src/train_logistic.py`.

```python
logistic = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
)

logistic.fit(X_train, y_train)

logistic_pred = logistic.predict(X_val)
logistic_prob = logistic.predict_proba(X_val)[:, 1]
```

**Syntax explained**

- `make_pipeline(...)`: Runs data preparation and model training in the correct order.
- `SimpleImputer(strategy="median")`: Replaces missing input feature values using **training-set** medians.
- `StandardScaler()`: Scales features so variables like MPG and TS% are not on wildly different numerical scales.
- `LogisticRegression(...)`: Learns from labeled player-seasons.
- `max_iter=1000`: Allows additional iterations if needed for convergence.
- `class_weight="balanced"`: Gives minority breakouts more weight during training. This is a starting choice to test, **not** a guarantee of better results.
- `.fit(...)`: Fits the imputer, scaler, and Logistic Regression **only using training data**.
- `.predict(...)`: Turns model scores into class labels (by default, using a 0.5 decision threshold).
- `.predict_proba(...)[:, 1]`: Gets the predicted score for breakout class `1`.

**Why do we need Logistic Regression first?** It is a relatively understandable ML benchmark to compare with Week 7's more flexible Random Forest. It is not guaranteed to win or lose.

---

## Assignment 6 — Evaluate the baseline and Logistic Regression

Models must be judged by how they perform on **unseen validation seasons**, not by how well they fit the training rows.

### Key evaluation concepts

- **Precision:** Of the players predicted to break out, how many really did?
- **Recall:** Of the actual breakout players, how many did we identify?
- **F1:** A balance between precision and recall.
- **Average Precision (AP):** Summarizes precision–recall performance across prediction thresholds; particularly relevant when breakouts are uncommon.
- **Confusion matrix:** Counts correct predictions, false alarms, and missed breakouts (optional to add this week).

Add this to the **end of `src/train_logistic.py`**:

```python
def evaluate(name, y_true, predicted, probabilities):
    # AP cannot be meaningfully compared if validation has just one class.
    ap = (
        average_precision_score(y_true, probabilities)
        if y_true.nunique() == 2 else float("nan")
    )
    return {
        "model": name,
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
        "average_precision": ap
    }

results = pd.DataFrame([
    evaluate("Historical-frequency baseline", y_val, baseline_pred, baseline_prob),
    evaluate("Logistic Regression", y_val, logistic_pred, logistic_prob)
])

print("Validation results:\n", results.to_string(index=False))
results.to_csv(OUT / "validation_metrics.csv", index=False)

validation_predictions = val[["player", "season", target]].copy()
validation_predictions["logistic_probability"] = logistic_prob
validation_predictions["logistic_prediction"] = logistic_pred
validation_predictions["baseline_probability"] = baseline_prob
validation_predictions.to_csv(OUT / "validation_predictions.csv", index=False)

print("Highest Logistic Regression validation predictions:")
print(
    validation_predictions.sort_values(
        "logistic_probability", ascending=False
    ).head(10)
)
```

**Syntax explained**

- `def evaluate(...)`: Defines a function that calculates the same metrics for both models.
- `zero_division=0`: Reports 0 when precision or recall cannot be computed due to no predicted positives or no actual positives.
- `.nunique() == 2`: Checks whether both classes appear in the validation labels before computing AP.
- `pd.DataFrame([...])`: Builds a comparison table.
- `.sort_values(..., ascending=False).head(10)`: Shows ten highest-ranked *historical validation* examples.
- `.to_csv(...)`: Saves real results. **Do not invent metrics to fill the table.**

### How to interpret the results

- If Logistic Regression improves **precision, recall, F1, or AP** over the baseline, describe exactly which metrics improved.
- If it does **not** improve them, report that honestly. It may mean the features are weak, breakouts are rare, or there is too little training data.
- If one class is missing from validation, say that the holdout is too small for some metrics; consider expanding older historical seasons before claiming a model is reliable.
- These are **validation results**, not the final test performance. Week 7 will introduce Random Forest and compare models, then run a **single** final held-out test evaluation once the approach is chosen.
- A predicted score of `0.70` does **not automatically mean** a real-world 70% chance of breaking out; checking probability calibration can be a later extension.

---

## Assignment 7 — Write 2–3 findings and review each other's code

Create `reports/week_06/findings.md` with short answers to these prompts:

```markdown
# Week 6 Findings

1. How many labeled examples and breakouts were in the training seasons?
2. What age groups had the highest and lowest historical breakout rates?
3. Did starting-season TS% look different for breakout vs. non-breakout cases?
4. What was the baseline F1 and Average Precision on validation?
5. What was Logistic Regression's F1 and Average Precision on validation?
6. What limitation makes these results uncertain?
7. Which statistics were used as features? Why were next-season fields excluded?
```
---

## End-of-Week 6 Checklist

- [ ] Week 5 `labeled_breakouts.csv` is complete and checked.
- [ ] Starting-season eligibility rule (age ≤26 or ≤27) is consistent in the project.
- [ ] `src/week06_eda.py` runs successfully.
- [ ] `breakout_rate_by_age.png` and `age_cohort_summary.csv` created.
- [ ] `ts_by_breakout.png` created, or missing class documented.
- [ ] At least **2–3 observations** written from EDA (no fabricated conclusions).
- [ ] `src/train_logistic.py` runs successfully.
- [ ] Historical **train / validation / test** split is chronological.
- [ ] `X` contains only starting-season statistics; `y` is `breakout_next_year`.
- [ ] Historical-frequency baseline trained.
- [ ] Logistic Regression model trained using imputation and scaling inside a pipeline.
- [ ] Both models evaluated on validation using precision, recall, F1, and AP where possible.
- [ ] `validation_metrics.csv` and `validation_predictions.csv` saved.
- [ ] `reports/week_06/findings.md` completed with actual results and limitations.
- [ ] Both members contribute, review, and can explain the code.

### If Week 5 is still unfinished

**Do not rush to train on incorrect labels.** Finish merging, season matching, and breakout-label checks first. Minimum Week 6 progress in that case: finish the labeled dataset, produce one breakout-count summary and one meaningful chart, then begin Logistic Regression as soon as the labels are trusted.

### Week 7 preview

Train **Random Forest** on the *same training seasons*, compare it against Logistic Regression and the baseline on the *same validation season*, then evaluate your selected approach on the untouched test season. Prepare preliminary findings for **Week 8's mid-progress presentation**.
