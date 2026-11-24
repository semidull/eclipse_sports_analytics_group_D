# Project D — Week 8: Mid-Progress Presentation & First Dashboard

**Project:** NBA Breakout Radar  
**Group:** Eclipse Analytics — Project D  
**Week:** 8 (November 16–22, 2026)  
**Team:** 2 members + Project Manager  
**Focus:** Present real preliminary research findings, finalize model evaluation, and start a **simple** Streamlit leaderboard  
**Estimated effort:** About 4–6 hours per member; **presentation comes first**

## Objective

This is Eclipse Analytics' **mid-progress presentation week**. We need to clearly explain the research question, where the NBA data came from, how we defined breakouts, what we found during EDA, and what our first models have achieved.

At the same time, we will finalize our chosen model and, if time permits, show a basic Streamlit leaderboard. **A working research pipeline and an honest presentation matter more than a polished website.**

**Research question:** Which player characteristics—age, playing time, scoring volume, and shooting efficiency—are the strongest predictors of an NBA scoring breakout in the following season?

### Before you begin

Check Week 7 outputs:

- `reports/week_07/validation_model_comparison.csv`
- `reports/week_07/selected_model.json`
- `reports/week_07/selected_model_train_only.joblib`
- `reports/week_07/findings.md`
- Week 6 EDA graphs (`reports/week_06/`)
- `data/processed/labeled_breakouts.csv`
- `data/processed/prediction_inputs_2025_26.csv` (if 2025–26 data is present)

If the Random Forest is still underway, **do not invent results** for the slides. Show confirmed Logistic Regression results and list Random Forest as the next step.

### Target project structure

```text
NBA-Breakout-Radar/
├── assignments/
│   ├── week_07.md
│   └── week_08.md
├── data/
│   └── processed/
│       ├── labeled_breakouts.csv
│       ├── prediction_inputs_2025_26.csv
│       └── predictions_2026_27.csv          # Stretch goal
├── src/
│   └── finalize_model.py                     # Stretch goal
├── models/
│   └── final_breakout_model.joblib            # Stretch goal
├── app/
│   └── app.py                                 # Stretch goal
├── reports/
│   ├── week_06/
│   ├── week_07/
│   └── week_08/
│       ├── final_test_metrics.csv             # If tested
│       ├── final_test_predictions.csv         # If tested
│       └── presentation_notes.md
└── slides/
    └── week_08_progress.pdf                  # Export slides to PDF
```

---

## Assignment 1 — Prepare the Week 8 progress slides (REQUIRED)

Your first priority is to organize **actual, verified results** into a short presentation (about **5–7 slides**, unless Eclipse specifies otherwise).

### Suggested slide outline

| Slide | Include | Who should be able to explain it? |
|---|---|---|
| 1. Project overview | Title, revised research question, why breakout prediction matters | Both members |
| 2. Data & breakout definition | Kaggle source, years used, eligibility rules, how next-season labels were created | Both members |
| 3. Exploratory analysis | One or two Week 6 graphs, actual counts, and a cautious finding | Both members |
| 4. Machine learning approach | Historical train/validation/test split, Logistic Regression, Random Forest, baseline | Both members |
| 5. Results so far | Real validation precision/recall/F1/AP comparison chart or table | Both members |
| 6. Limitations | Few breakouts, missing data, only a few season transitions, injuries/opportunity not modeled | Both members |
| 7. Next steps | Final testing, simple Streamlit leaderboard, Week 10 presentation | Both members |

**Important:** The Week 8 presentation is a **progress report**, not a requirement to claim that the app and final model are already finished. Label any incomplete sections as *in progress*.

### Simple presentation notes template

Create `reports/week_08/presentation_notes.md`:

```markdown
# Project D — Week 8 Progress Notes

Research question:

Data source / seasons / eligibility:

Historical eligible observations:
Number of historical breakouts:
Breakout rate:

EDA finding 1 (with chart):
EDA finding 2 (with chart):

Models completed:
Validation precision / recall / F1 / average precision:
Best model so far (and why):
Did it beat the simple baseline?

Main limitation:
Remaining tasks before Week 10:
```

**Syntax tip:** Markdown uses `#` for headings and `-` for bullets. Put your actual values next to each prompt. Do not copy fictional metrics from examples.

### Presentation checklist

- [ ] Research question is specific and consistent with the README.
- [ ] Data source is credited; period and record filters are stated.
- [ ] The group uses **one agreed age cutoff**, not ≤26 in one place and ≤27 in another.
- [ ] At least two real figures/tables from Week 6–7 are included.
- [ ] Validation results are labeled **validation**, not final test results.
- [ ] The group can explain why data leakage would be a problem.
- [ ] Both members practice and can answer questions outside their speaking section.

---

## Assignment 2 — Freeze the choice and run the final held-out test (AFTER model selection)

**Only do this once the Week 7 models and validation comparison are stable.** Do not use final test scores to decide between Logistic Regression and Random Forest. Our held-out **input season ending 2025** (2024–25 season predicting 2025–26 breakouts) is for the final evaluation.

Create `src/finalize_model.py`. This **complete** starter script loads the model chosen in Week 7, evaluates on the untouched test season, then refits an identical model on all historical labeled seasons to predict 2026–27 candidates.

```python
from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score
)

DATA = Path("data/processed")
W7 = Path("reports/week_07")
OUT = Path("reports/week_08")
MODELS = Path("models")
OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

config = json.loads((W7 / "selected_model.json").read_text(encoding="utf-8"))
FEATURES = config["features"]
TARGET = "breakout_next_year"

history = pd.read_csv(DATA / "labeled_breakouts.csv")
for col in FEATURES + ["season", TARGET]:
    history[col] = pd.to_numeric(history[col], errors="coerce")
if history[TARGET].isna().any():
    raise ValueError("Historical labels contain missing values")

# IMPORTANT: Model was selected using ONLY the Week 7 validation season.
# Use this test season ONCE for final evaluation, not model selection.
test = history.loc[history["season"].eq(2025)].copy()
if test.empty:
    raise ValueError("No historical test observations for input season 2025")

tested_model = joblib.load(W7 / "selected_model_train_only.joblib")
y_test = test[TARGET].astype(int)
pred = tested_model.predict(test[FEATURES])
score = tested_model.predict_proba(test[FEATURES])[:, 1]

metrics = {
    "model": config["selected_model"],
    "n_test": len(test),
    "actual_breakouts": int(y_test.sum()),
    "precision": precision_score(y_test, pred, zero_division=0),
    "recall": recall_score(y_test, pred, zero_division=0),
    "f1": f1_score(y_test, pred, zero_division=0),
    "average_precision": (
        average_precision_score(y_test, score)
        if y_test.nunique() == 2 else float("nan")
    )
}
print("Final held-out test metrics:", metrics)
print("Confusion matrix [0, 1]:\n", confusion_matrix(y_test, pred, labels=[0, 1]))
pd.DataFrame([metrics]).to_csv(OUT / "final_test_metrics.csv", index=False)

test_results = test[["player", "season", TARGET]].copy()
test_results["predicted_label"] = pred
test_results["model_score"] = score
test_results.to_csv(OUT / "final_test_predictions.csv", index=False)

# AFTER the held-out evaluation, retrain the same selected model design
# on ALL completed historical labeled seasons for future predictions.
final_model = clone(tested_model)
final_model.fit(history[FEATURES], history[TARGET].astype(int))
joblib.dump(final_model, MODELS / "final_breakout_model.joblib")

candidates_path = DATA / "prediction_inputs_2025_26.csv"
if not candidates_path.exists():
    print("2025-26 candidates not present: skip the leaderboard for now")
else:
    candidates = pd.read_csv(candidates_path)
    required = FEATURES + ["player", "season"]
    missing = sorted(set(required) - set(candidates.columns))
    if missing:
        raise ValueError(f"Missing candidate fields: {missing}")
    for col in FEATURES + ["season"]:
        candidates[col] = pd.to_numeric(candidates[col], errors="coerce")
    candidates = candidates.loc[candidates["season"].eq(2026)].copy()
    if candidates.empty:
        print("No 2025-26 candidates found; check the Kaggle source and filters")
    else:
        candidates["breakout_score"] = final_model.predict_proba(
            candidates[FEATURES]
        )[:, 1]
        leaderboard = candidates.sort_values(
            "breakout_score", ascending=False
        )
        leaderboard.to_csv(DATA / "predictions_2026_27.csv", index=False)
        print(leaderboard[["player", "breakout_score"]].head(10))
```

### Syntax explained

| Code | Meaning |
|---|---|
| `json.loads(...)` | Reads Week 7 metadata about the selected model and feature list. |
| `joblib.load(...)` | Loads the **already selected** model, without retraining it on test data. |
| `.eq(2025)` | Selects the starting season 2024–25 for the final historical test. |
| `.predict()` / `.predict_proba()` | Generates breakout classifications and model scores for unseen observations. |
| `confusion_matrix(...)` | Counts true/false positives and negatives, making error types visible. |
| `clone(tested_model)` | Creates a fresh model with the **same settings**, without copying learned weights. |
| `.fit(history[FEATURES], ...)` | Retrains on all known historical labels **after** the final test evaluation. |
| `joblib.dump(...)` | Saves the finalized predictive model. |
| `.sort_values("breakout_score", ascending=False)` | Ranks 2025–26 players by the model's estimated breakout score. |

**Two important research rules:**

1. The test results are a **single held-out evaluation**. Once seen, do not keep adjusting the model to improve that test score.
2. The leaderboard is **not proof** a player will break out. Models trained with class weighting may give poorly calibrated probabilities. Present the values as **model scores / estimates**, with uncertainty.

If there are very few actual breakouts in the test season, emphasize that the metrics have substantial uncertainty. Never make up results or treat missing next-season outcomes as automatic non-breakouts.

---

## Assignment 3 — Start a simple Streamlit dashboard (OPTIONAL if presentation is ready)

Our original vision included multiple pages and player profiles. With two remaining members, **make it one page** showing the real leaderboard and a brief explanation. This is the Week 8 stretch goal; the more complete version can be Week 9.

Install Streamlit:

```bash
python -m pip install streamlit
```

Create `app/app.py`:

```python
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="NBA Breakout Radar", layout="wide")
st.title("NBA Breakout Radar")
st.write("Which player characteristics predict scoring breakouts?")
st.caption("Scores are model estimates, not guaranteed real-world probabilities.")

path = Path("data/processed/predictions_2026_27.csv")
if not path.exists():
    st.info("Predictions are in progress. Run src/finalize_model.py first.")
    st.stop()

predictions = pd.read_csv(path)
needed = {"player", "breakout_score"}
if not needed.issubset(predictions.columns):
    st.error("Prediction file is missing required columns.")
    st.stop()

leaderboard = predictions.sort_values("breakout_score", ascending=False)
leaderboard = leaderboard[["player", "breakout_score"]].head(20)

st.subheader("2026–27 Breakout Candidate Leaderboard")
st.dataframe(leaderboard, hide_index=True, use_container_width=True)

st.subheader("Top 10 Model Scores")
st.bar_chart(leaderboard.head(10).set_index("player")["breakout_score"])

st.caption("Trained on completed historical NBA seasons; future outcomes are unknown.")
```

Run it **from the repository root**:

```bash
streamlit run app/app.py
```

**Syntax explained**

- `import streamlit as st`: Loads the web app library.
- `st.title(...)` / `st.write(...)`: Adds text to the page.
- `st.info(...)`: Displays a helpful message if predictions are not ready.
- `st.stop()`: Stops the current app run so an absent CSV does not cause a confusing error.
- `st.dataframe(...)`: Shows the leaderboard as an interactive table.
- `st.bar_chart(...)`: Displays the highest-ranked model scores.

**Don't add:** player pages, API refreshes, KNN, K-means, or complex filtering this week. If you haven't finished the model or test evaluation, **show progress slides rather than displaying fake predictions**.

---

## Assignment 4 — Practice and explain your research

**Both members** must be ready to answer:

1. What counts as a breakout, and why did the group choose those thresholds?
2. Why did we match players across consecutive seasons?
3. What were the **features (`X`)** and **target (`y`)**?
4. What did Logistic Regression and Random Forest learn differently?
5. Which model performed better on **validation**, and did either improve over the baseline?
6. What are the weaknesses of these predictions, especially with few breakout examples?
7. What still needs to be built before the Week 10 final presentation?

**Suggested temporary coordination:**

- **Member A:** Lead progress-slide figures/EDA and review the final testing script.
- **Member B:** Lead model summary/final evaluation and review the slide claims.
- **Both:** Rehearse the whole story; swap presentation sections during practice.
- **PM:** Coordinate timing, assemble final slides, verify that every reported number comes from real output, and keep the scope under control.

---

## End-of-Week 8 Checklist

### Required for Eclipse mid-progress presentation

- [ ] Specific research question and final breakout definition presented consistently.
- [ ] Kaggle data source, seasons, and sample sizes included.
- [ ] Two verified EDA visualizations or tables included.
- [ ] Training/validation/test approach explained.
- [ ] Actual Logistic Regression results and Random Forest results **if ready**.
- [ ] Model comparisons correctly labeled as **validation** or **test**.
- [ ] Major limitations and next steps explained honestly.
- [ ] Both members know the full project and have practiced answering questions.
- [ ] Slides exported to `slides/week_08_progress.pdf` (or the format Eclipse requests).

### Stretch goals, after the slides are ready

- [ ] Select a model using Week 7 **validation only**.
- [ ] Run one final held-out test without using it to tune the model.
- [ ] Save `reports/week_08/final_test_metrics.csv` and a predictions audit CSV.
- [ ] Refit selected model on all completed historical labeled rows.
- [ ] Generate `data/processed/predictions_2026_27.csv` using actual model outputs.
- [ ] Start a simple one-page `app/app.py` Streamlit leaderboard.
- [ ] Review both members' code and confirm that no next-season fields are used as prediction inputs.


### Weeks 9–10 preview

- **Week 9 (November 23–29):** Finish any model evaluation and the basic Streamlit site; integrate figures and predictions; rehearse.
- **Week 10 (starting November 30):** Final presentation of the research question, methods, verified findings, limitations, and working demo if ready.
