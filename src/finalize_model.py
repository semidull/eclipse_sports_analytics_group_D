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
