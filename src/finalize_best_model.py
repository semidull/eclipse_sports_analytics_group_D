"""
Finalize the best model found in model search (plus_ws_ft LR C=0.1).
Runs the final held-out test, refits on all historical data, generates leaderboard.
"""
from pathlib import Path
import json

import joblib
import pandas as pd
import numpy as np
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data/processed")
OUT = Path("reports/week_08")
MODELS = Path("models")
OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "age", "g", "mp_per_game", "pts_per_game", "ts_percent",
    "per", "bpm", "usg_percent", "vorp", "ws", "ft_percent"
]
TARGET = "breakout_next_year"

# ── Load and merge ─────────────────────────────────────────────────────────────
labels = pd.read_csv(DATA / "labeled_breakouts.csv")
seasons = pd.read_csv(DATA / "player_seasons_2021_2026.csv")
adv_cols = ["player_id", "season", "per", "ws", "bpm", "vorp", "usg_percent", "ft_percent"]
df = labels.merge(seasons[adv_cols], on=["player_id", "season"], how="left")
for col in FEATURES + ["season", TARGET]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# ── Build train-only model (2021-2023) for fair test evaluation ───────────────
train = df.loc[df["season"].between(2021, 2023)].copy()
test  = df.loc[df["season"].eq(2025)].copy()

best_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=2000, class_weight="balanced", C=0.1, random_state=42),
)
best_model.fit(train[FEATURES], train[TARGET].astype(int))

y_test = test[TARGET].astype(int)
pred   = best_model.predict(test[FEATURES])
score  = best_model.predict_proba(test[FEATURES])[:, 1]

metrics = {
    "model": "LR plus_ws_ft C=0.1",
    "selection_method": "temporal_cv_mean_ap",
    "cv_mean_ap": 0.1443,
    "n_test": len(test),
    "actual_breakouts": int(y_test.sum()),
    "precision": round(precision_score(y_test, pred, zero_division=0), 4),
    "recall": round(recall_score(y_test, pred, zero_division=0), 4),
    "f1": round(f1_score(y_test, pred, zero_division=0), 4),
    "average_precision": round(
        average_precision_score(y_test, score)
        if y_test.nunique() == 2 else float("nan"), 4
    ),
}
print("Final held-out test metrics:")
for k, v in metrics.items():
    print(f"  {k}: {v}")
print("Confusion matrix [0, 1]:\n", confusion_matrix(y_test, pred, labels=[0, 1]))

pd.DataFrame([metrics]).to_csv(OUT / "final_test_metrics.csv", index=False)

test_results = test[["player", "season", TARGET]].copy()
test_results["predicted_label"] = pred
test_results["model_score"] = score
test_results.to_csv(OUT / "final_test_predictions.csv", index=False)

# ── Refit on ALL historical data for future predictions ───────────────────────
history = df.loc[df["season"].between(2021, 2025)].copy()
final_model = clone(best_model)
final_model.fit(history[FEATURES], history[TARGET].astype(int))
joblib.dump(final_model, MODELS / "final_breakout_model.joblib")

# ── Generate 2026-27 leaderboard ──────────────────────────────────────────────
candidates_path = DATA / "prediction_inputs_2025_26.csv"
if not candidates_path.exists():
    print("No candidates file found.")
else:
    cands = pd.read_csv(candidates_path)
    seasons_cands = seasons[["player_id", "season"] + [c for c in adv_cols if c not in ["player_id","season"]]]
    cands_merged = cands.merge(seasons_cands, on=["player_id", "season"], how="left")
    for col in FEATURES + ["season"]:
        cands_merged[col] = pd.to_numeric(cands_merged[col], errors="coerce")
    cands_2026 = cands_merged.loc[cands_merged["season"].eq(2026)].copy()
    if cands_2026.empty:
        print("No 2026 candidates found.")
    else:
        cands_2026["breakout_score"] = final_model.predict_proba(cands_2026[FEATURES])[:, 1]
        leaderboard = cands_2026.sort_values("breakout_score", ascending=False)
        leaderboard.to_csv(DATA / "predictions_2026_27.csv", index=False)
        print(f"\n2026-27 Breakout Leaderboard (top 20):")
        print(leaderboard[["player", "age", "pts_per_game", "mp_per_game", "bpm",
                            "breakout_score"]].head(20).to_string(index=False))

# ── Save metadata ─────────────────────────────────────────────────────────────
(OUT / "final_model_summary.json").write_text(json.dumps({
    "model": "LogisticRegression",
    "C": 0.1,
    "class_weight": "balanced",
    "features": FEATURES,
    "selection_method": "temporal_expanding_cv (folds: val 2022, 2023, 2024)",
    "cv_mean_ap": 0.1443,
    "ap_per_fold": {"2022": 0.1810, "2023": 0.1390, "2024": 0.1128},
    "final_test_metrics": metrics,
    "final_model_trained_on_seasons": list(range(2021, 2026)),
}, indent=2), encoding="utf-8")
print("\nAll outputs saved to reports/week_08/ and models/")
