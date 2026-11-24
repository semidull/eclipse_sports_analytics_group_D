"""
Round 5: temporal cross-validation + final model decision.
Uses expanding-window CV (train 2021 → val 2022, train 2021-22 → val 2023,
train 2021-23 → val 2024) to get a stable AP estimate across all seasons.
Picks the best feature set and C, then saves the final model.
"""
from pathlib import Path
import json
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data/processed")
OUT = Path("reports/model_search")
MODELS = Path("models")
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "breakout_next_year"

labels = pd.read_csv(DATA / "labeled_breakouts.csv")
seasons = pd.read_csv(DATA / "player_seasons_2021_2026.csv")
adv_cols = ["player_id", "season", "per", "ws", "bpm", "vorp", "usg_percent",
            "ft_percent", "fg_percent", "ast_per_game"]
df = labels.merge(seasons[adv_cols], on=["player_id", "season"], how="left")

for col in df.select_dtypes(include="object").columns:
    if col not in ("player", "player_id"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Engineered features
df["pts_headroom"] = np.maximum(0, 25 - df["pts_per_game"])
df["ts_x_headroom"] = df["ts_percent"] * df["pts_headroom"]
df["per_x_headroom"] = df["per"] * df["pts_headroom"]

FEAT_SETS = {
    "baseline_w6":  ["age", "g", "mp_per_game", "pts_per_game", "ts_percent"],
    "plus_advanced": ["age", "g", "mp_per_game", "pts_per_game", "ts_percent",
                      "per", "bpm", "usg_percent", "vorp"],
    "plus_headroom": ["age", "g", "mp_per_game", "pts_per_game", "ts_percent",
                      "per", "bpm", "usg_percent", "vorp",
                      "pts_headroom", "ts_x_headroom"],
    "plus_ws_ft":    ["age", "g", "mp_per_game", "pts_per_game", "ts_percent",
                      "per", "bpm", "usg_percent", "vorp", "ws", "ft_percent"],
}

# ── Expanding-window temporal CV folds ───────────────────────────────────────
# Fold 1: train on 2021 only, val 2022    (small train, noisiest)
# Fold 2: train on 2021-2022, val 2023
# Fold 3: train on 2021-2023, val 2024   (our normal split)
cv_folds = [
    (list(range(2021, 2022)), 2022),
    (list(range(2021, 2023)), 2023),
    (list(range(2021, 2024)), 2024),
]

print(f"{'Feature set':20s} {'C':6s}  ", end="")
for _, vs in cv_folds:
    print(f" fold_val{vs}", end="")
print("  mean_AP")

results = []
for feat_name, features in FEAT_SETS.items():
    for C in [0.01, 0.05, 0.1, 0.3, 1.0]:
        fold_aps = []
        for train_seasons, val_season in cv_folds:
            tr = df.loc[df["season"].isin(train_seasons)]
            va = df.loc[df["season"].eq(val_season)]
            if tr[TARGET].nunique() < 2 or va[TARGET].nunique() < 2:
                fold_aps.append(float("nan"))
                continue
            m = make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(),
                LogisticRegression(max_iter=2000, class_weight="balanced",
                                   C=C, random_state=42),
            )
            m.fit(tr[features], tr[TARGET].astype(int))
            probs = m.predict_proba(va[features])[:, 1]
            fold_aps.append(average_precision_score(va[TARGET].astype(int), probs))

        mean_ap = float(np.nanmean(fold_aps))
        label = f"{feat_name} C={C}"
        print(f"{feat_name:20s} {C:<6}  "
              + "  ".join(f"{ap:9.4f}" for ap in fold_aps)
              + f"  {mean_ap:.4f}")
        results.append({"name": label, "mean_ap": mean_ap,
                        **{f"ap_fold{vs}": ap
                           for ap, (_, vs) in zip(fold_aps, cv_folds)}})

results_df = pd.DataFrame(results).sort_values("mean_ap", ascending=False)
results_df.to_csv(OUT / "temporal_cv_results.csv", index=False)

print("\n=== TOP 10 BY MEAN CV AP ===")
print(results_df.head(10).to_string(index=False))

best = results_df.iloc[0]
print(f"\nBest by temporal CV: {best['name']}  mean_AP={best['mean_ap']:.4f}")

# ── Save final best model ─────────────────────────────────────────────────────
best_name = best["name"]
parts = best_name.rsplit(" C=", 1)
feat_key = parts[0].strip()
best_C = float(parts[1])
best_features = FEAT_SETS[feat_key]

# Train on all labeled seasons (2021-2024, excluding the 2025 test held-out set)
train_all = df.loc[df["season"].between(2021, 2024)]
final_model = make_pipeline(
    SimpleImputer(strategy="median"), StandardScaler(),
    LogisticRegression(max_iter=2000, class_weight="balanced",
                       C=best_C, random_state=42),
)
final_model.fit(train_all[best_features], train_all[TARGET].astype(int))
joblib.dump(final_model, MODELS / "final_best_model.joblib")

# Also save a train-only version (2021-2023) for fair test evaluation
train_only = df.loc[df["season"].between(2021, 2023)]
train_only_model = make_pipeline(
    SimpleImputer(strategy="median"), StandardScaler(),
    LogisticRegression(max_iter=2000, class_weight="balanced",
                       C=best_C, random_state=42),
)
train_only_model.fit(train_only[best_features], train_only[TARGET].astype(int))
joblib.dump(train_only_model, MODELS / "final_best_model_trainonly.joblib")

config = {
    "model": "LogisticRegression",
    "C": best_C,
    "class_weight": "balanced",
    "features": best_features,
    "feature_set_name": feat_key,
    "selection_method": "temporal_expanding_cv",
    "cv_mean_ap": round(float(best["mean_ap"]), 6),
    "ap_fold_2022": round(float(best["ap_fold2022"]), 6),
    "ap_fold_2023": round(float(best["ap_fold2023"]), 6),
    "ap_fold_2024": round(float(best["ap_fold2024"]), 6),
    "final_model_trained_on_seasons": list(range(2021, 2025)),
    "test_season_untouched": 2025,
}
(OUT / "final_model_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

print("\n=== FINAL MODEL CONFIG ===")
print(json.dumps(config, indent=2))

# ── Show top 20 val predictions ───────────────────────────────────────────────
val = df.loc[df["season"].eq(2024)].copy()
val_probs = train_only_model.predict_proba(val[best_features])[:, 1]
top20 = val.assign(score=val_probs).sort_values("score", ascending=False).head(20)
n_tp = int(top20[TARGET].sum())
print(f"\nTop 20 val-2024 predictions ({n_tp}/11 actual breakouts):")
print(top20[["player", "age", "pts_per_game", "mp_per_game", "bpm", TARGET, "score"]]
      .to_string(index=False))
