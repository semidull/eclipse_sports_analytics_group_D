"""
Round 2 model search: improve scouting precision.
Key goal: maximize precision@K (how many of the top-K ranked players actually broke out).
Still using validation season 2024 only. Test season 2025 stays untouched.
"""
from pathlib import Path
import json
import warnings
warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data/processed")
OUT = Path("reports/model_search")
MODELS = Path("models")
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "breakout_next_year"

# ── Load and enrich ───────────────────────────────────────────────────────────
labels = pd.read_csv(DATA / "labeled_breakouts.csv")
seasons = pd.read_csv(DATA / "player_seasons_2021_2026.csv")

adv_cols = ["player_id", "season", "per", "ws", "bpm", "vorp", "usg_percent",
            "ast_per_game", "trb_per_game", "ft_percent", "x3p_percent",
            "fg_percent", "fga_per_game", "orb_per_game"]
df = labels.merge(seasons[adv_cols], on=["player_id", "season"], how="left")

for col in df.select_dtypes(include="object").columns:
    if col not in ("player", "player_id"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

# ── Engineered features ───────────────────────────────────────────────────────
df["pts_per_36"] = df["pts_per_game"] / df["mp_per_game"] * 36
df["age_sq"] = df["age"] ** 2

# Within-season percentile rank of pts_per_game (removes age-level confound)
df["pts_rank"] = df.groupby("season")["pts_per_game"].rank(pct=True)
df["mp_rank"]  = df.groupby("season")["mp_per_game"].rank(pct=True)
df["bpm_rank"] = df.groupby("season")["bpm"].rank(pct=True)
df["per_rank"] = df.groupby("season")["per"].rank(pct=True)

# Year-over-year change in pts_per_game (trend signal)
prev = df[["player_id", "season", "pts_per_game", "mp_per_game", "bpm"]].copy()
prev["season"] += 1
prev = prev.rename(columns={"pts_per_game": "prev_pts", "mp_per_game": "prev_mp",
                             "bpm": "prev_bpm"})
df = df.merge(prev, on=["player_id", "season"], how="left")
df["pts_yoy"]  = df["pts_per_game"] - df["prev_pts"]   # improvement this season
df["mp_yoy"]   = df["mp_per_game"]  - df["prev_mp"]
df["bpm_yoy"]  = df["bpm"] - df["prev_bpm"]

FEAT_BASE = ["age", "g", "mp_per_game", "pts_per_game", "ts_percent",
             "per", "bpm", "usg_percent", "vorp"]

FEAT_RANK = FEAT_BASE + ["pts_rank", "mp_rank", "bpm_rank", "per_rank"]

FEAT_TREND = FEAT_BASE + ["pts_yoy", "mp_yoy", "bpm_yoy"]

FEAT_FULL = FEAT_BASE + ["pts_rank", "mp_rank", "bpm_rank", "per_rank",
                          "pts_per_36", "age_sq",
                          "pts_yoy", "mp_yoy", "bpm_yoy"]

FEAT_SETS = {
    "adv_base": FEAT_BASE,
    "adv_rank": FEAT_RANK,
    "adv_trend": FEAT_TREND,
    "adv_full": FEAT_FULL,
}

# ── Splits ────────────────────────────────────────────────────────────────────
train = df.loc[df["season"].between(2021, 2023)].copy()
val   = df.loc[df["season"].eq(2024)].copy()
y_train = train[TARGET].astype(int)
y_val   = val[TARGET].astype(int)

print(f"Train: {len(train)} rows, {int(y_train.sum())} breakouts")
print(f"Val:   {len(val)} rows, {int(y_val.sum())} breakouts")
print(f"YoY trend rows with data: train={int((~train['pts_yoy'].isna()).sum())}, "
      f"val={int((~val['pts_yoy'].isna()).sum())}\n")

def prec_at_k(y_true, scores, k):
    idx = np.argsort(scores)[::-1][:k]
    return float(y_true.iloc[idx].mean())

def evaluate(label, y_true, probs):
    pred = (probs >= 0.5).astype(int)
    return {
        "name": label,
        "ap": average_precision_score(y_true, probs),
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "p@5":  prec_at_k(y_true, probs, 5),
        "p@10": prec_at_k(y_true, probs, 10),
        "p@20": prec_at_k(y_true, probs, 20),
    }

# ── LR regularization sweep (C) on best feature set so far ───────────────────
print("=== LR regularization sweep (adv_base) ===")
lr_rows = []
for C in [0.01, 0.05, 0.1, 0.3, 1.0, 3.0]:
    m = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced",
                           C=C, random_state=42),
    )
    m.fit(train[FEAT_BASE], y_train)
    probs = pd.Series(m.predict_proba(val[FEAT_BASE])[:, 1], index=val.index)
    r = evaluate(f"LR C={C}", y_val, probs)
    lr_rows.append(r)
    print(f"  C={C:<5}  AP={r['ap']:.4f}  P@5={r['p@5']:.2f}  "
          f"P@10={r['p@10']:.2f}  P@20={r['p@20']:.2f}")

# ── Feature sets × best algorithms ───────────────────────────────────────────
print("\n=== Feature set comparison ===")
all_rows = []
for feat_name, features in FEAT_SETS.items():
    for C in [0.05, 0.3]:
        label = f"LR C={C} | {feat_name}"
        m = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced",
                               C=C, random_state=42),
        )
        m.fit(train[features], y_train)
        probs = pd.Series(m.predict_proba(val[features])[:, 1], index=val.index)
        r = evaluate(label, y_val, probs)
        all_rows.append(r)
        print(f"  {label:40s}  AP={r['ap']:.4f}  P@10={r['p@10']:.2f}  P@20={r['p@20']:.2f}")

    # GBM with feature set
    label = f"GBM | {feat_name}"
    m = make_pipeline(
        SimpleImputer(strategy="median"),
        GradientBoostingClassifier(
            n_estimators=300, max_depth=2, learning_rate=0.03,
            subsample=0.6, min_samples_leaf=8,
            random_state=42,
        ),
    )
    sample_weight = np.where(y_train == 1, len(y_train) / (2 * y_train.sum()),
                             len(y_train) / (2 * (len(y_train) - y_train.sum())))
    m.fit(train[features], y_train, gradientboostingclassifier__sample_weight=sample_weight)
    probs = pd.Series(m.predict_proba(val[features])[:, 1], index=val.index)
    r = evaluate(label, y_val, probs)
    all_rows.append(r)
    print(f"  {label:40s}  AP={r['ap']:.4f}  P@10={r['p@10']:.2f}  P@20={r['p@20']:.2f}")

results = pd.DataFrame(lr_rows + all_rows).sort_values("ap", ascending=False)
results.to_csv(OUT / "model_search2_results.csv", index=False)

print("\n=== TOP 10 BY VALIDATION AP ===")
print(results.head(10)[["name","ap","p@5","p@10","p@20","recall"]].to_string(index=False))

# ── Save best model ───────────────────────────────────────────────────────────
best_row = results.iloc[0]
best_name = best_row["name"]
print(f"\nBest: {best_name}  AP={best_row['ap']:.4f}  P@10={best_row['p@10']:.2f}")

# Parse name to reconstruct model
# Formats: "LR C=X", "LR C=X | feat_name", "GBM | feat_name"
if " | " in best_name:
    model_part, feat_key = best_name.split(" | ", 1)
else:
    model_part, feat_key = best_name, "adv_base"

best_features = FEAT_SETS[feat_key]

if model_part.startswith("LR"):
    best_C = float(model_part.replace("LR C=", ""))
    best_model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced",
                           C=best_C, random_state=42),
    )
elif model_part.startswith("GBM"):
    best_model = make_pipeline(
        SimpleImputer(strategy="median"),
        GradientBoostingClassifier(
            n_estimators=300, max_depth=2, learning_rate=0.03,
            subsample=0.6, min_samples_leaf=8, random_state=42,
        ),
    )

best_model.fit(train[best_features], y_train)
joblib.dump(best_model, MODELS / "best_search_model2.joblib")

(OUT / "best_model2_config.json").write_text(json.dumps({
    "model_description": best_name,
    "features": best_features,
    "validation_ap": round(float(best_row["ap"]), 6),
    "validation_p_at_10": round(float(best_row["p@10"]), 4),
    "validation_p_at_20": round(float(best_row["p@20"]), 4),
    "training_seasons": [2021, 2022, 2023],
    "validation_season": 2024,
    "test_season_untouched": 2025,
}, indent=2), encoding="utf-8")

# Show top predictions on val for best model
best_model_fitted = best_model
probs_best = best_model_fitted.predict_proba(val[best_features])[:, 1]
top20 = val.assign(score=probs_best).sort_values("score", ascending=False).head(20)
print(f"\nTop 20 val predictions ({int(top20[TARGET].sum())} actual breakouts):")
print(top20[["player", "age", "pts_per_game", "bpm", TARGET, "score"]]
      .to_string(index=False))
