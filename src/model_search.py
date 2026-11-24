"""
Iterative model search for NBA breakout prediction.
Compares feature sets and algorithms on the validation season (2024 input).
Test season (2025) is NOT touched here.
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
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data/processed")
W7 = Path("reports/week_07")
OUT = Path("reports/model_search")
MODELS = Path("models")
OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

TARGET = "breakout_next_year"

# ── Load labeled data and merge in advanced stats ─────────────────────────────
labels = pd.read_csv(DATA / "labeled_breakouts.csv")
seasons = pd.read_csv(DATA / "player_seasons_2021_2026.csv")

adv_cols = ["player_id", "season", "per", "ws", "bpm", "vorp", "usg_percent",
            "ast_per_game", "trb_per_game", "ft_percent", "x3p_percent",
            "fg_percent", "fga_per_game", "orb_per_game", "stl_per_game"]
df = labels.merge(seasons[adv_cols], on=["player_id", "season"], how="left")

for col in df.select_dtypes(include="object").columns:
    if col not in ("player", "player_id"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

# ── Engineered features ───────────────────────────────────────────────────────
# Points per 36 minutes (volume efficiency, comparable across roles)
df["pts_per_36"] = df["pts_per_game"] / df["mp_per_game"] * 36

# Age squared captures nonlinear age-breakout curve
df["age_sq"] = df["age"] ** 2

# Age × scoring interaction: young + high scorer
df["age_x_pts"] = df["age"] * df["pts_per_game"]

# Scoring as share of team usage
df["pts_per_usg"] = df["pts_per_game"] / df["usg_percent"].replace(0, np.nan)

# ── Feature sets to test ──────────────────────────────────────────────────────
FEAT_SETS = {
    "baseline_w6": ["age", "g", "mp_per_game", "pts_per_game", "ts_percent"],

    "plus_advanced": [
        "age", "g", "mp_per_game", "pts_per_game", "ts_percent",
        "per", "bpm", "usg_percent", "vorp",
    ],

    "engineered": [
        "age", "age_sq", "g", "mp_per_game", "pts_per_game", "ts_percent",
        "pts_per_36", "age_x_pts",
        "per", "bpm", "usg_percent", "vorp",
    ],

    "kitchen_sink": [
        "age", "age_sq", "g", "mp_per_game", "pts_per_game", "ts_percent",
        "pts_per_36", "age_x_pts", "pts_per_usg",
        "per", "bpm", "usg_percent", "vorp", "ws",
        "ast_per_game", "trb_per_game", "ft_percent", "fga_per_game",
        "stl_per_game",
    ],
}

# ── Splits (same as all previous weeks) ──────────────────────────────────────
train = df.loc[df["season"].between(2021, 2023)].copy()
val   = df.loc[df["season"].eq(2024)].copy()

y_train = train[TARGET].astype(int)
y_val   = val[TARGET].astype(int)

print(f"Train: {len(train)} rows, {int(y_train.sum())} breakouts")
print(f"Val:   {len(val)} rows, {int(y_val.sum())} breakouts\n")

# ── Model factories ───────────────────────────────────────────────────────────
def lr(cw="balanced"):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight=cw, C=0.1, random_state=42),
    )

def rf():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5,
            class_weight="balanced_subsample", random_state=42, n_jobs=-1,
        ),
    )

def gbm():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.8, min_samples_leaf=5, random_state=42,
        ),
    )

def lr_calibrated(cw="balanced"):
    base = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight=cw, C=0.1, random_state=42),
    )
    return CalibratedClassifierCV(base, method="isotonic", cv=3)

MODEL_FACTORIES = {
    "LR": lr,
    "RF": rf,
    "GBM": gbm,
}

# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate(name, y_true, probs):
    threshold = 0.5
    pred = (probs >= threshold).astype(int)
    return {
        "name": name,
        "ap": average_precision_score(y_true, probs),
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "top10_tp": int(y_true.iloc[probs.argsort()[::-1][:10]].sum()),
    }

rows = []
for feat_name, features in FEAT_SETS.items():
    for model_name, factory in MODEL_FACTORIES.items():
        X_tr = train[features]
        X_va = val[features]
        m = factory()
        m.fit(X_tr, y_train)
        probs = pd.Series(m.predict_proba(X_va)[:, 1], index=val.index)
        label = f"{model_name} | {feat_name}"
        row = evaluate(label, y_val, probs)
        rows.append(row)
        print(f"{label:50s}  AP={row['ap']:.4f}  F1={row['f1']:.3f}  "
              f"Recall={row['recall']:.3f}  Top10 TP={row['top10_tp']}")

results = pd.DataFrame(rows).sort_values("ap", ascending=False)
results.to_csv(OUT / "model_search_results.csv", index=False)
print("\n=== TOP 5 BY VALIDATION AP ===")
print(results.head(5).to_string(index=False))

# ── Chart ─────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 6))
colors = {"LR": "#4C72B0", "RF": "#DD8452", "GBM": "#55A868"}
for _, r in results.iterrows():
    model_key = r["name"].split(" | ")[0]
    ax.barh(r["name"], r["ap"], color=colors.get(model_key, "gray"))
ax.axvline(0.042, color="black", linestyle="--", linewidth=1, label="Baseline AP=0.042")
ax.set_xlabel("Validation average precision")
ax.set_title("Model search — validation season 2024")
ax.legend()
plt.tight_layout()
plt.savefig(OUT / "model_search_comparison.png", dpi=160)
plt.close()

# ── Save best model ───────────────────────────────────────────────────────────
best_row = results.iloc[0]
best_name = best_row["name"]
model_key, feat_key = best_name.split(" | ")
best_features = FEAT_SETS[feat_key]

print(f"\nBest: {best_name}  (AP={best_row['ap']:.4f})")

best_model = MODEL_FACTORIES[model_key]()
best_model.fit(train[best_features], y_train)
joblib.dump(best_model, MODELS / "best_search_model.joblib")

(OUT / "best_model_config.json").write_text(json.dumps({
    "model": model_key,
    "feature_set": feat_key,
    "features": best_features,
    "validation_ap": round(float(best_row["ap"]), 6),
    "training_seasons": [2021, 2022, 2023],
    "validation_season": 2024,
    "test_season_untouched": 2025,
}, indent=2), encoding="utf-8")

print("Saved best model to models/best_search_model.joblib")
print("Config saved to reports/model_search/best_model_config.json")
