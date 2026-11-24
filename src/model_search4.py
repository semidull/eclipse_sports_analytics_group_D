"""
Round 4: target the "underutilized" signal.
Breakout players are bench-role players with lower current PPG/MPG but decent
efficiency — not starters or elite scorers who have no room to grow.

New strategies:
  E. "Underutilized efficiency" features (headroom + ts × headroom interaction)
  F. Filter out already-established scorers (> 18 PPG), then model
  G. Interaction features: ts_percent × pts_headroom, mp_per_game × ts_percent
  H. Best-so-far ensemble (avg top-3 models' scores)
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score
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

# "Underutilized efficiency" features
df["pts_headroom"]   = np.maximum(0, 25 - df["pts_per_game"])
df["mp_headroom"]    = np.maximum(0, 36 - df["mp_per_game"])
# Efficiency × headroom: low volume + good shooting = breakout candidate
df["ts_x_headroom"]  = df["ts_percent"] * df["pts_headroom"]
df["per_x_headroom"] = df["per"] * df["pts_headroom"]
# Bench role: getting < 25 MPG (lots of untapped potential)
df["bench_role"]     = (df["mp_per_game"] < 25).astype(float)
# BPM positive: above replacement even with limited role
df["bpm_positive"]   = (df["bpm"] > 0).astype(float)
# Inverse of current scoring: captures "lower current PPG" preference
df["low_ppg_flag"]   = (df["pts_per_game"] < 15).astype(float)
# PER per minute: efficiency controlling for minutes
df["per_per_mp"]     = df["per"] / df["mp_per_game"]

# Within-season ranks
for col in ["pts_per_game", "mp_per_game", "bpm", "per", "usg_percent", "ts_percent"]:
    df[f"{col}_rank"] = df.groupby("season")[col].rank(pct=True)

# Year-over-year PPG change (trend)
prev = df[["player_id", "season", "pts_per_game"]].copy()
prev["season"] += 1
prev = prev.rename(columns={"pts_per_game": "prev_pts"})
df = df.merge(prev, on=["player_id", "season"], how="left")
df["pts_yoy"] = df["pts_per_game"] - df["prev_pts"]

train = df.loc[df["season"].between(2021, 2023)].copy()
val   = df.loc[df["season"].eq(2024)].copy()
y_train = train[TARGET].astype(int)
y_val   = val[TARGET].astype(int)

print(f"Train: {len(train)} rows, {int(y_train.sum())} breakouts "
      f"(age range {train.age.min():.0f}–{train.age.max():.0f})")
print(f"Val:   {len(val)} rows, {int(y_val.sum())} breakouts\n")

def make_lr(C=0.1, cw="balanced"):
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight=cw, C=C, random_state=42),
    )

def prec_at_k(y_true, scores, k):
    idx = np.argsort(np.asarray(scores))[::-1][:k]
    return float(np.asarray(y_true)[idx].mean())

def evaluate(label, y_true, probs):
    pred = (probs >= 0.5).astype(int)
    yt = np.asarray(y_true)
    pr = np.asarray(probs)
    return {
        "name": label,
        "ap": average_precision_score(yt, pr),
        "f1": f1_score(yt, pred, zero_division=0),
        "precision": precision_score(yt, pred, zero_division=0),
        "recall": recall_score(yt, pred, zero_division=0),
        "p@5":  prec_at_k(yt, pr, 5),
        "p@10": prec_at_k(yt, pr, 10),
        "p@20": prec_at_k(yt, pr, 20),
    }

rows = []

# ── E: "Underutilized efficiency" feature sets ────────────────────────────────
print("=== E: Underutilized-efficiency feature sets ===")
feat_e1 = ["age", "g", "mp_per_game", "pts_per_game", "ts_percent",
           "per", "bpm", "usg_percent", "vorp",
           "pts_headroom", "ts_x_headroom", "bench_role", "bpm_positive"]

feat_e2 = ["age", "g", "pts_per_game", "ts_percent",
           "per", "bpm", "usg_percent", "vorp",
           "pts_headroom", "ts_x_headroom", "per_x_headroom",
           "bench_role", "bpm_positive", "low_ppg_flag"]

feat_e3 = ["age", "g", "mp_per_game", "pts_per_game", "ts_percent",
           "per", "bpm", "usg_percent", "vorp",
           "pts_headroom", "ts_x_headroom", "per_x_headroom",
           "bench_role", "bpm_positive", "per_per_mp"]

for feat_name, feats in [("e1_headroom", feat_e1),
                          ("e2_headroom+per", feat_e2),
                          ("e3_per_per_mp", feat_e3)]:
    for C in [0.05, 0.1, 0.3]:
        m = make_lr(C)
        m.fit(train[feats], y_train)
        probs = m.predict_proba(val[feats])[:, 1]
        r = evaluate(f"{feat_name} C={C}", y_val, probs)
        rows.append((feats, r))
        print(f"  {r['name']:40s}  AP={r['ap']:.4f}  P@5={r['p@5']:.2f}  "
              f"P@10={r['p@10']:.2f}  P@20={r['p@20']:.2f}")

# ── F: Filter out established scorers before modeling ────────────────────────
print("\n=== F: Pre-filter established scorers (drop pts_per_game > 18) ===")
train_f = train.loc[train["pts_per_game"] <= 18]
# Still eval on all val players (fair comparison)
print(f"  Filtered train: {len(train_f)} rows, {int(train_f[TARGET].sum())} breakouts")
feat_f = ["age", "g", "mp_per_game", "pts_per_game", "ts_percent",
          "per", "bpm", "usg_percent", "vorp",
          "pts_headroom", "ts_x_headroom", "bench_role"]

if train_f[TARGET].nunique() == 2:
    for C in [0.05, 0.1, 0.3]:
        m = make_lr(C)
        m.fit(train_f[feat_f], train_f[TARGET].astype(int))
        probs = m.predict_proba(val[feat_f])[:, 1]
        r = evaluate(f"filtered_scorers C={C}", y_val, probs)
        rows.append((feat_f, r))
        print(f"  {r['name']:40s}  AP={r['ap']:.4f}  P@5={r['p@5']:.2f}  "
              f"P@10={r['p@10']:.2f}  P@20={r['p@20']:.2f}")

# ── G: GBM with the best headroom features ───────────────────────────────────
print("\n=== G: GBM with headroom features ===")
feat_g = feat_e1
sw = np.where(y_train == 1,
              len(y_train) / (2 * y_train.sum()),
              len(y_train) / (2 * (len(y_train) - y_train.sum())))
gbm = make_pipeline(
    SimpleImputer(strategy="median"),
    GradientBoostingClassifier(
        n_estimators=300, max_depth=2, learning_rate=0.03,
        subsample=0.6, min_samples_leaf=5, random_state=42,
    ),
)
gbm.fit(train[feat_g], y_train,
        gradientboostingclassifier__sample_weight=sw)
probs_gbm = gbm.predict_proba(val[feat_g])[:, 1]
r_gbm = evaluate("GBM headroom", y_val, probs_gbm)
rows.append((feat_g, r_gbm))
print(f"  {r_gbm['name']:40s}  AP={r_gbm['ap']:.4f}  P@5={r_gbm['p@5']:.2f}  "
      f"P@10={r_gbm['p@10']:.2f}  P@20={r_gbm['p@20']:.2f}")

# ── H: Ensemble of top-3 models (from all rounds) ────────────────────────────
print("\n=== H: Ensemble of best 3 models ===")
# Best so far: LR C=0.1 adv_base, LR C=0.01 adv_base, best headroom model
feat_adv = ["age", "g", "mp_per_game", "pts_per_game", "ts_percent",
            "per", "bpm", "usg_percent", "vorp"]

m1 = make_lr(C=0.1)
m1.fit(train[feat_adv], y_train)
p1 = m1.predict_proba(val[feat_adv])[:, 1]

m2 = make_lr(C=0.01)
m2.fit(train[feat_adv], y_train)
p2 = m2.predict_proba(val[feat_adv])[:, 1]

m3 = make_lr(C=0.1)
m3.fit(train[feat_e1], y_train)
p3 = m3.predict_proba(val[feat_e1])[:, 1]

ensemble_probs = (p1 + p2 + p3) / 3
r_ens = evaluate("ensemble_top3", y_val, ensemble_probs)
rows.append((feat_adv, r_ens))
print(f"  {r_ens['name']:40s}  AP={r_ens['ap']:.4f}  P@5={r_ens['p@5']:.2f}  "
      f"P@10={r_ens['p@10']:.2f}  P@20={r_ens['p@20']:.2f}")

# ── Summary ───────────────────────────────────────────────────────────────────
all_results = pd.DataFrame([r for _, r in rows]).sort_values("ap", ascending=False)
all_results.to_csv(OUT / "model_search4_results.csv", index=False)

print("\n=== TOP 10 BY AP ===")
print(all_results.head(10)[["name","ap","p@5","p@10","p@20"]].to_string(index=False))

best_row = all_results.iloc[0]
best_feats, _ = rows[all_results.index[0]]

print(f"\n=== BEST MODEL THIS ROUND: {best_row['name']} ===")
print(f"AP={best_row['ap']:.4f}  P@5={best_row['p@5']:.2f}  "
      f"P@10={best_row['p@10']:.2f}  P@20={best_row['p@20']:.2f}")
