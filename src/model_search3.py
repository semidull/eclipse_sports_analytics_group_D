"""
Round 3: tackle age-dominance bias directly.
Strategies tried:
  A. Drop age — force model to use actual stats
  B. Add "room to grow" (scoring headroom) + BPM positivity signals
  C. Age-stratified: separate LR per age tier, then merge scores
  D. Focus subset: train only on age <= 23 where breakouts concentrate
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

labels = pd.read_csv(DATA / "labeled_breakouts.csv")
seasons = pd.read_csv(DATA / "player_seasons_2021_2026.csv")

adv_cols = ["player_id", "season", "per", "ws", "bpm", "vorp", "usg_percent",
            "ast_per_game", "trb_per_game", "ft_percent"]
df = labels.merge(seasons[adv_cols], on=["player_id", "season"], how="left")

for col in df.select_dtypes(include="object").columns:
    if col not in ("player", "player_id"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Within-season percentile ranks (removes baseline differences across seasons)
for col in ["pts_per_game", "mp_per_game", "bpm", "per", "usg_percent"]:
    df[f"{col}_rank"] = df.groupby("season")[col].rank(pct=True)

# "Room to grow": players on 5-15 PPG have more upside than 20+ PPG
# Log-transform so it's not linear
df["pts_headroom"] = np.log1p(np.maximum(0, 30 - df["pts_per_game"]))
df["low_scorer"]   = (df["pts_per_game"] < 15).astype(float)  # currently modest scorer
df["bpm_positive"] = (df["bpm"] > 0).astype(float)            # above-replacement player

# Minutes per game bin: getting real run is a prerequisite for breakout
df["real_run"] = (df["mp_per_game"] >= 20).astype(float)

# Age group dummies
df["young"]  = (df["age"] <= 22).astype(float)
df["mid_age"] = ((df["age"] >= 23) & (df["age"] <= 24)).astype(float)

train = df.loc[df["season"].between(2021, 2023)].copy()
val   = df.loc[df["season"].eq(2024)].copy()
y_train = train[TARGET].astype(int)
y_val   = val[TARGET].astype(int)

print(f"Train: {len(train)} rows, {int(y_train.sum())} breakouts")
print(f"Val:   {len(val)} rows, {int(y_val.sum())} breakouts\n")

def make_lr(C=0.1, cw="balanced"):
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight=cw, C=C, random_state=42),
    )

def prec_at_k(y_true, scores, k):
    idx = np.argsort(scores.values)[::-1][:k]
    return float(np.asarray(y_true)[idx].mean())

def evaluate(label, y_true, probs, val_df=None):
    pred = (probs >= 0.5).astype(int)
    row = {
        "name": label,
        "ap": average_precision_score(y_true, probs),
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "p@5":  prec_at_k(pd.Series(y_true.values), pd.Series(probs), 5),
        "p@10": prec_at_k(pd.Series(y_true.values), pd.Series(probs), 10),
        "p@20": prec_at_k(pd.Series(y_true.values), pd.Series(probs), 20),
    }
    return row

rows = []

# ── A: No-age models ──────────────────────────────────────────────────────────
print("=== A: No-age feature sets ===")
no_age_feats = {
    "no_age_base": ["g", "mp_per_game", "pts_per_game", "ts_percent",
                    "per", "bpm", "usg_percent", "vorp"],
    "no_age_headroom": ["g", "mp_per_game", "pts_per_game", "ts_percent",
                        "per", "bpm", "usg_percent", "vorp",
                        "pts_headroom", "bpm_positive", "real_run"],
    "no_age_ranks": ["mp_per_game_rank", "pts_per_game_rank",
                     "bpm_rank", "per_rank", "usg_percent_rank",
                     "ts_percent", "vorp",
                     "pts_headroom", "bpm_positive", "real_run"],
}
for label, feats in no_age_feats.items():
    for C in [0.05, 0.3]:
        m = make_lr(C)
        m.fit(train[feats], y_train)
        probs = m.predict_proba(val[feats])[:, 1]
        r = evaluate(f"{label} C={C}", y_val, probs)
        rows.append(r)
        print(f"  {r['name']:45s}  AP={r['ap']:.4f}  P@5={r['p@5']:.2f}  "
              f"P@10={r['p@10']:.2f}  P@20={r['p@20']:.2f}")

# ── B: Age dummies instead of continuous age ──────────────────────────────────
print("\n=== B: Age dummies instead of continuous age ===")
age_dummy_feats = {
    "age_dummies": ["young", "mid_age", "g", "mp_per_game", "pts_per_game",
                    "ts_percent", "per", "bpm", "usg_percent", "vorp",
                    "pts_headroom", "bpm_positive", "real_run"],
}
for label, feats in age_dummy_feats.items():
    for C in [0.05, 0.1, 0.3]:
        m = make_lr(C)
        m.fit(train[feats], y_train)
        probs = m.predict_proba(val[feats])[:, 1]
        r = evaluate(f"{label} C={C}", y_val, probs)
        rows.append(r)
        print(f"  {r['name']:45s}  AP={r['ap']:.4f}  P@5={r['p@5']:.2f}  "
              f"P@10={r['p@10']:.2f}  P@20={r['p@20']:.2f}")

# ── C: Age-stratified — fit separate model per tier ──────────────────────────
print("\n=== C: Age-stratified model ===")
strat_feats = ["g", "mp_per_game", "pts_per_game", "ts_percent",
               "per", "bpm", "usg_percent", "vorp",
               "pts_headroom", "bpm_positive", "real_run"]

tiers = {
    "young": train["age"] <= 22,
    "mid":   (train["age"] >= 23) & (train["age"] <= 24),
    "older": train["age"] >= 25,
}
val_tiers = {
    "young": val["age"] <= 22,
    "mid":   (val["age"] >= 23) & (val["age"] <= 24),
    "older": val["age"] >= 25,
}

strat_probs = pd.Series(np.nan, index=val.index)
for tier_name, mask in tiers.items():
    tier_tr = train.loc[mask]
    tier_val_mask = val_tiers[tier_name]
    if tier_tr[TARGET].nunique() < 2 or tier_val_mask.sum() == 0:
        print(f"  Tier {tier_name}: skipped (not enough data)")
        continue
    m = make_lr(C=0.1)
    m.fit(tier_tr[strat_feats], tier_tr[TARGET].astype(int))
    tier_probs = m.predict_proba(val.loc[tier_val_mask, strat_feats])[:, 1]
    strat_probs.loc[val.loc[tier_val_mask].index] = tier_probs
    bp_rate = tier_tr[TARGET].mean()
    print(f"  Tier {tier_name}: {mask.sum()} train rows, {int(tier_tr[TARGET].sum())} "
          f"breakouts ({bp_rate:.1%})")

valid_mask = strat_probs.notna()
if valid_mask.any():
    r = evaluate("age_stratified", y_val.loc[valid_mask],
                 strat_probs.loc[valid_mask])
    rows.append(r)
    print(f"  {'age_stratified':45s}  AP={r['ap']:.4f}  P@5={r['p@5']:.2f}  "
          f"P@10={r['p@10']:.2f}  P@20={r['p@20']:.2f}")

# ── D: Train on young players only (age <= 23) where breakouts concentrate ────
print("\n=== D: Young-focused model (train age <= 23, predict all) ===")
young_feats = ["g", "mp_per_game", "pts_per_game", "ts_percent",
               "per", "bpm", "usg_percent", "vorp",
               "pts_headroom", "bpm_positive", "real_run"]
train_young = train.loc[train["age"] <= 23]
print(f"  Young train: {len(train_young)} rows, {int(train_young[TARGET].sum())} breakouts")
if train_young[TARGET].nunique() == 2:
    for C in [0.05, 0.1, 0.3]:
        m = make_lr(C)
        m.fit(train_young[young_feats], train_young[TARGET].astype(int))
        probs = m.predict_proba(val[young_feats])[:, 1]
        r = evaluate(f"young_only C={C}", y_val, probs)
        rows.append(r)
        print(f"  {r['name']:45s}  AP={r['ap']:.4f}  P@5={r['p@5']:.2f}  "
              f"P@10={r['p@10']:.2f}  P@20={r['p@20']:.2f}")

# ── Summary ───────────────────────────────────────────────────────────────────
results = pd.DataFrame(rows).sort_values("ap", ascending=False)
results.to_csv(OUT / "model_search3_results.csv", index=False)

print("\n=== TOP 10 BY VALIDATION AP ===")
print(results.head(10)[["name","ap","p@5","p@10","p@20"]].to_string(index=False))

best_row = results.iloc[0]
print(f"\nBest: {best_row['name']}  AP={best_row['ap']:.4f}  "
      f"P@10={best_row['p@10']:.2f}  P@20={best_row['p@20']:.2f}")

# Show top-20 predictions from best model
best_name = best_row["name"]
all_feats_map = {**no_age_feats, **age_dummy_feats}
# figure out which features the best model used
if "age_stratified" in best_name:
    print("(stratified model — top-20 already reconstructed above)")
else:
    for feat_key, feats in all_feats_map.items():
        if feat_key in best_name:
            best_feats = feats
            break
    else:
        best_feats = young_feats if "young_only" in best_name else strat_feats

    C_val = 0.1
    if "C=" in best_name:
        C_val = float(best_name.split("C=")[1].split()[0])
    if "young_only" in best_name:
        m_best = make_lr(C_val)
        m_best.fit(train_young[best_feats], train_young[TARGET].astype(int))
    else:
        m_best = make_lr(C_val)
        m_best.fit(train[best_feats], y_train)
    probs_best = m_best.predict_proba(val[best_feats])[:, 1]
    top20 = val.assign(score=probs_best).sort_values("score", ascending=False).head(20)
    actual_tp = int(top20[TARGET].sum())
    print(f"\nTop 20 val predictions ({actual_tp}/11 actual breakouts shown):")
    extra = ["bpm"] if "bpm" in val.columns else []
    print(top20[["player", "age", "pts_per_game", "mp_per_game"] + extra +
                [TARGET, "score"]].to_string(index=False))
