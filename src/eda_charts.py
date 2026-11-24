"""
Additional EDA charts for the presentation.
Outputs to reports/week_06/.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA = Path("data/processed")
OUT = Path("reports/week_06")
OUT.mkdir(parents=True, exist_ok=True)

labels = pd.read_csv(DATA / "labeled_breakouts.csv")
seasons = pd.read_csv(DATA / "player_seasons_2021_2026.csv")
adv_cols = ["player_id", "season", "bpm", "usg_percent"]
df = labels.merge(seasons[adv_cols], on=["player_id", "season"], how="left")
for col in ["age","g","mp_per_game","pts_per_game","ts_percent","bpm","usg_percent","breakout_next_year","season"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Use all labeled seasons for EDA (richer sample)
eda = df.dropna(subset=["breakout_next_year"]).copy()
print(f"EDA rows: {len(eda)}, breakouts: {int(eda.breakout_next_year.sum())}")

# ── 1. Feature correlation heatmap ───────────────────────────────────────────
feat_cols = ["age","g","mp_per_game","pts_per_game","ts_percent","usg_percent","bpm","breakout_next_year"]
corr = eda[feat_cols].corr()

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", center=0,
            cmap="RdBu_r", vmin=-1, vmax=1,
            linewidths=0.5, ax=ax)
ax.set_title("Feature correlation matrix", fontsize=13)
plt.tight_layout()
plt.savefig(OUT / "feature_correlation_matrix.png", dpi=160)
plt.close()
print("Saved feature_correlation_matrix.png")

# ── 2. TS% distribution: breakout vs non-breakout ────────────────────────────
bp  = eda.loc[eda.breakout_next_year == 1, "ts_percent"].dropna()
nbp = eda.loc[eda.breakout_next_year == 0, "ts_percent"].dropna()

fig, ax = plt.subplots(figsize=(8, 5))
bins = np.linspace(0.3, 0.75, 25)
ax.hist(nbp, bins=bins, density=True, alpha=0.5, color="gray",
        label=f"No breakout (n={len(nbp)})")
ax.hist(bp,  bins=bins, density=True, alpha=0.7, color="#4C72B0",
        label=f"Breakout (n={len(bp)})")
ax.set_xlabel("True Shooting % in input season")
ax.set_ylabel("Density")
ax.set_title("TS% distribution: breakout vs non-breakout")
ax.legend()
plt.tight_layout()
plt.savefig(OUT / "ts_distribution_breakout.png", dpi=160)
plt.close()
print("Saved ts_distribution_breakout.png")

# ── 3. Minutes vs Points scatter (colored by breakout) ───────────────────────
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(eda.loc[eda.breakout_next_year==0, "mp_per_game"],
           eda.loc[eda.breakout_next_year==0, "pts_per_game"],
           alpha=0.3, s=12, color="steelblue", label="No breakout")
ax.scatter(eda.loc[eda.breakout_next_year==1, "mp_per_game"],
           eda.loc[eda.breakout_next_year==1, "pts_per_game"],
           alpha=0.7, s=18, color="#DD8452", label="Breakout")
ax.set_xlabel("Minutes per game")
ax.set_ylabel("Points per game")
ax.set_title("Minutes vs scoring (by breakout outcome)")
ax.legend()
plt.tight_layout()
plt.savefig(OUT / "minutes_vs_scoring_breakout.png", dpi=160)
plt.close()
print("Saved minutes_vs_scoring_breakout.png")

# ── 4. Breakout rate by individual age (with player-count line) ───────────────
age_stats = (
    eda.groupby("age")["breakout_next_year"]
    .agg(total="size", breakouts="sum", rate="mean")
    .loc[lambda x: (x.index >= 18) & (x.index <= 28)]
    .reset_index()
)

fig, ax1 = plt.subplots(figsize=(9, 5))
ax1.bar(age_stats["age"], age_stats["rate"] * 100,
        color="#4C72B0", alpha=0.8, zorder=2)
ax1.set_xlabel("Age in input season")
ax1.set_ylabel("Breakout rate (%)", color="#4C72B0")
ax1.tick_params(axis="y", labelcolor="#4C72B0")
ax1.set_ylim(0, age_stats["rate"].max() * 130)
ax1.set_xticks(age_stats["age"])

ax2 = ax1.twinx()
ax2.plot(age_stats["age"], age_stats["total"].cumsum(),
         color="gray", marker="o", linewidth=1.5, label="n players (cumulative)")
ax2.set_ylabel("Player count (cumulative)", color="gray")
ax2.tick_params(axis="y", labelcolor="gray")
ax2.legend(loc="upper right")

ax1.set_title("Breakout rate by age (age ≤ 27 eligible)")
plt.tight_layout()
plt.savefig(OUT / "breakout_rate_by_age_detailed.png", dpi=160)
plt.close()
print("Saved breakout_rate_by_age_detailed.png")

print("\nAll 4 charts saved to reports/week_06/")
