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
print("Rows by season:\n", df.groupby("season").size().to_string())
print("Missing values:\n", df[required].isna().sum().to_string())
print("Breakout labels:\n", df["breakout_next_year"].value_counts(dropna=False).to_string())

assert not df.duplicated(["player_id", "season"]).any()
assert df["breakout_next_year"].isin([0, 1]).all()
assert df["season"].between(2021, 2025).all()

# ── Training seasons only for EDA ─────────────────────────────────────────────
train_eda = df.loc[df["season"].between(2021, 2023)].copy()

print("\nTraining examples:", len(train_eda))
print("Training breakouts:", int(train_eda["breakout_next_year"].sum()))
print("Training breakout rate:", f"{train_eda['breakout_next_year'].mean():.1%}")

# ── A. Breakout rate by age group ─────────────────────────────────────────────
train_eda["age_group"] = pd.cut(
    train_eda["age"],
    bins=[-float("inf"), 22, 24, 27],
    labels=["22 or younger", "23–24", "25–27"]
)

age_summary = (
    train_eda.groupby("age_group", observed=True)["breakout_next_year"]
    .agg(total="size", breakouts="sum", breakout_rate="mean")
)
print("\nBreakouts by age group:\n", age_summary.to_string())
age_summary.to_csv(OUT / "age_cohort_summary.csv")

fig, ax = plt.subplots(figsize=(7, 4))
(age_summary["breakout_rate"] * 100).plot(kind="bar", ax=ax, color="#4C72B0")
ax.set_title("Historical breakout rate by age group (training seasons 2021–2023)")
ax.set_xlabel("Starting-season age")
ax.set_ylabel("Breakout rate (%)")
ax.set_ylim(0, max(age_summary["breakout_rate"] * 100) * 1.3)
for i, v in enumerate(age_summary["breakout_rate"] * 100):
    ax.text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=10)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUT / "breakout_rate_by_age.png", dpi=160)
plt.close()
print("Saved breakout_rate_by_age.png")

# ── B. TS% by breakout outcome ────────────────────────────────────────────────
shooting_groups = [
    train_eda.loc[train_eda["breakout_next_year"].eq(0), "ts_percent"].dropna(),
    train_eda.loc[train_eda["breakout_next_year"].eq(1), "ts_percent"].dropna()
]

if all(len(g) > 0 for g in shooting_groups):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(shooting_groups, tick_labels=["No breakout", "Breakout"])
    ax.set_title("Starting-season TS% by next-year outcome (training seasons 2021–2023)")
    ax.set_ylabel("True shooting percentage (0–1 scale)")
    plt.tight_layout()
    plt.savefig(OUT / "ts_by_breakout.png", dpi=160)
    plt.close()
    print("Saved ts_by_breakout.png")

    no_bo = shooting_groups[0]
    bo = shooting_groups[1]
    print(f"\nTS% — No breakout: median={no_bo.median():.3f}, mean={no_bo.mean():.3f}")
    print(f"TS% — Breakout:    median={bo.median():.3f}, mean={bo.mean():.3f}")
else:
    print("Cannot make TS% comparison: one label group has no valid values.")
