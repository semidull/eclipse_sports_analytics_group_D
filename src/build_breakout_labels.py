"""
Week 5: Build breakout labels from cleaned player-season data.

Breakout definition:
  - Player was age <= 27 in the starting season
  - Played >= 40 games in BOTH the starting and next season
  - Points per game increased by >= 5.0 in the next season

Outputs:
  data/processed/labeled_breakouts.csv      -- seasons 2021-2025 (labeled)
  data/processed/prediction_inputs_2025_26.csv -- season 2026 (no label)
"""
from pathlib import Path
import pandas as pd

PROCESSED = Path("data/processed")
SEASONS_PATH = PROCESSED / "player_seasons_2021_2026.csv"

PPG_INCREASE = 5.0
MAX_AGE = 27
MIN_GAMES = 40

df = pd.read_csv(SEASONS_PATH, dtype={"player_id": "string"})
df.columns = df.columns.str.strip()

for col in ["season", "age", "g", "mp_per_game", "pts_per_game", "ts_percent"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Build a lookup of next-season stats for joining
next_cols = ["player_id", "season", "pts_per_game", "mp_per_game", "g", "ts_percent"]
next_season = (
    df[next_cols]
    .copy()
    .rename(columns={
        "season": "next_season",
        "pts_per_game": "next_ppg",
        "mp_per_game": "next_mpg",
        "g": "next_games",
        "ts_percent": "next_ts",
    })
)
next_season["season"] = next_season["next_season"] - 1

# Join each player-season to their following season
labeled = df.merge(
    next_season.drop(columns="next_season"),
    on=["player_id", "season"],
    how="left",
)

labeled["ppg_change"] = labeled["next_ppg"] - labeled["pts_per_game"]
labeled["ts_change"] = labeled["next_ts"] - labeled["ts_percent"]

# Apply breakout definition
labeled["breakout_next_year"] = (
    labeled["age"].le(MAX_AGE)
    & labeled["g"].ge(MIN_GAMES)
    & labeled["next_games"].ge(MIN_GAMES)
    & labeled["ppg_change"].ge(PPG_INCREASE)
).astype(int)

# Rows without a next season get NaN for next-year columns; label becomes NaN
no_next = labeled["next_ppg"].isna()
labeled.loc[no_next, "breakout_next_year"] = pd.NA

# Labeled set: seasons 2021-2025 (each has a known next season in the data)
labeled_set = labeled.loc[
    labeled["season"].between(2021, 2025) & labeled["breakout_next_year"].notna()
].copy()
labeled_set["breakout_next_year"] = labeled_set["breakout_next_year"].astype(int)

# Future predictions: season 2026 (no next season yet)
future = df.loc[df["season"].eq(2026)].copy()

# Save
PROCESSED.mkdir(parents=True, exist_ok=True)

keep_cols = [
    "player_id", "player", "season", "age", "g",
    "mp_per_game", "pts_per_game", "ts_percent", "traded",
    "breakout_next_year",
    "next_ppg", "next_mpg", "next_games", "next_ts", "ppg_change", "ts_change",
]
labeled_set[keep_cols].to_csv(PROCESSED / "labeled_breakouts.csv", index=False)

future_keep = [
    "player_id", "player", "season", "age", "g",
    "mp_per_game", "pts_per_game", "ts_percent", "traded",
]
future[future_keep].to_csv(PROCESSED / "prediction_inputs_2025_26.csv", index=False)

print(f"Labeled rows: {len(labeled_set)}")
print(f"Breakouts:    {int(labeled_set['breakout_next_year'].sum())}")
print(f"Breakout rate: {labeled_set['breakout_next_year'].mean():.1%}")
print(f"\nBreakouts per season:")
print(labeled_set.groupby("season")["breakout_next_year"].agg(["sum", "mean"]).rename(columns={"sum": "breakouts", "mean": "rate"}))
print(f"\nFuture prediction candidates (2026): {len(future)}")

assert not labeled_set.duplicated(["player_id", "season"]).any()
assert labeled_set["breakout_next_year"].isin([0, 1]).all()
print("\nAll checks passed.")
