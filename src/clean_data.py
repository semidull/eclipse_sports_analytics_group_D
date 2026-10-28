from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/Player Per Game.csv")
df = pd.read_csv(RAW_PATH)

print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.info())

df.columns = df.columns.str.strip()
required = [
    "player_id", "player", "season", "lg", "tm",
    "age", "g", "mp_per_game", "pts_per_game"
]
missing_columns = sorted(set(required) - set(df.columns))
if missing_columns:
    raise ValueError(f"Missing expected columns: {missing_columns}")

df["season"] = pd.to_numeric(df["season"], errors="coerce")

nba = df.loc[
    df["lg"].eq("NBA") & df["season"].between(2021, 2026)
].copy()

print(nba.groupby("season").size())

