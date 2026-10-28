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

expected_seasons = set(range(2021, 2027))
found_seasons = set(nba["season"].dropna.().astype(int))
missing_seasons = sorted(expected_seasons - found_seasons)
print("Seasons found:", sorted(found_seasons))

if missing_seasons:
    print("Missing seasons:", missing_seasons)

else:
    print("All six expected seasons are present.")

print(nba.groupby("season").size())

important = ["age", "g", "mp_per_game", "pts_per_game"]

print(nba[important].isna().sum())
print(nba[important].dtypes)
print(nba[important].describe())

print("Missing player IDs:", nba["player_id"].isna().sum())

if nba["player_id"].isna().any():
    raise ValueError("Player IDs are missing; resolve these rows before deduplication.")

keys = ["player_id", "season"]

duplicates = nba.loc[nba.duplicated(subset=keys, keep=False)]
print(duplicates[["player", "player_id", "season", "tm", "g", "pts_per_game"]].head(25))

nba["combined_team_row"] = (
    nba["tm"].astype("string").str.fullmatch(r"\d+TM").fillna(False)
)

if not duplicates.empty:
    counts = (
        nba.loc[nba.duplicated(subset=keys, keep=False)]
        .groupby(keys)["combined_team_row"]
        .sum()
    )
    if not counts.eq(1).all():
        raise ValueError(
            "Some duplicate player-seasons have no unique combined row. "
            "Investigate these groups before proceeding."
        )

nba = (
    nba.sort_values("combined_team_row", ascending=False, kind="stable")
       .drop_duplicates(subset=keys, keep="first")
       .drop(columns="combined_team_row")
)

assert not nba.duplicated(subset=keys).any()

output = Path("data/processed/player_seasons_2020_2026.csv")
output.parent.mkdir(parents=True, exist_ok=True)

nba = nba.sort_values(["season", "player_id"])
nba.to_csv(output, index=False)

check = pd.read_csv(output)
print("Saved rows:", len(check))
print("Season counts:")
print(check.groupby("season").size())
print("Duplicate player-seasons:", check.duplicated(keys).sum())



