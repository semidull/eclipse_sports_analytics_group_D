from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/Player Per Game.csv")
df = pd.read_csv(RAW_PATH)

print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.info())

column_dictionary = {
    "player_id": "Player identifier; preferable to joining by name.",
    "player": "Player's name.",
    "season": "Season-ending year (2021 = 2020-21).",
    "lg": "League (NBA, ABA, etc.).",
    "tm": "Team; traded players may have a combined 2TM or 3TM row.",
    "age": "Player's age during the season.",
    "g": "Games played.",
    "mp_per_game": "Minutes per game.",
    "pts_per_game": "Points per game.",
    "fga_per_game": "Field-goal attempts per game.",
    "fg_percent": "Field-goal percentage.",
}

print("\n=== COLUMN DICTIONARY ===")
for col, meaning in column_dictionary.items():
    if col in df.columns:
        print(f"{col}: {meaning}")
        print(f"  dtype: {df[col].dtype} | missing: {df[col].isna().sum()}")
        print(f"  examples: {df[col].dropna().head(3).tolist()}")
    else:
        print(f"{col}: NOT FOUND in this download")

print("\nSeasons in raw file:", sorted(df["season"].dropna().unique())[-10:])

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
found_seasons = set(nba["season"].dropna().astype(int))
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

print("\n=== SURPRISING VALUE CHECKS ===")

missing_rows = nba[nba[important].isna().any(axis=1)]
print("Rows with a missing important value:", len(missing_rows))
print(missing_rows[["player", "season", "tm"] + important].head(10))

print("Age outside 15-50:", (~nba["age"].between(15, 50)).sum())
print("Games outside 0-82:", (~nba["g"].between(0, 82)).sum())
print("Minutes outside 0-48:", (~nba["mp_per_game"].between(0, 48)).sum())
print("Negative points per game:", (nba["pts_per_game"] < 0).sum())

print(nba.nlargest(5, "pts_per_game")[["player", "season", "g", "pts_per_game"]])

print("Players with 5 or fewer games:", (nba["g"] <= 5).sum())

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



