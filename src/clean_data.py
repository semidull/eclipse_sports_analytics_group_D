from pathlib import Path
import pandas as pd

PPG_PATH = Path("data/raw/Player Per Game.csv")
ADV_PATH = Path("data/raw/Advanced.csv")
OUT_PATH = Path("data/processed/player_seasons_2021_2026.csv")

SEASONS = range(2021, 2027)
MIN_GAMES = 40


def nba_filter(df):
    return df.loc[
        df["lg"].eq("NBA") & df["season"].between(min(SEASONS), max(SEASONS))
    ].copy()


def is_combined(team_col):
    return team_col.astype(str).str.fullmatch(r"\dTM").fillna(False)


def dedup_keep_combined(df, keys):
    df["_combined"] = is_combined(df["team"])
    result = (
        df.sort_values("_combined", ascending=False, kind="stable")
          .drop_duplicates(subset=keys, keep="first")
          .drop(columns="_combined")
    )
    return result


ppg = pd.read_csv(PPG_PATH)
adv = pd.read_csv(ADV_PATH)

for df in (ppg, adv):
    df.columns = df.columns.str.strip()

ppg = nba_filter(ppg)
adv = nba_filter(adv)

keys = ["player_id", "season"]

# Flag traded players (more than one individual-team row in a season)
traded_flags = (
    ppg.loc[~is_combined(ppg["team"])]
    .groupby(keys)["team"]
    .count()
    .gt(1)
    .rename("traded")
    .reset_index()
)

ppg = dedup_keep_combined(ppg, keys)
adv = dedup_keep_combined(adv, keys)

assert not ppg.duplicated(subset=keys).any()
assert not adv.duplicated(subset=keys).any()

ppg = ppg.loc[ppg["g"] >= MIN_GAMES]

adv_cols = keys + ["ts_percent", "per", "ws", "bpm", "vorp", "usg_percent"]
merged = ppg.merge(adv[adv_cols], on=keys, how="left")

merged = merged.merge(traded_flags, on=keys, how="left")
merged["traded"] = merged["traded"].fillna(False)

pts_2324 = (
    merged.loc[merged["season"].eq(2024), keys + ["pts_per_game"]]
    .rename(columns={"pts_per_game": "pts_2324"})
    .drop(columns="season")
)
merged = merged.merge(pts_2324, on="player_id", how="left")
merged["pts_change_from_2324"] = merged["pts_per_game"] - merged["pts_2324"]
merged.loc[merged["season"].eq(2024), "pts_change_from_2324"] = pd.NA

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
merged = merged.sort_values(["season", "player_id"]).reset_index(drop=True)
merged.to_csv(OUT_PATH, index=False)

print(f"Saved {len(merged)} rows to {OUT_PATH}")
print(merged.groupby("season").size().to_string())
