# Project D — Week 5: Advanced Stats & Breakout Labels

**Project:** NBA Breakout Radar  
**Group:** Eclipse Analytics — Project D  
**Week:** 5 (October 26–November 1, 2026)  
**Focus:** Pandas merges, matching consecutive NBA seasons, and supervised-learning labels  
**Expected effort:** Approximately 5–7 hours per member

## Objective

Turn last week's cleaned NBA player-season dataset into **historical examples with a known outcome**: did this player experience a scoring breakout **the following season**?

We will add true shooting percentage (`ts_percent`), match each player's season with their next season, and create the target column **`breakout_next_year`** (1 = yes, 0 = no). **Do not train a machine learning model yet.** That comes after everyone understands how the labels were created.

> **Important:** The next season is used to determine the correct historical answer (the *label*). It must **not** be used as a predictive input feature. Otherwise, the model would be given information from the future (**data leakage**).

### Starting point

You should have finished Week 4 and have:

- `data/processed/player_seasons_2020_2026.csv` — one NBA player-season row per `player_id` and `season`.
- `src/clean_data.py` — the reproducible cleaning script.
- A shared GitHub repository and a short note about missing seasons or data limitations.

**Source:** [NBA/ABA/BAA Stats — Sumitro Datta (Kaggle)](https://www.kaggle.com/datasets/sumitrodatta/nba-aba-baa-stats). Download **`Advanced.csv`** from the same dataset version used in Week 4. This week's examples assume the Kaggle columns `player_id`, `player`, `season`, `lg`, `tm`, and `ts_percent`. **Inspect your downloaded headers first:** some mirrors use `team` instead of `tm`.

## Folder structure for this week

```text
NBA-Breakout-Radar/
├── README.md
├── assignments/
│   ├── week_04.md
│   └── week_05.md
├── data/
│   ├── raw/
│   │   ├── Player Per Game.csv
│   │   └── Advanced.csv
│   └── processed/
│       ├── player_seasons_2020_2026.csv
│       ├── player_seasons_with_advanced.csv
│       ├── labeled_breakouts.csv
│       └── prediction_inputs_2025_26.csv
├── src/
│   ├── clean_data.py
│   └── build_breakout_labels.py
└── requirements.txt
```

Only upload source data and derived CSVs to GitHub when allowed by the source license. Otherwise, commit the reproducible scripts and download instructions; ignore restricted CSVs in `.gitignore`.

---

## Assignment 1 — Inspect and clean advanced statistics

Create `src/build_breakout_labels.py`. Run this script from the **repository root**.

```python
from pathlib import Path
import pandas as pd

PROCESSED = Path("data/processed")
RAW = Path("data/raw")

# Load Week 4's cleaned per-game statistics and the new advanced table.
stats = pd.read_csv(
    PROCESSED / "player_seasons_2020_2026.csv",
    dtype={"player_id": "string"}
)
advanced = pd.read_csv(
    RAW / "Advanced.csv",
    dtype={"player_id": "string"}
)

stats.columns = stats.columns.str.strip()
advanced.columns = advanced.columns.str.strip()

print("Per-game columns:", stats.columns.tolist())
print("Advanced columns:", advanced.columns.tolist())
print("Advanced sample:")
print(advanced.head())
```

**Syntax explained**

- `pd.read_csv(...)`: Opens a CSV as a DataFrame.
- `dtype={"player_id": "string"}`: Keeps IDs as identifiers rather than decimal numbers. Both files need the same ID type for matching.
- `.columns.str.strip()`: Removes accidental whitespace in column names.
- `.columns.tolist()` and `.head()`: Help you inspect the real file before making assumptions.

Now validate the fields and keep NBA records from 2020–21 to 2025–26:

```python
# Some copies rename the team column. Use the actual header if it differs.
if "tm" not in advanced.columns and "team" in advanced.columns:
    advanced = advanced.rename(columns={"team": "tm"})

keys = ["player_id", "season"]
required_advanced = {"player_id", "season", "lg", "tm", "ts_percent"}
missing = required_advanced - set(advanced.columns)
if missing:
    raise ValueError(f"Advanced.csv is missing columns: {sorted(missing)}")

advanced["season"] = pd.to_numeric(advanced["season"], errors="coerce")
advanced["ts_percent"] = pd.to_numeric(
    advanced["ts_percent"], errors="coerce"
)

advanced = advanced.loc[
    advanced["lg"].eq("NBA") & advanced["season"].between(2021, 2026)
].copy()

print(advanced.groupby("season").size())
print("Missing TS% values:", advanced["ts_percent"].isna().sum())
print(advanced["ts_percent"].describe())
```

**Syntax explained**

- `.rename(columns={...})`: Renames a column when this source version uses another header.
- `set(...)`: Checks required columns before continuing.
- `pd.to_numeric(..., errors="coerce")`: Converts strings to numbers; invalid entries become missing values.
- `.eq("NBA")` and `.between(2021, 2026)`: Restrict the table to our league and seasons.
- `.describe()`: Helps determine whether true shooting is recorded as a decimal, such as `0.570` (57%).

**Check:** For this assignment, our breakout definition treats a two-percentage-point TS% decline as **`0.02`** if the dataset uses 0–1 proportions. If your file uses values such as `57.0`, convert consistently and document the change. **Do not mix the two scales.**

### Handle traded-player duplicates in `Advanced.csv`

Week 4 resolved multiple team rows in the per-game table. The advanced table may contain the same issue. Keep each player's **combined season row** (`2TM`, `3TM`, etc.) when present, instead of choosing a random team stint.

```python
# The same player can appear more than once in a season after a trade.
repeat = advanced.duplicated(subset=keys, keep=False)
advanced["combined_row"] = (
    advanced["tm"].astype("string")
    .str.fullmatch(r"\d+TM")
    .fillna(False)
)

# If a group has multiple records, it must have exactly one combined row.
combined_counts = (
    advanced.loc[repeat].groupby(keys)["combined_row"].sum()
)
if not combined_counts.eq(1).all():
    raise ValueError("Inspect traded players without a unique combined row")

advanced = (
    advanced.sort_values("combined_row", ascending=False, kind="stable")
    .drop_duplicates(subset=keys, keep="first")
    .drop(columns="combined_row")
)

assert not advanced.duplicated(subset=keys).any()
```

**Syntax explained**

- `.duplicated(subset=keys, keep=False)`: Identifies every row in a duplicated player-season group.
- `.str.fullmatch(r"\d+TM")`: Finds total rows labeled like `2TM` or `3TM`.
- `.groupby(keys)[...].sum()`: Counts combined rows per duplicate group.
- `.drop_duplicates(...)`: Keeps one season-wide record **after verifying** that the combined record is present.
- `assert`: Makes the script stop if the table still contains duplicate player-seasons.

**Deliverable:** The advanced statistics table is filtered to the NBA and has no duplicate `player_id` + `season` combinations. Record how many missing TS% values remain.

---

## Assignment 2 — Merge per-game and advanced statistics

Merge the advanced `ts_percent` column into Week 4's cleaned per-game statistics.

```python
# Ensure consistent merge-key types in both tables.
stats["season"] = pd.to_numeric(stats["season"], errors="coerce")

# Week 4 should already have one row per player-season.
assert not stats.duplicated(subset=keys).any()

with_ts = stats.merge(
    advanced[keys + ["ts_percent"]],
    on=keys,
    how="left",
    validate="one_to_one",
    indicator=True
)

print(with_ts["_merge"].value_counts())
print("Missing TS% after merge:", with_ts["ts_percent"].isna().sum())

# Save the merged dataset without the temporary merge-audit column.
PROCESSED.mkdir(parents=True, exist_ok=True)
with_ts.drop(columns="_merge").to_csv(
    PROCESSED / "player_seasons_with_advanced.csv",
    index=False
)
```

**Syntax explained**

- `.merge(...)`: Connects two tables using matching IDs and seasons (like a database JOIN).
- `on=keys`: Matches records based on `player_id` **and** `season`.
- `how="left"`: Keeps every cleaned per-game row, even if its advanced-stat row is missing.
- `validate="one_to_one"`: Raises an error if either table contains duplicate matching keys.
- `indicator=True`: Adds `_merge`, which shows matched rows (`both`) versus rows missing from the right table (`left_only`).
- `.to_csv(..., index=False)`: Saves the processed dataset without an extra row-number column.

**Check:** Do not automatically fill missing `ts_percent` with `0`. Missing shooting efficiency and zero shooting efficiency are not the same thing. Inspect unmatched rows and report how many remain.

**Deliverable:** `data/processed/player_seasons_with_advanced.csv` and a short record of the match rate.

---

## Assignment 3 — Match a player's current season to the next season

Now we need to know what happened **one season after** each observation.

```python
player_data = with_ts.drop(columns="_merge").copy()

# These fields may have been loaded as strings; convert them deliberately.
numeric = ["age", "g", "mp_per_game", "pts_per_game", "ts_percent"]
for column in numeric:
    player_data[column] = pd.to_numeric(
        player_data[column], errors="coerce"
    )

# Check scale: these instructions assume TS% is 0 to 1.
valid_ts = player_data["ts_percent"].dropna()
if not valid_ts.between(0, 1).all():
    raise ValueError("Check TS% scale before calculating breakout labels")

# Make a second table containing the following season's outcomes.
next_year = player_data[
    ["player_id", "season", "pts_per_game", "mp_per_game", "g", "ts_percent"]
].copy()

# Shift the *join key* back: next-year 2024 will match current-year 2023.
next_year["season"] = next_year["season"] - 1

next_year = next_year.rename(columns={
    "pts_per_game": "next_ppg",
    "mp_per_game": "next_mpg",
    "g": "next_games",
    "ts_percent": "next_ts"
})

history = player_data.merge(
    next_year,
    on=["player_id", "season"],
    how="left",
    validate="one_to_one"
)

# Example: the 2023 season-ending row now shows what happened in 2024.
print(history[[
    "player", "season", "pts_per_game", "next_ppg", "ts_percent", "next_ts"
]].head(10))
```

**Syntax explained**

- `for column in numeric`: Repeats a cleaning operation for several numeric columns.
- `.dropna()`: Here, only removes missing entries when *checking the TS% scale*; it does not delete player rows.
- `next_year["season"] - 1`: Aligns the next-season record to the current player's season for merging.
- `.rename(columns={...})`: Separates previous-season statistics from next-season outcomes.
- `.merge(..., how="left")`: Keeps current-year players even if they did not have a following-year record.

**Example:** A player with `season = 2023` (2022–23) should match that same player's `season = 2024` (2023–24). **Check a real player manually in the CSV** to confirm the shift works.

**Important:** Missing next-season data does not prove a player *failed* to break out. It could mean they did not play, left the league, or were omitted by the source. For this first model, we will explicitly track unmatched seasons and exclude those outcomes from labeled training rows rather than silently assigning `0`. Record this choice as a limitation; we can revisit how to treat NBA exits later.

---

## Assignment 4 — Apply our provisional breakout definition

**Proposed historical input eligibility (starting season):**

- Age **27 or younger**.
- At least **40 games played**.
- At least **15 minutes per game**.

**Breakout in the following season:**

- PPG increases by **at least 5.0**.
- Following-season minutes per game are **at least 20**.
- Following-season games played are **at least 40**.
- True shooting percentage does **not** decrease by more than **2 percentage points** (a change of `-0.02` on the 0–1 scale).

These are **project-defined rules**, not a universal NBA definition. The team may adjust them after inspecting the number of positive examples. If you change a threshold, document and justify it **before** evaluating the final test set.

```python
# Only the five input seasons with a *known* next-season window
# can be used to create 2020-21 through 2024-25 historical examples.
history = history.loc[history["season"].between(2021, 2025)].copy()

eligible = (
    history["age"].le(27)
    & history["g"].ge(40)
    & history["mp_per_game"].ge(15)
)
history = history.loc[eligible].copy()

print("Eligible starting-season rows:", len(history))
print("No following-season row:", history["next_ppg"].isna().sum())

# Labels require all relevant next-season outcomes and both TS% values.
label_columns = [
    "pts_per_game", "ts_percent", "next_ppg", "next_mpg",
    "next_games", "next_ts"
]
labeled = history.dropna(subset=label_columns).copy()

labeled["ppg_change"] = (
    labeled["next_ppg"] - labeled["pts_per_game"]
)
labeled["ts_change"] = labeled["next_ts"] - labeled["ts_percent"]

breakout = (
    labeled["ppg_change"].ge(5.0)
    & labeled["next_mpg"].ge(20)
    & labeled["next_games"].ge(40)
    & labeled["ts_change"].ge(-0.02)
)
labeled["breakout_next_year"] = breakout.astype(int)

print(labeled["breakout_next_year"].value_counts())
print(labeled.groupby("season")["breakout_next_year"].agg(["size", "sum", "mean"]))
```

**Syntax explained**

- `.le(27)` means **less than or equal to 27**.
- `.ge(40)` means **greater than or equal to 40**.
- `&` combines conditions, all of which must be true.
- `.dropna(subset=...)`: Excludes observations for which we cannot fairly determine the target under this definition.
- `.astype(int)`: Converts `True`/`False` into `1`/`0`.
- `.value_counts()`: Counts breakout and non-breakout examples.
- `.groupby(...).agg(["size", "sum", "mean"])`: Displays the number of eligible player-seasons, number of breakouts, and breakout rate for each starting season.

**Example to understand the label:** 2022–23: 12 PPG, 23 MPG, 55% TS → 2023–24: 18 PPG, 26 MPG, 54% TS, 60 games. If the starting player was eligible, this meets our provisional rules: `+6 PPG`, `26 MPG`, `60 games`, and only a **1-percentage-point** TS drop. Label = `1`.

**Deliverable:** A labeled historical dataset containing both player statistics and the `breakout_next_year` label. Keep `next_*` columns for **auditing only**; they must not be model inputs.

---

## Assignment 5 — Prepare the 2025–26 prediction candidates

The final model will eventually use **2025–26** statistics to estimate **2026–27** breakouts. Their 2026–27 outcomes are not yet available, so **do not create fake labels** for them.

```python
# Candidates are the most recent completed season, not training labels.
candidates = player_data.loc[
    player_data["season"].eq(2026)
    & player_data["age"].le(27)
    & player_data["g"].ge(40)
    & player_data["mp_per_game"].ge(15)
].copy()

# Keep current-season features only; no next-year data.
features = [
    "player_id", "player", "season", "age", "g",
    "mp_per_game", "pts_per_game", "ts_percent"
]
candidates = candidates[features]

# Save only the historical supervised examples and current candidates.
labeled.to_csv(PROCESSED / "labeled_breakouts.csv", index=False)
candidates.to_csv(
    PROCESSED / "prediction_inputs_2025_26.csv", index=False
)

print("Labeled examples:", len(labeled))
print("2025-26 prediction candidates:", len(candidates))
```

**Syntax explained**

- `.eq(2026)`: Selects the season **ending** in 2026 (2025–26).
- `features = [...]`: Keeps only fields available at prediction time.
- `.to_csv(..., index=False)`: Saves each dataset for the next week's EDA and model-building work.

**Check:** If `candidates` is empty, verify that the Kaggle download contains complete 2025–26 statistics and that the season is coded as `2026`. Do not invent candidates.

---

## Assignment 6 — Verify the output and work together

Everyone should run the script and participate in reviewing the results. Split up **tasks for this week**, not permanent roles: one person coordinates the merge, another reviews label logic, and another checks the output and documentation; then rotate next week. Every member should understand the entire pipeline.

```python
# These are required integrity checks before accepting the files.
assert not player_data.duplicated(subset=keys).any()
assert not labeled.duplicated(subset=keys).any()
assert labeled["breakout_next_year"].isin([0, 1]).all()
assert labeled["season"].between(2021, 2025).all()
assert candidates["season"].eq(2026).all()

# Print a handful of actual positive cases for manual review.
print(labeled.loc[
    labeled["breakout_next_year"].eq(1),
    ["player", "season", "pts_per_game", "next_ppg", "ppg_change",
     "ts_percent", "next_ts", "next_games", "next_mpg"]
].head(10))
```

**Additional manual checks**

- Confirm at least **two matched player-seasons** by looking at the real CSV records.
- Check at least **one traded player**, if any are present.
- Verify TS% values use the same units in both years.
- Count how many eligible starting rows were removed because the following-season outcome or TS% was missing.
- Record how many `1` labels exist. If the number is extremely small, bring that issue to the next team meeting; we may need more historical seasons or a revised definition.
- Save a short explanation of the missing-data policy and your final label definition in the README or a `docs/label_definition.md` file.

### Important: avoid data leakage

For **Week 6 onward**, the model's `X` features must come only from the starting year (for example, `age`, `g`, `mp_per_game`, `pts_per_game`, `ts_percent`). The answer `y` is `breakout_next_year`. **Never use** `next_ppg`, `next_mpg`, `next_games`, `next_ts`, `ppg_change`, or `ts_change` as input features: these columns already know what happened in the future.

## End-of-week deliverables

- [ ] Add `Advanced.csv` to the local raw-data folder (or document how to obtain it).
- [ ] Create `src/build_breakout_labels.py` and run it from the repository root.
- [ ] Deduplicate advanced stats carefully, using combined team records when available.
- [ ] Merge per-game and advanced tables using `player_id` + `season`.
- [ ] Generate `data/processed/player_seasons_with_advanced.csv`.
- [ ] Match the same player across consecutive seasons.
- [ ] Create `breakout_next_year` labels for eligible, observable historical examples.
- [ ] Generate `data/processed/labeled_breakouts.csv`.
- [ ] Generate `data/processed/prediction_inputs_2025_26.csv` if 2025–26 is available.
- [ ] Document missing values, eligibility filters, label counts, and limitations.
- [ ] Every member has contributed to and reviewed the Week 5 pull request.
- [ ] Do not redistribute CSV files unless permitted by the dataset license.

## Five-minute end-of-week walkthrough

The group should demonstrate the actual output of the pipeline: **(1)** the Kaggle data source, **(2)** a successful advanced-stat merge, **(3)** a matched pair of consecutive seasons, **(4)** why a real row received label `1` or `0`, and **(5)** how the 2025–26 candidate file differs from labeled historical data.

**Project Manager checkpoint:** Ensure the counts are credible and that **all three members** can explain the difference between an **input feature** and an **outcome label**. No model training until this is clear.

**Week 6 preview:** Exploratory data analysis, plot historical scoring changes, inspect class imbalance, choose safe prediction features, and train our first Logistic Regression baseline.
