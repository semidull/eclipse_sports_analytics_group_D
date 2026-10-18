# Project D — Week 4: Dataset Setup & Data Cleaning

**Project:** NBA Breakout Radar  
**Group:** Eclipse Analytics — Project D  
**Week:** 4 (October 19–25, 2026)  
**Focus:** Python, Pandas, NBA player-season data, and GitHub collaboration  
**Expected effort:** Approximately 5–7 hours per member

## Objective

Prepare a clean, well-documented dataset that we can use to study NBA scoring breakouts. **No machine learning this week.** Every member should be able to explain where the data came from, what each observation represents, and how we cleaned it.

**Eclipse milestone:** Finalize and submit our proposed research question for Week 4 approval. Do this alongside the data work; we should not assume approval until leadership confirms it.

**Proposed research question:** *Can an NBA player's age, playing time, scoring efficiency, and previous-season statistics help predict whether they experience a scoring breakout the following season?*

## Dataset

**Source:** [NBA/ABA/BAA Stats — Kaggle (Sumitro Datta)](https://www.kaggle.com/datasets/sumitrodatta/nba-aba-baa-stats)

For this week, download **`Player Per Game.csv`**. We may add **`Advanced.csv`** next week for true shooting percentage (`ts_percent`).

Use **NBA regular-season player statistics for 2020–21 through 2025–26**. In this dataset, `season` is generally the **season-ending year**: `2021` means 2020–21 and `2026` means 2025–26. **Verify the values in your actual download before filtering.** If the source does not include all six seasons, document what is missing rather than creating rows.

### Repository structure

```text
NBA-Breakout-Radar/
├── README.md
├── assignments/
│   └── week_04.md
├── data/
│   ├── raw/
│   │   └── Player Per Game.csv
│   └── processed/
│       └── player_seasons_2020_2026.csv
├── src/
│   └── clean_data.py
└── requirements.txt
```

Only commit the raw Kaggle CSV if redistribution is permitted by the dataset's license. Otherwise add `data/raw/` to `.gitignore`, document how teammates can download it, and commit only appropriate scripts and derived outputs.

## Assignment 1 — Load and inspect the CSV

Create `src/clean_data.py`. Run commands from the **repository root** (the folder containing `src/` and `data/`).

```python
from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/Player Per Game.csv")
df = pd.read_csv(RAW_PATH)

print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.info())
```

**Syntax explained**

- `from pathlib import Path`: Works with file paths across operating systems.
- `import pandas as pd`: Imports Pandas using the abbreviation `pd`.
- `pd.read_csv(...)`: Reads a CSV into a DataFrame (a table of rows and columns).
- `.head()`: Displays the first five rows.
- `.shape`: Returns `(number_of_rows, number_of_columns)`.
- `.columns.tolist()`: Displays the exact column names.
- `.info()`: Summarizes column types and non-null counts.

**Do:** Inspect and record the meaning of at least these columns, if present:

| Column | Meaning |
|---|---|
| `player_id` | Player identifier; preferable to joining by name |
| `player` | Player's name |
| `season` | Season-ending year (verify in the downloaded version) |
| `lg` | League (`NBA`, `ABA`, etc.) |
| `tm` | Team; traded players may have a combined `2TM` or `3TM` row |
| `age` | Age during the season |
| `g` | Games played |
| `mp_per_game` | Minutes per game |
| `pts_per_game` | Points per game |
| `fga_per_game` | Field-goal attempts per game |
| `fg_percent` | Field-goal percentage |

**Deliverable:** A script that loads the CSV and prints its structure, plus a short note on the dataset's season coverage.

## Assignment 2 — Keep only the NBA and the six seasons

Continue in `src/clean_data.py`:

```python
# Remove accidental whitespace from column names.
df.columns = df.columns.str.strip()

# Confirm these columns exist before cleaning.
required = [
    "player_id", "player", "season", "lg", "tm",
    "age", "g", "mp_per_game", "pts_per_game"
]
missing_columns = sorted(set(required) - set(df.columns))
if missing_columns:
    raise ValueError(f"Missing expected columns: {missing_columns}")

# The source typically stores NBA seasons by ending year.
df["season"] = pd.to_numeric(df["season"], errors="coerce")

# 2021 = 2020–21; 2026 = 2025–26.
nba = df.loc[
    df["lg"].eq("NBA") & df["season"].between(2021, 2026)
].copy()

print(nba.groupby("season").size())
```

**Syntax explained**

- `.str.strip()`: Removes extra spaces from text values, here column names.
- `set(required) - set(df.columns)`: Finds expected columns that are absent.
- `pd.to_numeric(..., errors="coerce")`: Converts values to numbers; unparseable values become missing (`NaN`), so inspect unexpected missing seasons.
- `.eq("NBA")`: Checks whether each row belongs to the NBA.
- `.between(2021, 2026)`: Keeps inclusive numeric values from 2021 to 2026.
- `&`: Combines the two filtering conditions; parentheses matter in Pandas expressions.
- `.loc[...]`: Selects rows matching the conditions.
- `.copy()`: Creates an independent DataFrame for later changes.
- `.groupby("season").size()`: Counts rows for each season.

**Do:** Check that each expected season appears. Record any missing season instead of fabricating statistics. Do **not** yet filter by age, games played, or minutes; those eligibility choices belong to the next stage of the project.

## Assignment 3 — Check missing values and data types

```python
important = ["age", "g", "mp_per_game", "pts_per_game"]

print(nba[important].isna().sum())
print(nba[important].dtypes)
print(nba[important].describe())

# Check for absent identifiers before deduplication.
print("Missing player IDs:", nba["player_id"].isna().sum())

if nba["player_id"].isna().any():
    raise ValueError("Player IDs are missing; resolve these rows before deduplication.")
```

**Syntax explained**

- `[important]`: Selects only the listed columns.
- `.isna().sum()`: Counts missing values in each column.
- `.dtypes`: Displays each column's data type.
- `.describe()`: Shows numeric summaries, such as minimum, maximum, and mean.

**Do:** Investigate surprising values and record them. Do **not** use `nba.dropna()` on the whole table; that could remove usable players without a clear reason. Explain any rows or columns you deliberately remove.

## Assignment 4 — Identify traded players and duplicate player-seasons

A traded player may appear once for each team **and** once for their combined season totals. Keeping every row would count that player more than once.

```python
keys = ["player_id", "season"]

# Rows sharing one player ID and season need investigation.
duplicates = nba.loc[nba.duplicated(subset=keys, keep=False)]
print(duplicates[["player", "player_id", "season", "tm", "g", "pts_per_game"]].head(25))

# Examples of combined-team codes: 2TM, 3TM, 4TM.
nba["combined_team_row"] = (
    nba["tm"].astype("string").str.fullmatch(r"\d+TM").fillna(False)
)

# Each duplicate group must have exactly one combined row before
# we automatically select it. Otherwise investigate manually.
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

# Put combined rows first, then keep one row per player-season.
nba = (
    nba.sort_values("combined_team_row", ascending=False, kind="stable")
       .drop_duplicates(subset=keys, keep="first")
       .drop(columns="combined_team_row")
)

assert not nba.duplicated(subset=keys).any()
```

**Syntax explained**

- `.duplicated(subset=keys, keep=False)`: Flags **all** rows in repeated player-season groups.
- `.str.fullmatch(r"\d+TM")`: Identifies combined multi-team records (such as `2TM`). `\d+` means one or more digits in a regular expression.
- `.groupby(keys)[...].sum()`: Counts combined rows within each player-season group.
- `.sort_values(...)`: Places combined records before partial team records.
- `.drop_duplicates(...)`: Keeps one row per player and season **after validation**.
- `assert`: Stops the script if a final integrity check fails.

**Important:** Never simply remove duplicate rows without inspecting them. If the source uses different combined-row codes, adjust this logic based on what you observe. If a duplicate group lacks a valid season-total row, report it and agree on a defensible fix with the team.

## Assignment 5 — Save and verify the cleaned dataset

```python
output = Path("data/processed/player_seasons_2020_2026.csv")
output.parent.mkdir(parents=True, exist_ok=True)

nba = nba.sort_values(["season", "player_id"])
nba.to_csv(output, index=False)

# Reopen to make sure the file was actually saved.
check = pd.read_csv(output)
print("Saved rows:", len(check))
print("Season counts:")
print(check.groupby("season").size())
print("Duplicate player-seasons:", check.duplicated(keys).sum())
```

**Syntax explained**

- `.parent.mkdir(parents=True, exist_ok=True)`: Creates the output folder if it does not already exist.
- `.sort_values([...])`: Sorts rows by season and player ID.
- `.to_csv(..., index=False)`: Saves data without writing the Pandas row index as an extra column.
- `len(check)`: Counts saved rows.

**Deliverable:** `data/processed/player_seasons_2020_2026.csv`, or clear instructions for regenerating it if the dataset's terms prevent redistribution.

## Assignment 6 — Collaborate on GitHub

All three members participate in **every** stage and must understand the complete script. Use temporary responsibilities (implementation, review, verification) rather than permanent data/ML/dashboard roles.

1. Agree on who will coordinate this week's pull request.
2. Every member independently runs the cleaning workflow and inspects the results.
3. Each member makes a meaningful contribution: a cleaning improvement, validation check, documentation update, or code review.
4. Review the script together before merging into `main`.
5. Do **not** commit datasets that the source license does not allow you to redistribute.

Useful Git commands:

```bash
git pull origin main
git switch -c week04-data-cleaning
git add src/clean_data.py assignments/week_04.md
git commit -m "Add Week 4 NBA data cleaning workflow"
git push -u origin week04-data-cleaning
```

- `git pull origin main`: Updates your local main branch (run while on `main`).
- `git switch -c ...`: Creates and switches to a new branch.
- `git add`: Stages selected files.
- `git commit -m`: Saves a versioned change with a description.
- `git push -u origin ...`: Uploads your branch for a pull request.

## End-of-week deliverables

- [ ] Research question submitted to Eclipse for Week 4 approval.
- [ ] Kaggle `Player Per Game.csv` downloaded and source credited.
- [ ] `src/clean_data.py` committed and runnable from the repository root.
- [ ] NBA seasons 2020–21 through 2025–26 filtered, or missing seasons documented.
- [ ] Missing values, data types, and duplicate player-season rows investigated.
- [ ] Traded-player combined rows handled without silently discarding team stints.
- [ ] Cleaned dataset saved to `data/processed/` (if redistribution allowed).
- [ ] All three members have contributed and reviewed the changes.
- [ ] Team can reproduce the clean dataset from the raw CSV.

## Five-minute end-of-week walkthrough

As a group, demonstrate: (1) opening the original CSV, (2) selecting NBA seasons, (3) locating a traded-player duplicate, (4) explaining why the combined row is used, and (5) regenerating the processed CSV.

**Week 5 preview:** Add `Advanced.csv` to obtain true shooting percentage, match consecutive seasons by player ID, and create `breakout_next_year` labels using the agreed breakout definition. Do not calculate these labels using future statistics as input features.
