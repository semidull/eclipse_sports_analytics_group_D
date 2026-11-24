from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score, recall_score
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data/processed/labeled_breakouts.csv")
OUT = Path("reports/week_07")
OUT.mkdir(parents=True, exist_ok=True)

# Keep features identical to Week 6 so comparisons are fair.
FEATURES = ["age", "g", "mp_per_game", "pts_per_game", "ts_percent"]
TARGET = "breakout_next_year"

df = pd.read_csv(DATA)
required = FEATURES + ["player", "season", TARGET]
missing = sorted(set(required) - set(df.columns))
if missing:
    raise ValueError(f"Missing columns: {missing}")

for col in FEATURES + ["season", TARGET]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[TARGET].isna().any():
    raise ValueError("Check missing breakout labels before training")

# 2021 = the 2020-21 NBA season. Keep 2025 held out for Week 8.
train = df.loc[df["season"].between(2021, 2023)].copy()
val = df.loc[df["season"].eq(2024)].copy()

if train.empty or val.empty:
    raise ValueError("Training/validation rows are missing")
if train[TARGET].nunique() != 2 or val[TARGET].nunique() != 2:
    raise ValueError("Both training and validation need breakout and non-breakout cases; investigate or expand seasons")

X_train = train[FEATURES]
y_train = train[TARGET].astype(int)
X_val = val[FEATURES]
y_val = val[TARGET].astype(int)

print(f"Train: {len(train)} rows, {int(y_train.sum())} breakouts")
print(f"Val:   {len(val)} rows, {int(y_val.sum())} breakouts")

models = {
    "Baseline": DummyClassifier(strategy="prior"),
    "Logistic Regression": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    ),
    "Random Forest": make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
    )
}

def evaluate(name, true, predicted, probabilities):
    return {
        "model": name,
        "precision": precision_score(true, predicted, zero_division=0),
        "recall": recall_score(true, predicted, zero_division=0),
        "f1": f1_score(true, predicted, zero_division=0),
        "average_precision": average_precision_score(true, probabilities)
    }

rows = []
validation_predictions = val[["player", "season", TARGET]].copy()

for name, model in models.items():
    model.fit(X_train, y_train)
    predicted = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]
    rows.append(evaluate(name, y_val, predicted, probabilities))
    short_name = name.lower().replace(" ", "_")
    validation_predictions[f"{short_name}_score"] = probabilities

comparison = pd.DataFrame(rows)
print(comparison.to_string(index=False))
comparison.to_csv(OUT / "validation_model_comparison.csv", index=False)
validation_predictions.to_csv(OUT / "validation_predictions.csv", index=False)

ax = comparison.plot.bar(
    x="model", y="average_precision", legend=False, rot=0
)
ax.set_ylim(0, 1)
ax.set_ylabel("Average precision (validation)")
ax.set_title("Breakout model comparison — validation season")
plt.tight_layout()
plt.savefig(OUT / "validation_model_comparison.png", dpi=160)
plt.close()

# Feature importance is exploratory, NOT proof of cause and effect.
forest = models["Random Forest"].named_steps["randomforestclassifier"]
importance = pd.Series(forest.feature_importances_, index=FEATURES)
importance.sort_values().plot.barh(title="Random Forest feature importance")
plt.xlabel("Relative importance (tree-based)")
plt.tight_layout()
plt.savefig(OUT / "random_forest_feature_importance.png", dpi=160)
plt.close()

# Choose between the two ML models using validation AP ONLY.
ml_comparison = comparison.loc[comparison["model"] != "Baseline"]
selected_name = ml_comparison.sort_values(
    "average_precision", ascending=False
).iloc[0]["model"]

joblib.dump(models[selected_name], OUT / "selected_model_train_only.joblib")
(OUT / "selected_model.json").write_text(
    json.dumps({
        "selected_model": selected_name,
        "selection_metric": "validation average_precision",
        "features": FEATURES,
        "training_input_seasons": [2021, 2022, 2023],
        "validation_input_season": 2024,
        "test_input_season_untouched": 2025
    }, indent=2),
    encoding="utf-8"
)
print("Selected for Week 8 final testing:", selected_name)
