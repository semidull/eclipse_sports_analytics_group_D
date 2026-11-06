from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score

DATA = Path("data/processed/labeled_breakouts.csv")
OUT = Path("reports/week_06")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
df["season"] = pd.to_numeric(df["season"], errors="coerce")

features = ["age", "g", "mp_per_game", "pts_per_game", "ts_percent"]
target = "breakout_next_year"

required = features + ["season", target, "player"]
missing = sorted(set(required) - set(df.columns))
if missing:
    raise ValueError(f"Missing columns: {missing}")

for col in features + [target]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[target].isna().any():
    raise ValueError("Breakout labels must not be missing")

train = df.loc[df["season"].between(2021, 2023)].copy()
val   = df.loc[df["season"].eq(2024)].copy()
test  = df.loc[df["season"].eq(2025)].copy()   # held out until Week 7

print("Train:", len(train), "  Validation:", len(val), "  Held-out test:", len(test))
print("Train label counts:\n", train[target].value_counts().to_string())
print("Validation label counts:\n", val[target].value_counts().to_string())

if train.empty or val.empty:
    raise ValueError("Training or validation seasons have no labeled observations")
if train[target].nunique() < 2:
    raise ValueError("Training data needs both breakout and non-breakout examples")

X_train = train[features]
y_train = train[target].astype(int)
X_val   = val[features]
y_val   = val[target].astype(int)

# ── Baseline ──────────────────────────────────────────────────────────────────
baseline = DummyClassifier(strategy="prior")
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_val)
baseline_prob = baseline.predict_proba(X_val)[:, 1]

print(f"\nTraining breakout frequency: {y_train.mean():.1%}")
print(f"Baseline predicted breakouts: {int(baseline_pred.sum())}")

# ── Logistic Regression ───────────────────────────────────────────────────────
logistic = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
)
logistic.fit(X_train, y_train)

logistic_pred = logistic.predict(X_val)
logistic_prob = logistic.predict_proba(X_val)[:, 1]

# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate(name, y_true, predicted, probabilities):
    ap = (
        average_precision_score(y_true, probabilities)
        if y_true.nunique() == 2 else float("nan")
    )
    return {
        "model": name,
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
        "average_precision": ap,
    }

results = pd.DataFrame([
    evaluate("Historical-frequency baseline", y_val, baseline_pred, baseline_prob),
    evaluate("Logistic Regression",           y_val, logistic_pred, logistic_prob),
])

print("\nValidation results:\n", results.to_string(index=False))
results.to_csv(OUT / "validation_metrics.csv", index=False)

val_preds = val[["player", "season", target]].copy()
val_preds["logistic_probability"] = logistic_prob
val_preds["logistic_prediction"]  = logistic_pred
val_preds["baseline_probability"] = baseline_prob
val_preds.to_csv(OUT / "validation_predictions.csv", index=False)

print("\nHighest Logistic Regression validation predictions:")
print(
    val_preds.sort_values("logistic_probability", ascending=False)
    .head(10)
    .to_string(index=False)
)
