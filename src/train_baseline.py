
from pathlib import Path
import json

import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "processed" / "splits"
RESULTS = ROOT / "results" / "baseline"
RESULTS.mkdir(parents=True, exist_ok=True)

# Load previously created training/test partitions
train = pd.read_csv(SPLITS / "uci_train.csv")
test = pd.read_csv(SPLITS / "uci_test.csv")

# Verify the exact message hashes do not overlap
shared = set(train["message_hash"]) & set(test["message_hash"])
assert not shared, "Data leakage detected!"

X_train = train["message"].fillna("")
y_train = train["target"].astype(int)

X_test = test["message"].fillna("")
y_test = test["target"].astype(int)

# TF-IDF converts text into numerical features.
# Naive Bayes learns patterns associated with each label.
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )),
    ("classifier", MultinomialNB())
])

print("\nTraining Multinomial Naive Bayes...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

metrics = {
    "model": "Multinomial Naive Bayes",
    "train_source": "uci",
    "test_source": "uci",
    "train_records": len(train),
    "test_records": len(test),
    "accuracy": float(accuracy_score(y_test, predictions)),
    "precision": float(precision_score(
        y_test, predictions, zero_division=0
    )),
    "recall": float(recall_score(
        y_test, predictions, zero_division=0
    )),
    "f1": float(f1_score(
        y_test, predictions, zero_division=0
    )),
    "confusion_matrix": confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).tolist()
}

print("\n=== UCI BASELINE RESULTS ===")
print(classification_report(
    y_test, predictions,
    target_names=["ham", "spam"],
    zero_division=0
))

for name in ["accuracy", "precision", "recall", "f1"]:
    print(f"{name.capitalize()}: {metrics[name]:.4f}")

print("\nConfusion matrix:")
print(metrics["confusion_matrix"])

with open(
    RESULTS / "uci_naive_bayes_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=2)

print("\nSaved results to:", RESULTS)
