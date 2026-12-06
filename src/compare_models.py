
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "processed" / "splits"
RESULTS = ROOT / "results" / "model_comparison"
RESULTS.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(SPLITS / "uci_train.csv")
test = pd.read_csv(SPLITS / "uci_test.csv")

assert not (
    set(train["message_hash"]) &
    set(test["message_hash"])
), "Data leakage detected!"

X_train = train["message"].fillna("")
y_train = train["target"].astype(int)
X_test = test["message"].fillna("")
y_test = test["target"].astype(int)

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),
    "Linear SVM": LinearSVC(
        random_state=42
    )
}

results = []

for name, classifier in models.items():
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),
        ("classifier", classifier)
    ])

    print(f"\nTraining {name}...")
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    row = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        )
    }

    results.append(row)

    matrix = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    print(f"Confusion matrix:\n{matrix}")
    print(f"F1 score: {row['F1']:.4f}")

results_df = pd.DataFrame(results)

print("\n=== MODEL COMPARISON ===")
print(results_df.to_string(index=False))

results_df.to_csv(
    RESULTS / "uci_model_comparison.csv",
    index=False
)

# Save a chart comparing all four metrics
ax = results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1"]
].plot(kind="bar", figsize=(10, 6))

ax.set_title("UCI SMS Spam Detection: Model Comparison")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(
    RESULTS / "uci_model_comparison.png",
    dpi=160
)
plt.close()

print("\nSaved results to:", RESULTS)
