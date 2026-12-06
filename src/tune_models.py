
from pathlib import Path
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold
)

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "processed" / "splits"
RESULTS = ROOT / "results" / "tuning"
RESULTS.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(SPLITS / "uci_train.csv")
test = pd.read_csv(SPLITS / "uci_test.csv")

assert not (
    set(train["message_hash"]) &
    set(test["message_hash"])
), "Train/test leakage detected!"

X = train["message"].fillna("")
y = train["target"].astype(int)
groups = train["message_hash"]

models = {
    "Naive Bayes": (
        MultinomialNB(),
        {"classifier__alpha": [0.01, 0.1, 1, 10]}
    ),
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, random_state=42),
        {"classifier__C": [0.01, 0.1, 1, 10, 100]}
    ),
    "Linear SVM": (
        LinearSVC(random_state=42, max_iter=5000),
        {"classifier__C": [0.01, 0.1, 1, 10, 100]}
    )
}

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

summary = []
details = []

for name, (classifier, params) in models.items():
    print(f"\nTuning {name}...")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),
        ("classifier", classifier)
    ])

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=params,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True
    )

    search.fit(X, y, groups=groups)

    print("Best parameters:", search.best_params_)
    print("Best CV F1:", round(search.best_score_, 4))

    summary.append({
        "Model": name,
        "Best Parameters": str(search.best_params_),
        "Cross Validation F1": search.best_score_
    })

    cv_results = pd.DataFrame(search.cv_results_)
    cv_results["Model"] = name
    details.append(cv_results)

pd.DataFrame(summary).to_csv(
    RESULTS / "tuning_summary.csv",
    index=False
)

pd.concat(details, ignore_index=True).to_csv(
    RESULTS / "all_cv_results.csv",
    index=False
)

print("\n=== FINAL TUNING SUMMARY ===")
print(pd.DataFrame(summary).to_string(index=False))
print("\nSaved results to:", RESULTS)
