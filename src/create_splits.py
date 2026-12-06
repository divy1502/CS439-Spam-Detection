
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
SPLITS = DATA / "splits"

SPLITS.mkdir(parents=True, exist_ok=True)

sources = ["uci", "exais", "mendeley"]

frames = []

for source in sources:
    path = DATA / f"{source}_clean.csv"

    df = pd.read_csv(path)
    df["source"] = source

    frames.append(df)

combined = pd.concat(frames, ignore_index=True)

# Verify that a message hash never has
# conflicting binary labels.
conflicts = (
    combined.groupby("message_hash")["target"]
    .nunique()
)

if (conflicts > 1).any():
    raise ValueError(
        "Conflicting labels found. Review data first."
    )

# Assign each unique message hash one label.
unique = combined.drop_duplicates(
    subset=["message_hash"]
).copy()

# Split unique hashes, not individual rows.
train_hashes, test_hashes = train_test_split(
    unique["message_hash"],
    test_size=0.20,
    random_state=42,
    stratify=unique["target"]
)

train_hashes = set(train_hashes)
test_hashes = set(test_hashes)

assert not train_hashes.intersection(test_hashes)

combined["split"] = combined["message_hash"].map(
    lambda h: "train" if h in train_hashes else "test"
)

print("\n=== LEAKAGE-SAFE DATA SPLITS ===")

for source in sources:
    subset = combined[combined["source"] == source]

    train = subset[subset["split"] == "train"].copy()
    test = subset[subset["split"] == "test"].copy()

    train.to_csv(
        SPLITS / f"{source}_train.csv",
        index=False
    )

    test.to_csv(
        SPLITS / f"{source}_test.csv",
        index=False
    )

    print(f"\n{source.upper()}")
    print("Training messages:", len(train))
    print("Testing messages:", len(test))
    print(
        "Training spam rate:",
        round(train["target"].mean() * 100, 2), "%"
    )
    print(
        "Testing spam rate:",
        round(test["target"].mean() * 100, 2), "%"
    )

# Verify global train/test isolation.
all_train = combined[combined["split"] == "train"]
all_test = combined[combined["split"] == "test"]

overlap = set(all_train["message_hash"]) & set(
    all_test["message_hash"]
)

print("\n=== FINAL VERIFICATION ===")
print("Hashes shared by train and test:", len(overlap))

assert len(overlap) == 0

print("Exact normalized duplicate leakage prevented!")
