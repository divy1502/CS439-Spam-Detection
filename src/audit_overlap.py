
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

sources = ["uci", "exais", "mendeley"]

datasets = {}

for source in sources:
    path = DATA / f"{source}_clean.csv"
    df = pd.read_csv(path)
    datasets[source] = df

print("\n=== DATASET OVERLAP AUDIT ===")

for source in sources:
    df = datasets[source]

    print(f"\n{source.upper()}")
    print("Records:", len(df))
    print("Ham:", (df["target"] == 0).sum())
    print("Spam/smishing:", (df["target"] == 1).sum())

print("\n=== PAIRWISE OVERLAP ===")

for i, source_a in enumerate(sources):
    for source_b in sources[i + 1:]:
        hashes_a = set(datasets[source_a]["message_hash"])
        hashes_b = set(datasets[source_b]["message_hash"])

        shared = hashes_a.intersection(hashes_b)

        print(
            f"{source_a} <-> {source_b}: "
            f"{len(shared)} shared messages"
        )

print("\n=== UNIQUE MESSAGE HASHES ===")

all_hashes = set()

for source in sources:
    all_hashes.update(
        datasets[source]["message_hash"]
    )

print("Total records:",
      sum(len(df) for df in datasets.values()))

print("Globally unique messages:", len(all_hashes))

print("\n=== CROSS-SOURCE LABEL CONFLICTS ===")

combined = pd.concat(datasets.values(), ignore_index=True)

conflicts = (
    combined.groupby("message_hash")["target"]
    .nunique()
)

print(
    "Hashes with conflicting target labels:",
    (conflicts > 1).sum()
)

print("\nAudit completed.")
