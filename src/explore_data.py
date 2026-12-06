
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "uci_clean.csv"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

if not DATA.exists():
    raise FileNotFoundError(
        "uci_clean.csv not found. Run prepare_data.py first."
    )

df = pd.read_csv(DATA)

# Chart 1: Spam vs legitimate messages
counts = df["label"].value_counts().reindex(
    ["ham", "spam"], fill_value=0
)

plt.figure(figsize=(7, 5))
counts.plot(kind="bar")
plt.title("UCI SMS: Ham vs Spam Distribution")
plt.xlabel("Message Category")
plt.ylabel("Number of Messages")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(RESULTS / "class_distribution.png")
plt.close()

# Chart 2: Message length by category
plt.figure(figsize=(8, 5))

for label in ["ham", "spam"]:
    subset = df.loc[df["label"] == label, "message_length"]
    plt.hist(
        subset,
        bins=40,
        alpha=0.6,
        label=label
    )

plt.title("SMS Message Length Distribution")
plt.xlabel("Message Length (Characters)")
plt.ylabel("Number of Messages")
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS / "message_length.png")
plt.close()

# Chart 3: Average word count
average_words = (
    df.groupby("label")["word_count"]
    .mean()
    .reindex(["ham", "spam"])
)

plt.figure(figsize=(7, 5))
average_words.plot(kind="bar")
plt.title("Average Word Count by Category")
plt.xlabel("Message Category")
plt.ylabel("Average Number of Words")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(RESULTS / "average_word_count.png")
plt.close()

print("\n=== EXPLORATORY DATA ANALYSIS ===")
print("Total messages:", len(df))
print("\nClass distribution:")
print(counts)
print("\nAverage word count:")
print(average_words)
print("\nSaved 3 charts in the results folder.")
