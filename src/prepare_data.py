
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "data" / "processed"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Find the UCI SMS message file
files = [
    p for p in (RAW / "uci").rglob("*")
    if p.is_file() and p.name == "SMSSpamCollection"
]

if not files:
    raise FileNotFoundError(
        "SMSSpamCollection not found. Check data/raw/uci."
    )

# Load the original tab-separated dataset
df = pd.read_csv(
    files[0],
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="latin-1"
)

print("\n=== ORIGINAL DATASET ===")
print("Total messages:", len(df))
print("\nClass distribution:")
print(df["label"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

# Clean data without changing message content
df = df.dropna(subset=["label", "message"]).copy()
df["label"] = df["label"].str.strip().str.lower()
df["message"] = df["message"].str.strip()

df = df[
    df["label"].isin(["ham", "spam"])
    & df["message"].ne("")
].copy()

# Detect exact duplicates
duplicates = df.duplicated(subset=["message"]).sum()
print("\nDuplicate messages:", duplicates)

# Remove exact duplicates
df = df.drop_duplicates(subset=["message"])

# Convert labels into numerical values
df["target"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Basic exploratory analysis
df["message_length"] = df["message"].str.len()
df["word_count"] = df["message"].str.split().str.len()

print("\n=== CLEANED DATASET ===")
print("Total messages:", len(df))
print("\nClass distribution:")
print(df["label"].value_counts())

print("\nAverage message length:")
print(df.groupby("label")["message_length"].mean())

# Save cleaned dataset locally
output_file = OUTPUT / "uci_clean.csv"
df.to_csv(output_file, index=False)

print("\nSaved cleaned dataset to:", output_file)
