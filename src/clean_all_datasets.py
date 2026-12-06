
from pathlib import Path
import csv
import hashlib
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "data" / "processed"
OUTPUT.mkdir(parents=True, exist_ok=True)

def normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip().casefold()

def message_hash(text):
    return hashlib.sha256(
        normalize(text).encode("utf-8")
    ).hexdigest()

def load_uci():
    path = next((RAW / "uci").rglob("SMSSpamCollection"))
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="latin-1"
    )
    df["original_label"] = df["label"]
    df["source_file"] = path.name
    df["user_id"] = ""
    return df

def load_exais():
    records = []
    files = sorted((RAW / "exais").rglob("USER *.csv"))

    if not files:
        raise FileNotFoundError("ExAIS user CSV files not found")

    for path in files:
        with open(path, encoding="utf-8-sig",
                  errors="replace", newline="") as f:
            reader = csv.reader(f)

            for row in reader:
                # Fixed fields 0-6, message starts at field 7.
                if len(row) < 8:
                    continue

                label = row[6].strip().lower()
                if label not in ("ham", "spam"):
                    continue

                # Preserve message segments separated by commas.
                parts = list(row[7:])
                while parts and not parts[-1].strip():
                    parts.pop()

                message = ",".join(parts).strip()

                records.append({
                    "label": label,
                    "original_label": label,
                    "message": message,
                    "source_file": path.name,
                    "user_id": path.stem
                })

    return pd.DataFrame(records)

def load_mendeley():
    files = list((RAW / "mendeley").rglob("Dataset_5971.csv"))

    if not files:
        raise FileNotFoundError("Mendeley CSV not found")

    path = files[0]
    df = pd.read_csv(path, encoding="utf-8-sig")

    required = {"LABEL", "TEXT"}
    if not required.issubset(df.columns):
        raise ValueError("Unexpected Mendeley columns")

    result = pd.DataFrame({
        "label": df["LABEL"],
        "original_label": df["LABEL"],
        "message": df["TEXT"],
        "source_file": path.name,
        "user_id": ""
    })
    return result

def clean_dataset(df, source):
    original_count = len(df)

    df = df.copy()
    df = df.dropna(subset=["label", "message"])

    df["label"] = (
        df["label"].astype(str).str.strip().str.lower()
    )
    df["original_label"] = (
        df["original_label"]
        .astype(str).str.strip().str.lower()
    )
    df["message"] = df["message"].astype(str).str.strip()

    valid_labels = {"ham", "spam", "smishing"}
    unknown = set(df["label"]) - valid_labels

    if unknown:
        raise ValueError(
            f"{source}: Unexpected labels: {unknown}"
        )

    df = df[df["message"].ne("")].copy()

    df["target"] = df["label"].map({
        "ham": 0,
        "spam": 1,
        "smishing": 1
    })

    df["source"] = source
    df["message_hash"] = df["message"].map(message_hash)

    # Conflicting labels require manual review.
    conflicts = (
        df.groupby("message_hash")["target"].nunique()
    )
    conflicting_hashes = set(
        conflicts[conflicts > 1].index
    )

    conflict_count = df[
        df["message_hash"].isin(conflicting_hashes)
    ].shape[0]

    # Exclude conflicts instead of choosing a label.
    df = df[
        ~df["message_hash"].isin(conflicting_hashes)
    ].copy()

    before_duplicates = len(df)
    df = df.drop_duplicates(
        subset=["message_hash"], keep="first"
    )
    duplicates_removed = before_duplicates - len(df)

    columns = [
        "source", "source_file", "user_id",
        "message", "label", "original_label",
        "target", "message_hash"
    ]
    df = df[columns]

    output_path = OUTPUT / f"{source}_clean.csv"
    df.to_csv(output_path, index=False)

    return df, {
        "source": source,
        "original_records": original_count,
        "conflicting_records": conflict_count,
        "duplicates_removed": duplicates_removed,
        "cleaned_records": len(df),
        "ham": int((df["target"] == 0).sum()),
        "spam_smishing": int((df["target"] == 1).sum())
    }

def main():
    datasets = {
        "uci": load_uci(),
        "exais": load_exais(),
        "mendeley": load_mendeley()
    }

    cleaned = []
    reports = []

    for source, raw_df in datasets.items():
        df, report = clean_dataset(raw_df, source)
        cleaned.append(df)
        reports.append(report)

    summary = pd.DataFrame(reports)
    summary.to_csv(
        OUTPUT / "data_quality_report.csv",
        index=False
    )

    combined = pd.concat(cleaned, ignore_index=True)

    # Audit overlap across sources, without dropping records.
    overlap = combined.groupby(
        "message_hash"
    )["source"].nunique()

    overlapping_hashes = set(
        overlap[overlap > 1].index
    )

    overlap_count = len(overlapping_hashes)

    cross_conflicts = (
        combined.groupby("message_hash")["target"]
        .nunique()
    )
    cross_conflict_count = int(
        (cross_conflicts > 1).sum()
    )

    print("\n=== DATA QUALITY REPORT ===")
    print(summary.to_string(index=False))

    print("\nCross-source overlapping messages:",
          overlap_count)
    print("Cross-source conflicting message hashes:",
          cross_conflict_count)

    print("\nCleaning completed.")
    print("Output folder:", OUTPUT)

if __name__ == "__main__":
    main()
