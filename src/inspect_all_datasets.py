
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

for source in ["uci", "exais", "mendeley"]:
    folder = RAW / source

    print(f"\n{'=' * 60}")
    print(f"DATASET: {source.upper()}")
    print("=" * 60)

    if not folder.exists():
        print("Folder does not exist.")
        continue

    files = sorted(
        p for p in folder.rglob("*") if p.is_file()
    )

    if not files:
        print("No extracted files found.")
        continue

    for file in files:
        print(f"\nFile: {file.relative_to(ROOT)}")
        print(f"Size: {file.stat().st_size:,} bytes")

        if file.suffix.lower() not in [".csv", ".tsv", ".txt"]:
            if file.name != "SMSSpamCollection":
                continue

        try:
            if file.name == "SMSSpamCollection":
                df = pd.read_csv(
                    file,
                    sep="\t",
                    header=None,
                    names=["label", "message"],
                    encoding="latin-1",
                    nrows=5
                )
            else:
                df = pd.read_csv(
                    file,
                    sep=None,
                    engine="python",
                    encoding="utf-8-sig",
                    nrows=5,
                    on_bad_lines="skip"
                )

            print("Columns:", list(df.columns))
            print("Preview:")
            print(
                df.head(2).to_string(
                    index=False,
                    max_colwidth=30
                )
            )

        except Exception as e:
            print(f"Could not read file: {e}")

print("\nInspection complete.")
