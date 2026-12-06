
from pathlib import Path
import pandas as pd
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data" / "raw" / "mendeley" / "extracted"

if not FOLDER.exists():
    raise FileNotFoundError(
        "Extract the Mendeley ZIP first."
    )

files = sorted(
    p for p in FOLDER.rglob("*")
    if p.is_file()
)

for file in files:
    print("\nFile:", file.name)
    print("Size:", file.stat().st_size, "bytes")

    if file.suffix.lower() == ".zip":
        with zipfile.ZipFile(file) as z:
            print("ZIP contents:", z.namelist()[:20])

    elif file.suffix.lower() in [".csv", ".tsv"]:
        try:
            df = pd.read_csv(
                file,
                sep=None,
                engine="python",
                nrows=10,
                encoding="utf-8-sig"
            )
            print("Columns:", list(df.columns))
            print("Detected columns:", len(df.columns))
        except Exception as e:
            print("Read error:", e)

print("\nMendeley inspection finished.")
