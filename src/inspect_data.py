
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

for source in ["uci", "exais", "mendeley"]:
    folder = RAW / source

    print(f"\n{'=' * 50}")
    print(f"DATASET: {source.upper()}")
    print("=" * 50)

    if not folder.exists():
        print("Folder not found")
        continue

    files = sorted(p for p in folder.rglob("*") if p.is_file())

    if not files:
        print("No files found")
        continue

    for file in files:
        print(f"File: {file.relative_to(ROOT)}")
        print(f"Size: {file.stat().st_size:,} bytes")
