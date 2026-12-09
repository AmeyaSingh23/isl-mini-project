"""Inventory the unzipped ISL-CSLTR corpus: structure, video count,
label files. Prints everything needed to build sentences.csv/manifest.csv."""

import csv
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/unzipped")
print(f"root: {root}")

files = [p for p in root.rglob("*") if p.is_file()]
print(f"total files: {len(files)}")
exts = Counter(p.suffix.lower() for p in files)
print("extensions:", dict(exts.most_common()))

videos = [p for p in files if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}]
print(f"videos: {len(videos)}")
if videos:
    print("sample video paths:")
    for v in sorted(videos)[:10]:
        print("  ", v.relative_to(root))
    parents = Counter(str(v.parent.relative_to(root)) for v in videos)
    print(f"distinct video parent folders: {len(parents)}")
    for folder, n in parents.most_common(15):
        print(f"  {folder}: {n}")

for csv_path in sorted(p for p in files if p.suffix.lower() == ".csv"):
    print(f"\nCSV: {csv_path.relative_to(root)}")
    try:
        rows = list(csv.reader(open(csv_path, newline="", encoding="utf-8", errors="replace")))
        print(f"  rows: {len(rows)}")
        for r in rows[:6]:
            print("  ", r)
    except Exception as e:
        print("  read failed:", e)

for txt in sorted(p for p in files if p.suffix.lower() in {".txt", ".md"}):
    print(f"\nTXT: {txt.relative_to(root)}")
    try:
        print("  ", txt.read_text(encoding="utf-8", errors="replace")[:500].replace("\n", "\n   "))
    except Exception as e:
        print("  read failed:", e)
