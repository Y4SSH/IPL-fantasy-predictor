"""Safe script to move raw CSVs from 'csv data/' to 'data_raw/'.

Run from the repository root or call directly with Python.
"""
import os
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC = os.path.join(ROOT, 'csv data')
DST = os.path.join(ROOT, 'data_raw')

if not os.path.isdir(SRC):
    print(f"Source folder not found: {SRC}")
    sys.exit(0)

os.makedirs(DST, exist_ok=True)

moved = 0
skipped = 0
for name in os.listdir(SRC):
    src_path = os.path.join(SRC, name)
    dst_path = os.path.join(DST, name)
    if os.path.exists(dst_path):
        skipped += 1
        continue
    try:
        shutil.move(src_path, dst_path)
        moved += 1
    except Exception as e:
        print(f"Failed to move {name}: {e}")
        skipped += 1

print(f"Moved {moved} files, skipped {skipped} (already present or errors).")
