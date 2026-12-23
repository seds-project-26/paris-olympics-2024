"""Run both preprocessing scripts: reads data/ and writes prepped/.

Usage: python run_all.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE / "prepped"

if not (DATA / "athletes.csv").is_file() or not (DATA / "results").is_dir():
    sys.exit(f"Put athletes.csv, the other CSVs and results/ in {DATA}")

common = ["--data", str(DATA), "--out", str(OUT)]
for script, extra in [("prep_matches.py", []),
                      ("prep_athletes.py", ["--brands", str(HERE / "brands.csv")])]:
    subprocess.run([sys.executable, str(HERE / script), *common, *extra], check=True)

print(f"Done. Files saved in {OUT}")
