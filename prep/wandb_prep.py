"""Fetch dataset:v0 from W&B, clean and preprocess it, push the result as a new version.

Usage: python wandb_prep.py
"""
import argparse
import subprocess
import sys
from pathlib import Path

import wandb

HERE = Path(__file__).resolve().parent
OUT = HERE / "prepped"


def find_data_dir(root):
    """The folder that holds athletes.csv and results/, however v0 was uploaded."""
    for path in Path(root).rglob("athletes.csv"):
        if (path.parent / "results").is_dir():
            return path.parent
    sys.exit(f"No folder with athletes.csv and results/ found in {root}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", default="seds-project-26")
    p.add_argument("--entity", default="seds-project-26")
    p.add_argument("--name", default="dataset", help="artifact name")
    args = p.parse_args()

    with wandb.init(project=args.project, entity=args.entity,
                    job_type="preprocessing") as run:
        raw = run.use_artifact(f"{args.name}:v0")
        data_dir = find_data_dir(raw.download(root=str(HERE / "raw_v0")))

        common = ["--data", str(data_dir), "--out", str(OUT)]
        for script, extra in [("prep_matches.py", []),
                              ("prep_athletes.py", ["--brands", str(HERE / "brands.csv")])]:
            subprocess.run([sys.executable, str(HERE / script), *common, *extra], check=True)

        new = wandb.Artifact(args.name, type=raw.type,
                             description=f"Cleaned and preprocessed from {args.name}:v0")
        new.add_dir(str(OUT))
        logged = run.log_artifact(new)
        logged.wait()
        print(f"Saved {args.name}:{logged.version}")


if __name__ == "__main__":
    main()
