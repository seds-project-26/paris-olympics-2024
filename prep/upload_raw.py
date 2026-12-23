"""Upload the raw CSVs in data/ to W&B as the `dataset` artifact (first upload is v0).

Usage: python upload_raw.py
"""
import sys
from pathlib import Path

import wandb

DATA = Path(__file__).resolve().parent / "data"
TEAM = PROJECT = "seds-project-26"


def main():
    if not (DATA / "athletes.csv").is_file() or not (DATA / "results").is_dir():
        sys.exit(f"Put athletes.csv, the other CSVs and results/ in {DATA}")

    with wandb.init(entity=TEAM, project=PROJECT, job_type="upload") as run:
        artifact = wandb.Artifact("dataset", type="dataset",
                                  description="Raw Paris 2024 Olympics CSVs from Kaggle")
        artifact.add_dir(str(DATA))  # includes results/
        logged = run.log_artifact(artifact)
        logged.wait()
        print(f"Saved dataset:{logged.version}")


if __name__ == "__main__":
    main()
