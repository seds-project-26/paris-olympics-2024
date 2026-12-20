# Owner: M1 | Run once to upload the local Kaggle dataset folder as a W&B dataset artifact.
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import wandb

from config import DATASET_ARTIFACT, DATASET_ARTIFACT_TYPE, require_wandb_env


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload local Paris 2024 dataset folder to W&B.")
    parser.add_argument("local_dataset_dir", type=Path, help="Path to local Kaggle dataset directory.")
    args = parser.parse_args()

    if not args.local_dataset_dir.is_dir():
        raise SystemExit(f"Dataset directory not found: {args.local_dataset_dir}")

    entity, project = require_wandb_env()
    # Run must belong to the team entity (personal-entity artifacts cannot link to org registry).
    run = wandb.init(entity=entity, project=project, job_type="upload-dataset")
    try:
        artifact = wandb.Artifact(DATASET_ARTIFACT, type=DATASET_ARTIFACT_TYPE)
        artifact.add_dir(str(args.local_dataset_dir))
        run.log_artifact(artifact)
    finally:
        run.finish()


if __name__ == "__main__":
    main()
