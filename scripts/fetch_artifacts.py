# Owner: M1 | Downloads dataset + production model artifacts into ./artifacts (Render build & local cache).
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import wandb

from config import (
    DATASET_ALIAS,
    DATASET_ARTIFACT,
    DATASET_DIR,
    MODEL_ALIAS,
    MODEL_ARTIFACTS,
    MODELS_DIR,
    require_wandb_env,
)


def _is_populated(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch dataset and model artifacts from W&B.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached locally.")
    parser.add_argument("--dataset-alias", default=DATASET_ALIAS, help="Alias of the dataset artifact to fetch.")
    args = parser.parse_args()

    entity, project = require_wandb_env()
    if not os.environ.get("WANDB_API_KEY"):
        raise SystemExit("WANDB_API_KEY must be set in the environment to fetch W&B artifacts.")

    api = wandb.Api()

    if args.force or not _is_populated(DATASET_DIR):
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        ds_ref = f"{entity}/{project}/{DATASET_ARTIFACT}:{args.dataset_alias}"
        print(f"Fetching dataset {ds_ref} -> {DATASET_DIR}")
        api.artifact(ds_ref).download(root=str(DATASET_DIR))
    else:
        print(f"Skipping dataset (already cached at {DATASET_DIR})")

    for key, artifact_name in MODEL_ARTIFACTS.items():
        target_dir = MODELS_DIR / key
        if not args.force and _is_populated(target_dir):
            print(f"Skipping model {key} (already cached at {target_dir})")
            continue

        model_ref = f"{entity}/{project}/{artifact_name}:{MODEL_ALIAS}"
        try:
            artifact = api.artifact(model_ref)
            target_dir.mkdir(parents=True, exist_ok=True)
            print(f"Fetching model {model_ref} -> {target_dir}")
            artifact.download(root=str(target_dir))
        except Exception as exc:
            print(f"WARNING: could not fetch {model_ref} (not trained yet?): {exc}")


if __name__ == "__main__":
    main()
