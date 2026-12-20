# Shared configuration constants and W&B environment variable names (no secrets).
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ARTIFACTS_DIR = Path("artifacts")
DATASET_DIR = ARTIFACTS_DIR / "dataset"
MODELS_DIR = ARTIFACTS_DIR / "models"
ASSETS_DIR = Path("assets")

# Read from environment with no default (must be set in .env or Render env vars).
WANDB_ENTITY = os.environ.get("WANDB_ENTITY")
WANDB_PROJECT = os.environ.get("WANDB_PROJECT")

DATASET_ARTIFACT = "paris2024-raw"
DATASET_ARTIFACT_TYPE = "dataset"
DATASET_ALIAS = "latest"
MODEL_ALIAS = "production"

# Note: model artifact names will be renamed after ideas are chosen.
MODEL_ARTIFACTS = {
    "m1": "m1-model",
    "m2": "m2-model",
    "m3": "m3-model",
    "m4": "m4-model",
}

# Format verified in W&B docs: wandb-registry-{REGISTRY_NAME}/{COLLECTION_NAME}
# TODO(verify): M1 creates registry and collections in the W&B UI and replaces placeholders below.
MODEL_REGISTRY_TARGETS = {
    "m1": "wandb-registry-<REGISTRY_NAME>/<COLLECTION_M1>",
    "m2": "wandb-registry-<REGISTRY_NAME>/<COLLECTION_M2>",
    "m3": "wandb-registry-<REGISTRY_NAME>/<COLLECTION_M3>",
    "m4": "wandb-registry-<REGISTRY_NAME>/<COLLECTION_M4>",
}


def require_wandb_env() -> tuple[str, str]:
    """Return (entity, project) or raise if W&B environment variables are unset."""
    if not WANDB_ENTITY or not WANDB_PROJECT:
        raise RuntimeError(
            "WANDB_ENTITY and WANDB_PROJECT must be set in the environment (see .env.example)."
        )
    return WANDB_ENTITY, WANDB_PROJECT
