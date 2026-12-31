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

DATASET_ARTIFACT = "dataset"
DATASET_ARTIFACT_TYPE = "dataset"
DATASET_ALIAS = "latest"
MODEL_ALIAS = "production"

MODEL_ARTIFACTS = {
    "m1": "m1-model",
    "m2": "m2-model",
}

# Format verified in W&B docs: wandb-registry-{REGISTRY_NAME}/{COLLECTION_NAME}
MODEL_REGISTRY_TARGETS = {
    "m1": "wandb-registry-model/paris2024-match-winner",
    "m2": "wandb-registry-model/paris2024-athlete-segmentation",
}


def require_wandb_env() -> tuple[str, str]:
    """Return (entity, project) or raise if W&B environment variables are unset."""
    if not WANDB_ENTITY or not WANDB_PROJECT:
        raise RuntimeError(
            "WANDB_ENTITY and WANDB_PROJECT must be set in the environment (see .env.example)."
        )
    return WANDB_ENTITY, WANDB_PROJECT
