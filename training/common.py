# Owner: M2 | Provides: start_run(job_type, config) and log_model(run, key, local_dir, metrics, reference_stats).
"""Shared W&B training and model-registry helpers.

Launching a hyperparameter sweep (no custom sweep framework needed):
    sweep_cfg = {
        "method": "bayes",
        "metric": {"name": "val_score", "goal": "maximize"},
        "parameters": {"lr": {"values": [0.01, 0.05, 0.1]}},
    }
    sweep_id = wandb.sweep(sweep_cfg, entity=WANDB_ENTITY, project=WANDB_PROJECT)
    wandb.agent(sweep_id, function=train_one_run, count=10)
"""
from pathlib import Path
from typing import Any

import wandb

from config import (
    DATASET_ALIAS,
    DATASET_ARTIFACT,
    MODEL_ALIAS,
    MODEL_ARTIFACTS,
    MODEL_REGISTRY_TARGETS,
    require_wandb_env,
)


def start_run(job_type: str, config: dict[str, Any] | None = None):
    """Initialize a W&B run under the team entity and record dataset lineage."""
    entity, project = require_wandb_env()
    run = wandb.init(
        entity=entity,
        project=project,
        job_type=job_type,
        config=config or {},
    )
    run.use_artifact(f"{DATASET_ARTIFACT}:{DATASET_ALIAS}")
    return run


def log_model(
    run,
    key: str,
    local_dir: str | Path,
    metrics: dict[str, Any],
    reference_stats: dict[str, Any],
) -> None:
    """Log a trained model directory as a W&B Artifact and link it to the Model Registry.

    Requires the target registry and collection to already exist in the W&B UI
    (created manually by M1) and the run to belong to the team entity.
    """
    artifact = wandb.Artifact(
        name=MODEL_ARTIFACTS[key],
        type="model",
        metadata={**metrics, "reference_stats": reference_stats},
    )
    artifact.add_dir(str(local_dir))
    logged = run.log_artifact(artifact, aliases=[MODEL_ALIAS])
    # TODO(verify): test run.link_artifact(logged, ...) with live W&B registry/collection created by M1.
    run.link_artifact(artifact=logged, target_path=MODEL_REGISTRY_TARGETS[key])
