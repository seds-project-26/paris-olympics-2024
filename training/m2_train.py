# Owner: M2 | Provides: training entrypoint for Model 2.
from data import get_data
from training.common import log_model, start_run
from training.features_m2 import build_features


def main() -> None:
    """Train Model 2 and log the artifact to W&B."""
    run = start_run(job_type="train-m2", config={"model": "m2"})
    try:
        X, y = build_features(get_data())
        # TODO(verify): M2 implements training, evaluation, and reference_stats calculation.
        raise NotImplementedError("M2: implement m2_train.py")
    finally:
        run.finish()


if __name__ == "__main__":
    main()
