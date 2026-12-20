# Owner: M1 | Provides: training entrypoint for Model 1.
from data import get_data
from training.common import log_model, start_run
from training.features_m1 import build_features


def main() -> None:
    """Train Model 1 and log the artifact to W&B."""
    run = start_run(job_type="train-m1", config={"model": "m1"})
    try:
        X, y = build_features(get_data())
        # TODO(verify): M1 implements training, evaluation, and reference_stats calculation.
        raise NotImplementedError("M1: implement m1_train.py")
    finally:
        run.finish()


if __name__ == "__main__":
    main()
