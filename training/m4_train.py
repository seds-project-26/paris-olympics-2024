# Owner: M4 | Provides: training entrypoint for Model 4.
from data import get_data
from training.common import log_model, start_run
from training.features_m4 import build_features


def main() -> None:
    """Train Model 4 and log the artifact to W&B."""
    run = start_run(job_type="train-m4", config={"model": "m4"})
    try:
        X, y = build_features(get_data())
        # TODO(verify): M4 implements training, evaluation, and reference_stats calculation.
        raise NotImplementedError("M4: implement m4_train.py")
    finally:
        run.finish()


if __name__ == "__main__":
    main()
