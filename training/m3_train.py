# Owner: M3 | Provides: training entrypoint for Model 3.
from data import get_data
from training.common import log_model, start_run
from training.features_m3 import build_features


def main() -> None:
    """Train Model 3 and log the artifact to W&B."""
    run = start_run(job_type="train-m3", config={"model": "m3"})
    try:
        X, y = build_features(get_data())
        # TODO(verify): M3 implements training, evaluation, and reference_stats calculation.
        raise NotImplementedError("M3: implement m3_train.py")
    finally:
        run.finish()


if __name__ == "__main__":
    main()
