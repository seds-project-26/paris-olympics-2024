# Owner: M2 | Provides: training, W&B sweep and registration CLI for Model 2.
"""K-Means athlete segmentation.

    python -m training.m2_train --mode base --k 6
    python -m training.m2_train --mode local
    python -m training.m2_train --mode sweep
    python -m training.m2_train --mode register
"""
import argparse
import json
import shutil
from pathlib import Path

import joblib
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

from config import MODEL_REGISTRY_TARGETS, MODELS_DIR, require_wandb_env
from training.features_m2 import SEARCH_DIRS, build_matrix, load_profiles

SEED = 42
MIN_SHARE, MAX_SHARE = 0.05, 0.50
CONFIG_PATH = Path(__file__).resolve().parent / "m2_config.json"
DEFAULT_PARAMS = {"k": 6, "init": "k-means++", "n_init": 10}
SWEEP_CONFIG = {
    "name": "m2-athlete-kmeans",
    "method": "grid",
    "metric": {"name": "score", "goal": "maximize"},
    "parameters": {
        "k": {"values": [3, 4, 5, 6, 7, 8, 9, 10]},
        "init": {"values": ["k-means++", "random"]},
        "n_init": {"values": [10, 30]},
    },
}


def fit_kmeans(X, k: int, init: str = "k-means++", n_init: int = 10):
    return KMeans(n_clusters=k, init=init, n_init=n_init, random_state=SEED).fit(X)


def evaluate(X, model) -> dict:
    """score is the silhouette, or -1 when a cluster is too small or too large."""
    shares = [(model.labels_ == c).mean() for c in range(model.n_clusters)]
    sil = silhouette_score(X, model.labels_, sample_size=3000, random_state=SEED)
    valid = min(shares) >= MIN_SHARE and max(shares) <= MAX_SHARE
    return {
        "score": float(sil) if valid else -1.0,
        "silhouette": float(sil),
        "davies_bouldin": float(davies_bouldin_score(X, model.labels_)),
        "inertia": float(model.inertia_),
        "smallest_share": float(min(shares)),
        "largest_share": float(max(shares)),
    }


def describe(profiles, labels) -> None:
    for c in sorted(set(labels)):
        g = profiles[labels == c]
        families = g["sport_family"].value_counts(normalize=True).head(3)
        print(f"\nCluster {c}: {len(g):,} athletes ({len(g) / len(profiles):.1%})")
        print(f"  age {g['age'].mean():.1f} | events {g['n_events'].mean():.2f} | "
              f"medallists {(g['medal_points'] > 0).mean():.0%} | "
              f"finalists {g['reached_final'].mean():.0%}")
        print("  sports: " + ", ".join(f"{n} {v:.0%}" for n, v in families.items()))


def run_base(args) -> None:
    profiles = load_profiles()
    X, _ = build_matrix(profiles)
    model = fit_kmeans(X, args.k)
    print({k: round(v, 3) for k, v in evaluate(X, model).items()})
    describe(profiles, model.labels_)


def run_sweep(args) -> None:
    import wandb

    entity, project = require_wandb_env()
    X, _ = build_matrix(load_profiles())

    def trial() -> None:
        run = wandb.init(job_type="sweep-m2")
        try:
            cfg = run.config
            run.log(evaluate(X, fit_kmeans(X, cfg["k"], cfg["init"], cfg["n_init"])))
        finally:
            run.finish()

    sweep_id = wandb.sweep(SWEEP_CONFIG, entity=entity, project=project)
    wandb.agent(sweep_id, function=trial)
    best = wandb.Api().sweep(f"{entity}/{project}/{sweep_id}").best_run()
    params = {k: best.config[k] for k in SWEEP_CONFIG["parameters"]}
    if best.summary.get("score", -1) < 0:
        raise SystemExit("No run met the cluster size limits; nothing saved.")
    CONFIG_PATH.write_text(json.dumps({"sweep_id": sweep_id, "best_params": params}, indent=2) + "\n")
    print(f"Best: {params} (score={best.summary.get('score'):.3f}), saved to {CONFIG_PATH}")


def save_bundle(folder: Path, profiles, X, scaler, model, params) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "kmeans.joblib")
    joblib.dump(scaler, folder / "scaler.joblib")
    profiles.assign(cluster=model.labels_).to_csv(folder / "athlete_clusters.csv", index=False)
    meta = {"params": params, "feature_columns": list(X.columns)}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    brands = next((d / "brands_encoded.csv" for d in SEARCH_DIRS
                   if (d / "brands_encoded.csv").exists()), None)
    if brands is None:
        raise FileNotFoundError("brands_encoded.csv not found; run prep/prep_athletes.py")
    shutil.copy(brands, folder / "brands_encoded.csv")


def run_local(args) -> None:
    """Save the model for the app without W&B."""
    params = (json.loads(CONFIG_PATH.read_text())["best_params"]
              if CONFIG_PATH.exists() else DEFAULT_PARAMS)
    profiles = load_profiles()
    X, scaler = build_matrix(profiles)
    save_bundle(MODELS_DIR / "m2", profiles, X, scaler, fit_kmeans(X, **params), params)
    print(f"Saved to {MODELS_DIR / 'm2'}")


def run_register(args) -> None:
    from training.common import log_model, start_run

    if "<" in MODEL_REGISTRY_TARGETS["m2"]:
        raise SystemExit("config.py still has a placeholder registry target for m2: ask M1.")
    if not CONFIG_PATH.exists():
        raise SystemExit("Run --mode sweep first.")
    params = json.loads(CONFIG_PATH.read_text())["best_params"]

    profiles = load_profiles()
    X, scaler = build_matrix(profiles)
    model = fit_kmeans(X, **params)
    metrics = evaluate(X, model)
    run = start_run(job_type="train-m2", config={"model": "m2", **params})
    try:
        run.log(metrics)
        save_bundle(MODELS_DIR / "m2", profiles, X, scaler, model, params)
        reference = {
            "cluster_share": {str(c): float((model.labels_ == c).mean())
                              for c in range(model.n_clusters)},
            "age_mean": float(profiles["age"].mean()),
        }
        log_model(run, "m2", MODELS_DIR / "m2", metrics=metrics, reference_stats=reference)
        print("Registered in the W&B Model Registry.")
    finally:
        run.finish()


def main() -> None:
    p = argparse.ArgumentParser(description="Model 2: athlete K-Means.")
    p.add_argument("--mode", choices=["base", "local", "sweep", "register"], default="base")
    p.add_argument("--k", type=int, default=DEFAULT_PARAMS["k"], help="Base mode only.")
    args = p.parse_args()
    {"base": run_base, "local": run_local, "sweep": run_sweep, "register": run_register}[args.mode](args)


if __name__ == "__main__":
    main()
