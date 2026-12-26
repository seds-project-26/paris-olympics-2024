# Owner: M1 | Provides: training, baselines, W&B sweep, and registration CLI for Model 1.
"""Train, evaluate, sweep, and register Model 1 (team-sport match winner).

Commands:
    python -m training.m1_train --mode baselines
    python -m training.m1_train --mode local --save-local
    python -m training.m1_train --mode sweep --count 15
    python -m training.m1_train --mode register
"""
import argparse
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import wandb
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline

from config import DATASET_DIR, MODELS_DIR, WANDB_ENTITY, WANDB_PROJECT, require_wandb_env
from training.common import log_model, start_run
from training.features_m1 import (
    FEATURE_SETS,
    MatchFeatureTransformer,
    feature_flags,
    feature_set_name,
    load_xy,
    make_model_input,
)

CONFIG_PATH = Path(__file__).resolve().parent / "m1_config.json"
DEFAULT_SEED = 42
DEFAULT_PARAMS: dict[str, Any] = {
    "penalty": "l2",
    "alpha": 0.01,
    "l1_ratio": 0.15,
    "learning_rate": "optimal",
    "eta0": 0.01,
    "epochs": 60,
}

SWEEP_CONFIG: dict[str, Any] = {
    "name": "m1-match-winner-logreg",
    "method": "bayes",
    "metric": {"name": "val_log_loss", "goal": "minimize"},
    "parameters": {
        "penalty": {"values": ["l2", "l1", "elasticnet", "none"]},
        "alpha": {"distribution": "log_uniform_values", "min": 1e-4, "max": 1.0},
        "l1_ratio": {"distribution": "uniform", "min": 0.0, "max": 1.0},
        "learning_rate": {"values": ["optimal", "constant", "invscaling", "adaptive"]},
        "eta0": {"distribution": "log_uniform_values", "min": 1e-3, "max": 0.2},
        "epochs": {"values": [20, 40, 60, 80, 120]},
    },
}


def load_saved_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_config(updates: dict[str, Any], path: Path = CONFIG_PATH) -> dict[str, Any]:
    cfg = load_saved_config(path)
    cfg.update(updates)
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def chronological_date_split(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    test_ratio: float = 0.20,
    n_folds: int = 5,
) -> tuple[
    tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    list[tuple[np.ndarray, np.ndarray]],
]:
    """Sort chronologically by date, split last ~20% by whole calendar date, and build CV folds.

    Never splits a calendar date across train and validation/test sides.
    """
    order = pd.to_datetime(meta["date"]).argsort(kind="mergesort").to_numpy()
    X_s = X.iloc[order].reset_index(drop=True)
    y_s = y.iloc[order].reset_index(drop=True)
    meta_s = meta.iloc[order].reset_index(drop=True)
    days = pd.to_datetime(meta_s["date"]).dt.date

    day_counts = days.value_counts(sort=False)
    cum_frac = day_counts.cumsum() / len(meta_s)
    target_train = 1.0 - test_ratio
    cutoff_day = (cum_frac - target_train).abs().idxmin()

    train_mask = (days <= cutoff_day).to_numpy()
    test_mask = ~train_mask

    X_train_dev = X_s.loc[train_mask].reset_index(drop=True)
    y_train_dev = y_s.loc[train_mask].reset_index(drop=True)
    meta_train_dev = meta_s.loc[train_mask].reset_index(drop=True)

    X_test = X_s.loc[test_mask].reset_index(drop=True)
    y_test = y_s.loc[test_mask].reset_index(drop=True)
    meta_test = meta_s.loc[test_mask].reset_index(drop=True)

    # Build expanding-window CV folds on train_dev grouped by calendar date.
    dev_days = pd.to_datetime(meta_train_dev["date"]).dt.date
    unique_days = sorted(dev_days.unique())
    min_train_days = max(3, len(unique_days) - 2 * n_folds)
    val_day_blocks = [
        block for block in np.array_split(unique_days[min_train_days:], n_folds) if len(block) > 0
    ]
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for block in val_day_blocks:
        first_val_day = block[0]
        tr_idx = np.flatnonzero((dev_days < first_val_day).to_numpy())
        va_idx = np.flatnonzero(dev_days.isin(block).to_numpy())
        folds.append((tr_idx, va_idx))

    return (X_train_dev, y_train_dev, meta_train_dev), (X_test, y_test, meta_test), folds


def _make_sgd(params: dict[str, Any], seed: int = DEFAULT_SEED) -> SGDClassifier:
    penalty = None if params.get("penalty") in (None, "none") else params["penalty"]
    kwargs: dict[str, Any] = {
        "loss": "log_loss",
        "fit_intercept": False,
        "penalty": penalty,
        "alpha": float(params.get("alpha", DEFAULT_PARAMS["alpha"])),
        "learning_rate": params.get("learning_rate", DEFAULT_PARAMS["learning_rate"]),
        "eta0": float(params.get("eta0", DEFAULT_PARAMS["eta0"])),
        "random_state": seed,
    }
    if penalty == "elasticnet":
        kwargs["l1_ratio"] = float(params.get("l1_ratio", DEFAULT_PARAMS["l1_ratio"]))
    return SGDClassifier(**kwargs)


def _train_partial_fit(
    X_tr_df: pd.DataFrame,
    y_tr: np.ndarray,
    params: dict[str, Any],
    use_prior_winrate: bool,
    use_sport_height: bool,
    X_val_df: pd.DataFrame | None = None,
    y_val: np.ndarray | None = None,
    seed: int = DEFAULT_SEED,
) -> tuple[Pipeline, list[dict[str, float]]]:
    """Fit MatchFeatureTransformer on train fold and train SGDClassifier epoch by epoch."""
    transformer = MatchFeatureTransformer(
        use_prior_winrate=use_prior_winrate,
        use_sport_height=use_sport_height,
    )
    X_tr_t = transformer.fit_transform(X_tr_df)
    X_val_t = transformer.transform(X_val_df) if X_val_df is not None else None

    clf = _make_sgd(params, seed=seed)
    rng = np.random.default_rng(seed)
    epochs = int(params.get("epochs", DEFAULT_PARAMS["epochs"]))
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(y_tr))
        clf.partial_fit(X_tr_t[perm], y_tr[perm], classes=np.array([0, 1]))
        tr_probs = clf.predict_proba(X_tr_t)
        entry: dict[str, float] = {
            "epoch": float(epoch),
            "train_log_loss": float(log_loss(y_tr, tr_probs, labels=[0, 1])),
        }
        if X_val_t is not None and y_val is not None:
            val_probs = clf.predict_proba(X_val_t)
            entry["val_log_loss"] = float(log_loss(y_val, val_probs, labels=[0, 1]))
        history.append(entry)

    pipeline = Pipeline([("features", transformer), ("clf", clf)])
    return pipeline, history


def evaluate_cv(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    meta_dev: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    params: dict[str, Any],
    use_prior_winrate: bool,
    use_sport_height: bool,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate one configuration across all expanding-window CV folds."""
    full_df = make_model_input(X_dev, meta_dev["sport"])
    y_arr = y_dev.to_numpy()
    fold_losses: list[float] = []
    fold_accs: list[float] = []
    epoch_histories: list[list[dict[str, float]]] = []
    n_features = 0

    for fold_i, (tr_idx, va_idx) in enumerate(folds):
        pipe, hist = _train_partial_fit(
            full_df.iloc[tr_idx],
            y_arr[tr_idx],
            params=params,
            use_prior_winrate=use_prior_winrate,
            use_sport_height=use_sport_height,
            X_val_df=full_df.iloc[va_idx],
            y_val=y_arr[va_idx],
            seed=seed + fold_i,
        )
        n_features = len(pipe.named_steps["features"].get_feature_names_out())
        val_probs = pipe.predict_proba(full_df.iloc[va_idx])
        val_preds = (val_probs[:, 1] >= 0.5).astype(int)
        fold_losses.append(float(log_loss(y_arr[va_idx], val_probs, labels=[0, 1])))
        fold_accs.append(float(accuracy_score(y_arr[va_idx], val_preds)))
        epoch_histories.append(hist)

    mean_loss = float(np.mean(fold_losses))
    std_loss = float(np.std(fold_losses, ddof=1)) if len(fold_losses) > 1 else 0.0
    se_loss = float(std_loss / math.sqrt(len(fold_losses)))

    mean_epoch_history = []
    for ep_idx in range(len(epoch_histories[0])):
        mean_epoch_history.append({
            "epoch": ep_idx + 1,
            "train_log_loss": float(np.mean([h[ep_idx]["train_log_loss"] for h in epoch_histories])),
            "val_log_loss": float(np.mean([h[ep_idx]["val_log_loss"] for h in epoch_histories])),
        })

    return {
        "feature_set": feature_set_name(use_prior_winrate, use_sport_height),
        "use_prior_winrate": use_prior_winrate,
        "use_sport_height": use_sport_height,
        "n_features": n_features,
        "mean_val_log_loss": mean_loss,
        "std_val_log_loss": std_loss,
        "se_val_log_loss": se_loss,
        "mean_val_accuracy": float(np.mean(fold_accs)),
        "fold_losses": fold_losses,
        "fold_accs": fold_accs,
        "epoch_history": mean_epoch_history,
    }


def evaluate_baselines(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Compute coin-flip and higher-prior-winrate baselines on the exact same CV folds."""
    rng = np.random.default_rng(seed)
    y_arr = y_dev.to_numpy()
    diff_pwr = X_dev["diff_prior_winrate"].to_numpy()

    coin_losses, coin_accs = [], []
    pwr_losses, pwr_accs = [], []

    for _, va_idx in folds:
        yv = y_arr[va_idx]
        p_coin = np.full(len(yv), 0.5, dtype=float)
        coin_losses.append(float(log_loss(yv, p_coin, labels=[0, 1])))
        coin_pred = rng.integers(0, 2, size=len(yv))
        coin_accs.append(float(accuracy_score(yv, coin_pred)))

        d = diff_pwr[va_idx]
        tie_pred = rng.integers(0, 2, size=len(yv))
        pwr_pred = np.where(d > 0, 1, np.where(d < 0, 0, tie_pred))
        pwr_accs.append(float(accuracy_score(yv, pwr_pred)))
        # Continuous baseline probability centered at 0.5 from prior win-rate gap.
        p_pwr = np.clip(0.5 + 0.5 * d, 1e-6, 1.0 - 1e-6)
        pwr_losses.append(float(log_loss(yv, p_pwr, labels=[0, 1])))

    def _stats(name: str, losses: list[float], accs: list[float]) -> dict[str, Any]:
        std = float(np.std(losses, ddof=1)) if len(losses) > 1 else 0.0
        return {
            "name": name,
            "mean_val_log_loss": float(np.mean(losses)),
            "std_val_log_loss": std,
            "se_val_log_loss": float(std / math.sqrt(len(losses))),
            "mean_val_accuracy": float(np.mean(accs)),
        }

    return [
        _stats("Coin flip (p=0.5)", coin_losses, coin_accs),
        _stats("Higher prior winrate wins", pwr_losses, pwr_accs),
    ]


def select_features_1se(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    meta_dev: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    params: dict[str, Any] = DEFAULT_PARAMS,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare all 4 feature sets on CV and apply the 1-SE rule (fewest features within 1 SE)."""
    results = []
    for name in FEATURE_SETS:
        use_pwr, use_sh = feature_flags(name)
        res = evaluate_cv(
            X_dev, y_dev, meta_dev, folds,
            params=params,
            use_prior_winrate=use_pwr,
            use_sport_height=use_sh,
        )
        results.append(res)

    best = min(results, key=lambda r: r["mean_val_log_loss"])
    threshold = best["mean_val_log_loss"] + best["se_val_log_loss"]
    within_1se = [r for r in results if r["mean_val_log_loss"] <= threshold]
    chosen = min(within_1se, key=lambda r: (r["n_features"], r["mean_val_log_loss"]))

    print("\n=== CV Feature Comparison (80% train/dev, 5 expanding date folds) ===")
    print(f"{'Feature set':<14} {'Feats':>5} {'Mean Loss':>10} {'Std':>8} {'SE':>8} {'Mean Acc':>9}")
    for r in results:
        mark = " <-- chosen (1-SE)" if r["feature_set"] == chosen["feature_set"] else ""
        print(
            f"{r['feature_set']:<14} {r['n_features']:>5d} "
            f"{r['mean_val_log_loss']:>10.4f} {r['std_val_log_loss']:>8.4f} "
            f"{r['se_val_log_loss']:>8.4f} {r['mean_val_accuracy']:>9.3f}{mark}"
        )
    print(
        f"Best mean={best['mean_val_log_loss']:.4f} ({best['feature_set']}), "
        f"1-SE threshold={threshold:.4f} -> selected {chosen['feature_set']!r} "
        f"({chosen['n_features']} features)"
    )
    return chosen, results


def _resolve_feature_set(override: str | None) -> tuple[bool, bool, str]:
    if override is not None:
        use_pwr, use_sh = feature_flags(override)
        return use_pwr, use_sh, override
    saved = load_saved_config()
    if "feature_set" in saved:
        name = saved["feature_set"]
        use_pwr, use_sh = feature_flags(name)
        return use_pwr, use_sh, name
    raise SystemExit(
        "No saved feature selection found in training/m1_config.json. "
        "Run `python -m training.m1_train --mode baselines` first or pass --features."
    )


def verify_team_swap(pipeline: Pipeline, df: pd.DataFrame) -> float:
    """Verify P(A wins | A, B) + P(A wins | B, A) == 1.0 across all rows in df."""
    swapped = df.copy()
    for col in swapped.columns:
        if col.startswith("diff_"):
            swapped[col] = -swapped[col]
    p_ab = pipeline.predict_proba(df)[:, 1]
    p_ba = pipeline.predict_proba(swapped)[:, 1]
    max_err = float(np.max(np.abs((p_ab + p_ba) - 1.0)))
    assert max_err < 1e-10, f"Team-swap symmetry check failed: max_err={max_err}"
    return max_err


def evaluate_test_once(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    meta_test: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate the fitted pipeline once on the held-out 20% test set."""
    test_df = make_model_input(X_test, meta_test["sport"])
    max_swap_err = verify_team_swap(pipeline, test_df)

    probs = pipeline.predict_proba(test_df)
    preds = (probs[:, 1] >= 0.5).astype(int)
    y_arr = y_test.to_numpy()

    overall_loss = float(log_loss(y_arr, probs, labels=[0, 1]))
    overall_acc = float(accuracy_score(y_arr, preds))

    per_sport: dict[str, dict[str, float | int]] = {}
    for sport, idx in meta_test.groupby("sport").groups.items():
        idx_arr = np.asarray(list(idx))
        sp_probs = probs[idx_arr]
        sp_preds = preds[idx_arr]
        sp_y = y_arr[idx_arr]
        per_sport[str(sport)] = {
            "n_matches": int(len(idx_arr)),
            "log_loss": float(log_loss(sp_y, sp_probs, labels=[0, 1])),
            "accuracy": float(accuracy_score(sp_y, sp_preds)),
        }

    names = pipeline.named_steps["features"].get_feature_names_out().tolist()
    coefs = pipeline.named_steps["clf"].coef_[0].tolist()
    coef_map = {str(n): float(w) for n, w in zip(names, coefs)}

    print("\n=== Held-out Test Set Evaluation (evaluated once) ===")
    print(f"Test matches: {len(y_arr)} | Log loss: {overall_loss:.4f} | Accuracy: {overall_acc:.3f}")
    print(f"Team-swap symmetry max |P(A,B)+P(B,A)-1|: {max_swap_err:.2e}")
    print("\nPer-sport test metrics:")
    for sp, m in sorted(per_sport.items()):
        print(f"  {sp:<12} n={m['n_matches']:2d}  log_loss={m['log_loss']:.4f}  acc={m['accuracy']:.3f}")
    print("\nCoefficients:")
    for name, w in sorted(coef_map.items(), key=lambda kv: abs(kv[1]), reverse=True):
        print(f"  {name:<28} {w:+.4f}")

    return {
        "test_matches": int(len(y_arr)),
        "test_log_loss": overall_loss,
        "test_accuracy": overall_acc,
        "per_sport": per_sport,
        "coefficients": coef_map,
        "team_swap_max_error": max_swap_err,
    }


def _compute_reference_stats(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    meta_train: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "n_train": int(len(X_train)),
        "a_won_rate": float(y_train.mean()),
        "sport_counts": {str(k): int(v) for k, v in meta_train["sport"].value_counts().items()},
        "feature_means": {c: float(X_train[c].mean()) for c in X_train.columns},
        "feature_stds": {c: float(X_train[c].std(ddof=0)) for c in X_train.columns},
    }


def _save_bundle(
    out_dir: Path,
    pipeline: Pipeline,
    test_report: dict[str, Any],
    feature_set: str,
    params: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_dir / "model.joblib")
    metadata = {
        "model": "m1",
        "feature_set": feature_set,
        "params": params,
        **test_report,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved model bundle to {out_dir}")


def run_baselines(args: argparse.Namespace) -> None:
    X, y, meta = load_xy(args.data)
    (X_dev, y_dev, meta_dev), (X_test, _, meta_test), folds = chronological_date_split(X, y, meta)
    print(
        f"Split: {len(X_dev)} train/dev ({meta_dev['date'].min()[:10]}..{meta_dev['date'].max()[:10]}), "
        f"{len(X_test)} test ({meta_test['date'].min()[:10]}..{meta_test['date'].max()[:10]}), "
        f"{len(folds)} expanding CV folds"
    )
    print("\n=== CV Baselines (80% train/dev) ===")
    for b in evaluate_baselines(X_dev, y_dev, folds):
        print(
            f"  {b['name']:<28} mean_loss={b['mean_val_log_loss']:.4f} "
            f"std={b['std_val_log_loss']:.4f} se={b['se_val_log_loss']:.4f} "
            f"acc={b['mean_val_accuracy']:.3f}"
        )

    chosen, results = select_features_1se(X_dev, y_dev, meta_dev, folds)
    save_config({
        "feature_set": chosen["feature_set"],
        "use_prior_winrate": chosen["use_prior_winrate"],
        "use_sport_height": chosen["use_sport_height"],
        "n_features": chosen["n_features"],
        "cv_comparison": [
            {k: v for k, v in r.items() if k not in ("epoch_history", "fold_losses", "fold_accs")}
            for r in results
        ],
    })
    print(f"Saved chosen feature set to {CONFIG_PATH}")


def run_local(args: argparse.Namespace) -> None:
    X, y, meta = load_xy(args.data)
    (X_dev, y_dev, meta_dev), (X_test, y_test, meta_test), folds = chronological_date_split(X, y, meta)

    if args.features is not None:
        use_pwr, use_sh = feature_flags(args.features)
        feat_name = args.features
    else:
        saved = load_saved_config()
        if "feature_set" in saved:
            feat_name = saved["feature_set"]
            use_pwr, use_sh = feature_flags(feat_name)
        else:
            chosen, _ = select_features_1se(X_dev, y_dev, meta_dev, folds)
            feat_name = chosen["feature_set"]
            use_pwr, use_sh = chosen["use_prior_winrate"], chosen["use_sport_height"]

    params = load_saved_config().get("best_params") or dict(DEFAULT_PARAMS)
    cv_res = evaluate_cv(X_dev, y_dev, meta_dev, folds, params, use_pwr, use_sh)
    print(
        f"\nLocal CV ({feat_name}): mean_loss={cv_res['mean_val_log_loss']:.4f} "
        f"std={cv_res['std_val_log_loss']:.4f} se={cv_res['se_val_log_loss']:.4f} "
        f"acc={cv_res['mean_val_accuracy']:.3f}"
    )

    dev_df = make_model_input(X_dev, meta_dev["sport"])
    pipeline, _ = _train_partial_fit(
        dev_df, y_dev.to_numpy(), params=params, use_prior_winrate=use_pwr, use_sport_height=use_sh
    )
    report = evaluate_test_once(pipeline, X_test, y_test, meta_test)
    if args.save_local:
        _save_bundle(MODELS_DIR / "m1", pipeline, report, feat_name, params)


def run_sweep(args: argparse.Namespace) -> None:
    entity, project = require_wandb_env()
    use_pwr, use_sh, feat_name = _resolve_feature_set(args.features)
    X, y, meta = load_xy(args.data)
    (X_dev, y_dev, meta_dev), _, folds = chronological_date_split(X, y, meta)
    print(f"Starting W&B sweep ({args.count} runs) with feature set {feat_name!r}...")

    def _sweep_trial() -> None:
        run = wandb.init(job_type="sweep-m1")
        try:
            cfg = dict(wandb.config)
            cv_res = evaluate_cv(X_dev, y_dev, meta_dev, folds, cfg, use_pwr, use_sh)
            for ep in cv_res["epoch_history"]:
                run.log(
                    {
                        "train_log_loss": ep["train_log_loss"],
                        "val_log_loss_epoch": ep["val_log_loss"],
                    },
                    step=int(ep["epoch"]),
                )
            run.log({
                "val_log_loss": cv_res["mean_val_log_loss"],
                "val_log_loss_std": cv_res["std_val_log_loss"],
                "val_log_loss_se": cv_res["se_val_log_loss"],
                "val_accuracy": cv_res["mean_val_accuracy"],
                "feature_set": feat_name,
                "n_features": cv_res["n_features"],
            })
        finally:
            run.finish()

    sweep_id = wandb.sweep(SWEEP_CONFIG, entity=entity, project=project)
    wandb.agent(sweep_id, function=_sweep_trial, count=args.count)

    api = wandb.Api()
    sweep = api.sweep(f"{entity}/{project}/{sweep_id}")
    best_run = sweep.best_run()
    best_params = {k: best_run.config[k] for k in SWEEP_CONFIG["parameters"] if k in best_run.config}
    best_loss = best_run.summary.get("val_log_loss")
    save_config({"sweep_id": sweep_id, "best_run_id": best_run.id, "best_params": best_params})
    print(f"\nSweep complete ({sweep_id}). Best run {best_run.id}: val_log_loss={best_loss}")
    print("Best params saved to training/m1_config.json:", best_params)
    print("Next step: python -m training.m1_train --mode register")


def run_register(args: argparse.Namespace) -> None:
    entity, project = require_wandb_env()
    use_pwr, use_sh, feat_name = _resolve_feature_set(args.features)
    saved = load_saved_config()

    if args.sweep_id:
        sweep = wandb.Api().sweep(f"{entity}/{project}/{args.sweep_id}")
        best_run = sweep.best_run()
        params = {k: best_run.config[k] for k in SWEEP_CONFIG["parameters"] if k in best_run.config}
    elif "best_params" in saved and saved["best_params"]:
        params = dict(saved["best_params"])
    elif args.allow_default_params:
        params = dict(DEFAULT_PARAMS)
    else:
        raise SystemExit(
            "No sweep best_params found in training/m1_config.json. "
            "Run `--mode sweep` first (or pass --sweep-id <id>)."
        )

    X, y, meta = load_xy(args.data)
    (X_dev, y_dev, meta_dev), (X_test, y_test, meta_test), _ = chronological_date_split(X, y, meta)

    run = start_run(
        job_type="train-m1",
        config={
            "model": "m1",
            "feature_set": feat_name,
            "use_prior_winrate": use_pwr,
            "use_sport_height": use_sh,
            **params,
        },
    )
    try:
        dev_df = make_model_input(X_dev, meta_dev["sport"])
        pipeline, history = _train_partial_fit(
            dev_df,
            y_dev.to_numpy(),
            params=params,
            use_prior_winrate=use_pwr,
            use_sport_height=use_sh,
        )
        for ep in history:
            run.log({"train_log_loss": ep["train_log_loss"]}, step=int(ep["epoch"]))

        report = evaluate_test_once(pipeline, X_test, y_test, meta_test)
        run.log({
            "test_log_loss": report["test_log_loss"],
            "test_accuracy": report["test_accuracy"],
        })

        staging_dir = MODELS_DIR / "m1"
        _save_bundle(staging_dir, pipeline, report, feat_name, params)
        reference_stats = _compute_reference_stats(X_dev, y_dev, meta_dev)
        metrics = {
            "test_log_loss": report["test_log_loss"],
            "test_accuracy": report["test_accuracy"],
            "per_sport": report["per_sport"],
            "feature_set": feat_name,
        }
        log_model(run, "m1", staging_dir, metrics=metrics, reference_stats=reference_stats)
        print("Logged production artifact and linked to W&B Model Registry.")
    finally:
        run.finish()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train and register Model 1 (match winner).")
    p.add_argument(
        "--mode",
        choices=["local", "baselines", "sweep", "register"],
        default="local",
        help="Execution mode.",
    )
    p.add_argument("--data", type=Path, default=DATASET_DIR, help="Dataset directory.")
    p.add_argument(
        "--features",
        choices=list(FEATURE_SETS),
        default=None,
        help="Override saved feature selection (base, prior, sport_height, both).",
    )
    p.add_argument("--count", type=int, default=15, help="Max W&B sweep runs.")
    p.add_argument("--sweep-id", default=None, help="Existing W&B sweep ID to pull best params from.")
    p.add_argument("--save-local", action="store_true", help="Save local bundle to artifacts/models/m1.")
    p.add_argument(
        "--allow-default-params",
        action="store_true",
        help="Allow register mode to fall back to default hyperparameters without a sweep.",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "baselines":
        run_baselines(args)
    elif args.mode == "local":
        run_local(args)
    elif args.mode == "sweep":
        run_sweep(args)
    elif args.mode == "register":
        run_register(args)


if __name__ == "__main__":
    main()
