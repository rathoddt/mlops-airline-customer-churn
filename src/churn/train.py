"""Train stage: CV model selection -> hold-out F1 -> importance -> refit -> save/track/register.

python -m churn.train [--no-mlflow]
"""

from __future__ import annotations

import json
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402

from . import tracking  # noqa: E402
from .config import FEATURES, ROOT, TARGET, load_params  # noqa: E402
from .features import build_models, build_pipeline  # noqa: E402


def fit_and_select(X: pd.DataFrame, y: pd.Series, params: dict) -> dict:
    """Pure training logic (no I/O) so it can be unit tested."""
    seed, t = params["seed"], params["train"]
    cv = StratifiedKFold(t["cv_folds"], shuffle=True, random_state=seed)
    pipes = {n: build_pipeline(m) for n, m in build_models(t["models"], seed).items()}

    cv_f1 = {
        n: float(cross_val_score(p, X, y, cv=cv, scoring="f1", n_jobs=-1).mean())
        for n, p in pipes.items()
    }
    best_name = max(cv_f1, key=cv_f1.get)

    X_tr, X_ho, y_tr, y_ho = train_test_split(
        X, y, test_size=t["test_size"], stratify=y, random_state=seed
    )
    probe = clone(pipes[best_name]).fit(X_tr, y_tr)
    holdout_f1 = float(f1_score(y_ho, probe.predict(X_ho)))
    imp = permutation_importance(
        probe,
        X_ho,
        y_ho,
        scoring="f1",
        n_repeats=t["importance_repeats"],
        random_state=seed,
        n_jobs=-1,
    )
    importance = dict(
        sorted(
            zip(X.columns, imp.importances_mean.round(5).tolist(), strict=True),
            key=lambda kv: -kv[1],
        )
    )
    final = clone(pipes[best_name]).fit(X, y)  # refit on all training data
    return {
        "model": final,
        "best_name": best_name,
        "cv_f1": cv_f1,
        "holdout_f1": holdout_f1,
        "importance": importance,
    }


def main(argv: list[str] | None = None) -> dict:
    argv = sys.argv[1:] if argv is None else argv
    params = load_params()
    train = pd.read_csv(ROOT / params["data"]["interim_dir"] / "train.csv")
    X, y = train[FEATURES], train[TARGET]

    res = fit_and_select(X, y, params)

    for d in ("models", "metrics", "reports"):
        (ROOT / d).mkdir(exist_ok=True)
    model_path = ROOT / "models" / "model.joblib"
    joblib.dump(res["model"], model_path)

    metrics = {
        "best_model": res["best_name"],
        **{f"cv_f1_{k}": v for k, v in res["cv_f1"].items()},
        "holdout_f1": res["holdout_f1"],
    }
    (ROOT / "metrics" / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    imp_path = ROOT / "reports" / "feature_importance.json"
    imp_path.write_text(json.dumps(res["importance"], indent=2))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(list(res["importance"])[::-1], list(res["importance"].values())[::-1])
    ax.set_xlabel("Permutation importance (drop in F1)")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "feature_importance.png", dpi=120)
    plt.close(fig)

    print(json.dumps(metrics, indent=2))

    cfg = params["mlflow"]
    if cfg["enabled"] and "--no-mlflow" not in argv:
        if tracking.mlflow_available():
            numeric = {k: v for k, v in metrics.items() if isinstance(v, float)}
            out = tracking.log_and_register(
                res["model"],
                {
                    "best_model": res["best_name"],
                    "seed": params["seed"],
                    **params["train"]["models"][res["best_name"]],
                },
                numeric,
                cfg,
                [str(imp_path), str(ROOT / "params.yaml")],
            )
            print("mlflow:", out)
        else:
            print("WARNING: mlflow not installed - skipped tracking/registry")
    return metrics


if __name__ == "__main__":
    main()
