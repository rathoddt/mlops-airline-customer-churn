"""MLflow tracking, registry and the promotion gate. mlflow is imported lazily."""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


def should_promote(candidate_f1: float, champion_f1: float | None, min_delta: float = 0.0) -> bool:
    """Promote when there is no champion yet, or candidate beats it by more than min_delta."""
    if champion_f1 is None:
        return True
    return candidate_f1 > champion_f1 + min_delta


def mlflow_available() -> bool:
    try:
        import mlflow  # noqa: F401

        return True
    except ImportError:
        return False


def _champion_f1(client, name: str, alias: str) -> float | None:
    try:
        mv = client.get_model_version_by_alias(name, alias)
        return client.get_run(mv.run_id).data.metrics.get("holdout_f1")
    except Exception:  # no registered model / alias yet
        return None


def log_and_register(model, params: dict, metrics: dict, cfg: dict, artifacts: list[str]) -> dict:
    """Log run, register the model, and move the alias if the gate passes."""
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(cfg["tracking_uri"])
    mlflow.set_experiment(cfg["experiment"])
    name, alias = cfg["registered_model"], cfg["alias"]
    client = MlflowClient()

    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for a in artifacts:
            mlflow.log_artifact(a)
        mlflow.sklearn.log_model(model, "model")
        version = mlflow.register_model(f"runs:/{run.info.run_id}/model", name)

        champion = _champion_f1(client, name, alias)
        promoted = should_promote(metrics["holdout_f1"], champion, cfg.get("min_delta", 0.0))
        if promoted:
            client.set_registered_model_alias(name, alias, version.version)
        mlflow.set_tags({"promoted": str(promoted), "champion_f1_before": str(champion)})
        log.info("registered v%s promoted=%s (champion f1=%s)", version.version, promoted, champion)
        return {"run_id": run.info.run_id, "version": version.version, "promoted": promoted}
