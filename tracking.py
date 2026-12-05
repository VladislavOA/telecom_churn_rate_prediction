"""MLflow tracking for model parameters, metrics, and evaluation artifacts."""

import os
from typing import Any, Dict


def log_pipeline_run(
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    artifact_paths: Dict[str, str],
) -> None:
    """Log a completed pipeline run when MLflow tracking is enabled."""
    tracking_cfg = config.get("tracking", {})
    if not tracking_cfg.get("enabled", False):
        return

    import mlflow

    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        tracking_cfg.get("tracking_uri", "sqlite:///mlflow.db"),
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(tracking_cfg.get("experiment_name", "telecom-churn"))

    model_cfg = config["model"]
    seed = int(config["preprocessing"].get("random_state", 42))
    with mlflow.start_run(run_name=tracking_cfg.get("run_name", model_cfg["type"])):
        params = {
            "model_type": model_cfg["type"],
            "random_state": seed,
            "use_smote": bool(model_cfg.get("use_smote", False)),
        }
        params.update(model_cfg.get("params", {}).get(model_cfg["type"], {}))
        mlflow.log_params({key: str(value) for key, value in params.items()})

        numeric_metrics = {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        mlflow.log_metrics(numeric_metrics)
        mlflow.log_artifact(artifact_paths["metrics"])
