import json

import joblib
import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest
from sklearn.preprocessing import StandardScaler

from evaluate import save_artifacts
from preprocess import preprocess
from quality import check_quality_gates
from retry import retry
from tracking import log_pipeline_run


def test_preprocess_handles_negative_and_non_finite_features():
    rows = 50
    frame = pd.DataFrame(
        {
            "subscriber_key": [f"subscriber-{index}" for index in range(rows)],
            "churned": [index % 2 for index in range(rows)],
            "duration": np.linspace(-10, 40, rows),
            "usage": np.linspace(1, 100, rows),
        }
    )
    frame.loc[0, "usage"] = np.nan
    frame.loc[1, "usage"] = np.inf
    original = frame.copy(deep=True)
    config = {
        "preprocessing": {
            "target_col": "churned",
            "id_col": "subscriber_key",
            "test_size": 0.4,
            "val_size": 0.5,
            "random_state": 42,
            "imputation_strategy": "median",
        }
    }

    X_train, X_val, X_test, y_train, y_val, y_test, features, scaler = preprocess(
        frame, config
    )

    assert features == ["duration", "usage"]
    assert isinstance(scaler, StandardScaler)
    for split in (X_train, X_val, X_test):
        assert np.isfinite(split.to_numpy()).all()
    assert len(y_train) + len(y_val) + len(y_test) == rows
    pd.testing.assert_frame_equal(frame, original)


def test_save_artifacts_is_repeatable_and_replaces_previous_content(tmp_path):
    config = {
        "artifacts": {
            "model_dir": str(tmp_path / "model"),
            "model_name": "model.pkl",
            "scaler_name": "scaler.pkl",
            "features_name": "features.json",
            "metrics_name": "metrics.json",
            "config_snapshot_name": "config.json",
        }
    }

    paths = save_artifacts({"model": 1}, {"scaler": 1}, ["feature"], {"run": 1}, config)
    second_paths = save_artifacts(
        {"model": 2}, {"scaler": 2}, ["feature"], {"run": 2}, config
    )

    assert paths == second_paths
    assert joblib.load(paths["model"]) == {"model": 2}
    assert json.loads((tmp_path / "model" / "metrics.json").read_text()) == {"run": 2}
    assert sorted(path.name for path in (tmp_path / "model").iterdir()) == [
        "config.json",
        "features.json",
        "metrics.json",
        "model.pkl",
        "scaler.pkl",
    ]


def test_quality_gate_requires_schema_and_binary_target():
    valid = pd.DataFrame(
        {
            "subscriber_key": ["a", "b"],
            "churned": [0, 1],
            "total_duration": [10, 20],
        }
    )

    pd.testing.assert_frame_equal(check_quality_gates(valid), valid)

    invalid_target = valid.assign(churned=[0, 2])
    with pytest.raises(pa.errors.SchemaErrors):
        check_quality_gates(invalid_target)


def test_quality_gate_rejects_negative_duration():
    invalid = pd.DataFrame(
        {"subscriber_key": ["a"], "churned": [0], "total_duration": [-1]}
    )

    with pytest.raises(pa.errors.SchemaErrors):
        check_quality_gates(invalid)


def test_retry_succeeds_after_transient_failures(monkeypatch):
    calls = []
    delays = []
    monkeypatch.setattr("retry.time.sleep", delays.append)

    @retry(max_attempts=3, delay_seconds=1, exceptions=(OSError,))
    def unstable():
        calls.append(len(calls) + 1)
        if len(calls) < 3:
            raise OSError("temporary read error")
        return "ok"

    assert unstable() == "ok"
    assert len(calls) == 3
    assert delays == [1, 2]


def test_retry_reraises_after_attempt_limit(monkeypatch):
    monkeypatch.setattr("retry.time.sleep", lambda _: None)
    calls = []

    @retry(max_attempts=2, delay_seconds=0, exceptions=(OSError,))
    def unavailable():
        calls.append(1)
        raise OSError("unavailable")

    with pytest.raises(OSError, match="unavailable"):
        unavailable()
    assert len(calls) == 2


def test_mlflow_logs_run_metadata_and_metrics(tmp_path):
    import mlflow

    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text('{"test_roc_auc": 0.9}', encoding="utf-8")
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    config = {
        "tracking": {
            "enabled": True,
            "tracking_uri": tracking_uri,
            "experiment_name": "pipeline-test",
        },
        "preprocessing": {"random_state": 7},
        "model": {
            "type": "random_forest",
            "params": {"random_forest": {"n_estimators": 12}},
        },
    }

    log_pipeline_run(
        config,
        {"test_roc_auc": 0.9, "test_f1": 0.8},
        {"metrics": str(metrics_path)},
    )

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name("pipeline-test")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].data.params["random_state"] == "7"
    assert runs[0].data.params["n_estimators"] == "12"
    assert runs[0].data.metrics["test_roc_auc"] == pytest.approx(0.9)
    assert client.list_artifacts(runs[0].info.run_id)
