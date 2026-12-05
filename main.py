"""Главная точка входа ML-конвейера прогнозирования оттока телеком-абонентов."""

import argparse
import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from evaluate import evaluate, save_artifacts
from load_data import load_data
from preprocess import preprocess
from quality import check_quality_gates
from tracking import log_pipeline_run
from train_model import train_model


def setup_logging(config: Dict[str, Any]) -> logging.Logger:
    """Идемпотентно настраивает логирование в файл и консоль."""
    log_cfg = config.get("logging", {})
    level_name = log_cfg.get("level", "INFO").upper()
    log_format = log_cfg.get("format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    log_file = log_cfg.get("log_file", "logs/pipeline.log")

    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level_name, logging.INFO))

    # Сброс старых обработчиков для идемпотентности при повторных вызовах
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(log_format)

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)

    return logging.getLogger("churn_pipeline")


def set_global_seed(seed: int) -> None:
    """Фиксирует генераторы случайных чисел для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)


def verify_saved_artifacts(artifact_paths: Dict[str, str], sample_df: pd.DataFrame) -> None:
    """Самопроверка: загружает сохранённую модель и scaler и выполняет тестовый инференс."""
    logger = logging.getLogger("churn_pipeline")
    loaded_model = joblib.load(artifact_paths["model"])
    loaded_scaler = joblib.load(artifact_paths["scaler"])
    with open(artifact_paths["features"], "r", encoding="utf-8") as f:
        loaded_features = json.load(f)

    sample_input = sample_df[loaded_features].fillna(0).head(100)
    X_check = pd.DataFrame(
        loaded_scaler.transform(sample_input),
        columns=loaded_features,
    )
    preds = loaded_model.predict(X_check)
    logger.info(
        "Самопроверка артефактов пройдена успешно (получено %d предсказаний).",
        len(preds),
    )


def run_pipeline(config_path: str) -> Tuple[Any, Dict[str, Any]]:
    """
    Запускает полный ML-конвейер:
    load_data -> preprocess -> train_model -> evaluate -> save_artifacts -> verify.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    logger = setup_logging(config)
    seed = int(config["preprocessing"].get("random_state", 42))
    set_global_seed(seed)

    logger.info("=" * 60)
    logger.info("ЗАПУСК ML-КОНВЕЙЕРА ПРОГНОЗИРОВАНИЯ ОТТОКА")
    logger.info("Конфигурация: %s", config_path)
    logger.info("=" * 60)

    # Шаг 1: Загрузка данных
    logger.info("Шаг 1/5: Загрузка данных")
    df_model = load_data(config)
    logger.info("Проверка качества входных данных")
    check_quality_gates(
        df_model,
        id_col=config["preprocessing"].get("id_col", "subscriber_key"),
        target_col=config["preprocessing"].get("target_col", "churned"),
    )

    # Шаг 2: Предобработка
    logger.info("Шаг 2/5: Предобработка и разделение данных")
    X_train, X_val, X_test, y_train, y_val, y_test, feature_cols, scaler = preprocess(
        df_model, config
    )

    # Шаг 3: Обучение модели
    logger.info("Шаг 3/5: Обучение модели")
    model, train_time = train_model(X_train, y_train, config)

    # Шаг 4: Оценка модели
    logger.info("Шаг 4/5: Оценка качества модели и подбор бизнес-порога")
    metrics = evaluate(
        model=model,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        config=config,
        feature_cols=feature_cols,
    )
    metrics["train_time_sec"] = round(train_time, 4)
    metrics["n_features"] = len(feature_cols)
    metrics["n_train"] = int(len(X_train))
    metrics["n_val"] = int(len(X_val))
    metrics["n_test"] = int(len(X_test))
    metrics["seed"] = seed

    min_auc = float(config["evaluation"].get("roc_auc_min_threshold", 0.80))
    if metrics["test_roc_auc"] < min_auc:
        logger.warning(
            "Test ROC-AUC (%.4f) ниже целевого порога (%.2f)!",
            metrics["test_roc_auc"],
            min_auc,
        )

    # Шаг 5: Идемпотентное сохранение артефактов и самопроверка
    logger.info("Шаг 5/5: Сохранение и проверка артефактов")
    artifact_paths = save_artifacts(model, scaler, feature_cols, metrics, config)
    verify_saved_artifacts(artifact_paths, df_model)
    log_pipeline_run(config, metrics, artifact_paths)

    logger.info("=" * 60)
    logger.info("КОНВЕЙЕР УСПЕШНО ЗАВЕРШЁН")
    logger.info("=" * 60)
    return model, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ML-конвейер прогнозирования оттока телеком-абонентов."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=os.environ.get("CONFIG_PATH", "config.json"),
        help="Путь к файлу конфигурации config.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args.config)
