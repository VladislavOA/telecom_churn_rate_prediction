"""Модуль обучения моделей прогнозирования оттока абонентов."""

import logging
import time
from typing import Any, Dict, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


def _build_estimator(model_type: str, params: Dict[str, Any], seed: int) -> Any:
    """Создаёт экземпляр модели по имени из конфигурации."""
    model_params = dict(params)
    model_params.setdefault("random_state", seed)

    if model_type == "random_forest":
        return RandomForestClassifier(**model_params)

    if model_type == "logistic_regression":
        return LogisticRegression(**model_params)

    if model_type == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(**model_params)

    if model_type == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**model_params)

    raise ValueError(
        f"Неподдерживаемый тип модели: '{model_type}'. "
        "Допустимые значения: random_forest, logistic_regression, xgboost, lightgbm."
    )


def train_model(
    X_train: Any,
    y_train: np.ndarray,
    config: Dict[str, Any],
) -> Tuple[Any, float]:
    """
    Обучает модель с параметрами из config.json.
    При необходимости применяет SMOTE только к обучающей выборке.

    Args:
        X_train: Матрица признаков обучающей выборки.
        y_train: Вектор целевой переменной обучающей выборки.
        config: Словарь конфигурации конвейера.

    Returns:
        tuple: (обученная модель, время обучения в секундах)
    """
    model_cfg = config["model"]
    model_type = model_cfg.get("type", "random_forest").lower()
    seed = int(model_cfg.get("random_state", config["preprocessing"].get("random_state", 42)))
    use_smote = bool(model_cfg.get("use_smote", False))
    params_map = model_cfg.get("params", {})
    model_params = params_map.get(model_type, {})

    X_fit, y_fit = X_train, y_train

    if use_smote:
        from imblearn.over_sampling import SMOTE
        logger.info("Применение SMOTE к обучающей выборке (до: %s)...", np.bincount(y_train).tolist())
        smote = SMOTE(random_state=seed)
        X_fit, y_fit = smote.fit_resample(X_train, y_train)
        logger.info("После SMOTE: %s", np.bincount(y_fit).tolist())

    logger.info("Обучение модели '%s' с параметрами: %s", model_type, model_params)
    model = _build_estimator(model_type, model_params, seed)

    start_time = time.time()
    model.fit(X_fit, y_fit)
    train_time = time.time() - start_time

    logger.info("Модель '%s' обучена за %.2f сек", model_type, train_time)
    return model, train_time
