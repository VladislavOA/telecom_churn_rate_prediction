"""Модуль предобработки, стратифицированного разделения и масштабирования признаков."""

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def preprocess(
    df_model: pd.DataFrame,
    config: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, List[str], StandardScaler]:
    """
    Выполняет стратифицированное разделение Train/Val/Test, проверку отсутствия утечки
    абонентов, импутацию пропусков и масштабирование признаков (fit только на Train).

    Args:
        df_model: Объединённый датасет с признаками и целевой переменной.
        config: Словарь конфигурации конвейера.

    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test, feature_cols, scaler)
    """
    prep_cfg = config["preprocessing"]
    target_col = prep_cfg.get("target_col", "churned")
    id_col = prep_cfg.get("id_col", "subscriber_key")
    test_size = float(prep_cfg.get("test_size", 0.4))
    val_size = float(prep_cfg.get("val_size", 0.5))
    seed = int(prep_cfg.get("random_state", 42))
    imputation = prep_cfg.get("imputation_strategy", "zero")
    exclude_cols = set(prep_cfg.get("exclude_cols", [])) | {id_col, target_col, "retention_contact"}

    logger.info("Стратифицированное разделение данных (seed=%d)...", seed)
    df_train, df_temp = train_test_split(
        df_model,
        test_size=test_size,
        random_state=seed,
        stratify=df_model[target_col],
    )
    df_val, df_test = train_test_split(
        df_temp,
        test_size=val_size,
        random_state=seed,
        stratify=df_temp[target_col],
    )

    df_train = df_train.copy()
    df_val = df_val.copy()
    df_test = df_test.copy()

    # Проверка отсутствия утечки абонентов между выборками
    if id_col in df_model.columns:
        train_ids = set(df_train[id_col])
        val_ids = set(df_val[id_col])
        test_ids = set(df_test[id_col])
        overlaps = (
            len(train_ids & val_ids),
            len(train_ids & test_ids),
            len(val_ids & test_ids),
        )
        if any(overlaps):
            raise ValueError(f"Обнаружена утечка {id_col} между выборками: {overlaps}")
        logger.info("Проверка утечки пройдена: пересечений абонентов между выборками нет.")

    # Отбор только числовых признаков
    candidate_cols = [col for col in df_train.columns if col not in exclude_cols]
    feature_cols = df_train[candidate_cols].select_dtypes(include=[np.number]).columns.tolist()

    if not feature_cols:
        raise ValueError("Не найдено ни одного числового признака для обучения модели.")

    # Обработка пропусков (статистики считаются только по Train)
    if imputation == "median":
        fill_values = df_train[feature_cols].median().fillna(0)
    else:
        fill_values = 0

    for df_part in (df_train, df_val, df_test):
        df_part[feature_cols] = (
            df_part[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(fill_values)
        )

    # Масштабирование (fit только на Train, сохраняем имена колонок в DataFrame)
    logger.info("Масштабирование %d признаков (StandardScaler)...", len(feature_cols))
    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(df_train[feature_cols]),
        columns=feature_cols,
        index=df_train.index,
    )
    X_val = pd.DataFrame(
        scaler.transform(df_val[feature_cols]),
        columns=feature_cols,
        index=df_val.index,
    )
    X_test = pd.DataFrame(
        scaler.transform(df_test[feature_cols]),
        columns=feature_cols,
        index=df_test.index,
    )

    y_train = df_train[target_col].values.astype(int)
    y_val = df_val[target_col].values.astype(int)
    y_test = df_test[target_col].values.astype(int)

    logger.info(
        "Выборки готовы — Train: %s (%.2f%%), Val: %s (%.2f%%), Test: %s (%.2f%%)",
        f"{len(X_train):,}", y_train.mean() * 100,
        f"{len(X_val):,}", y_val.mean() * 100,
        f"{len(X_test):,}", y_test.mean() * 100,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_cols, scaler
