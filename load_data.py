"""Модуль загрузки, очистки, интеграции данных и формирования признаков."""

import glob
import logging
import os
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd

from retry import retry

logger = logging.getLogger(__name__)


def _atomic_save_table(df: pd.DataFrame, path: str) -> None:
    """Атомарное сохранение DataFrame в parquet или csv для обеспечения идемпотентности."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    if target.suffix.lower() == ".csv":
        df.to_csv(tmp_path, index=False)
    else:
        df.to_parquet(tmp_path, index=False, engine="pyarrow")
    os.replace(tmp_path, target)


@retry(max_attempts=3, delay_seconds=1.0, exceptions=(OSError,))
def _read_table(path: str) -> pd.DataFrame:
    """Чтение DataFrame из parquet или csv."""
    if Path(path).suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def _safe_mode(series: pd.Series, default: str = "unknown") -> str:
    """Возвращает моду серии или значение по умолчанию, если серия пуста."""
    mode = series.mode()
    return mode.iloc[0] if len(mode) > 0 else default


def _parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Корректно парсит даты, включая формат dd.mm.yyyy (переводит в ISO)."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    normalized = series.astype(str).str.replace(
        r"^(\d{2})\.(\d{2})\.(\d{4})",
        r"\3-\2-\1",
        regex=True,
    )
    return pd.to_datetime(normalized, format="mixed", errors="coerce")


@retry(max_attempts=3, delay_seconds=1.0, exceptions=(OSError,))
def _read_csv_parts(pattern: str, name: str) -> pd.DataFrame:
    """Читает партиционированные CSV-файлы с пропуском повреждённых."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Файлы источника {name} не найдены по шаблону: {pattern}")

    parts = []
    broken_files = []
    for file_path in files:
        try:
            parts.append(pd.read_csv(file_path))
        except (UnicodeDecodeError, pd.errors.ParserError) as exc:
            broken_files.append(file_path)
            logger.warning("Пропущен повреждённый файл %s (%s): %s", name, file_path, exc)

    if not parts:
        raise ValueError(f"Не удалось прочитать ни один файл источника {name}.")

    df = pd.concat(parts, ignore_index=True)
    logger.info(
        "%s загружено: %s записей (файлов: %d из %d, пропущено: %d)",
        name,
        f"{len(df):,}",
        len(parts),
        len(files),
        len(broken_files),
    )
    return df


@retry(max_attempts=3, delay_seconds=1.0, exceptions=(OSError,))
def _read_jsonl_parts(pattern: str, name: str) -> pd.DataFrame:
    """Читает партиционированные JSONL-файлы с пропуском повреждённых."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"Файлы источника {name} не найдены по шаблону: {pattern}")

    parts = []
    broken_files = []
    for file_path in files:
        try:
            parts.append(pd.read_json(file_path, lines=True))
        except (UnicodeDecodeError, ValueError) as exc:
            broken_files.append(file_path)
            logger.warning("Пропущен повреждённый файл %s (%s): %s", name, file_path, exc)

    if not parts:
        raise ValueError(f"Не удалось прочитать ни один файл источника {name}.")

    df = pd.concat(parts, ignore_index=True)
    logger.info(
        "%s загружено: %s записей (файлов: %d из %d, пропущено: %d)",
        name,
        f"{len(df):,}",
        len(parts),
        len(files),
        len(broken_files),
    )
    return df


def build_features_from_raw(config: Dict[str, Any]) -> pd.DataFrame:
    """
    Выполняет полный ETL-цикл из сырых данных (CDR, Tickets, Telemetry):
    очистка -> агрегация -> интеграция -> feature engineering -> сохранение features.parquet.
    """
    data_cfg = config["data"]
    raw_dir = data_cfg["raw_dir"]
    ref_date = pd.Timestamp(data_cfg.get("reference_date", "2026-01-01"))
    q_clip = float(data_cfg.get("outlier_quantile", 0.99))

    # 1. Загрузка и очистка CDR
    df_cdr = _read_csv_parts(os.path.join(raw_dir, data_cfg["cdr_glob"]), "CDR")
    df_clean = df_cdr.drop_duplicates().copy()
    df_clean = df_clean.dropna(subset=["subscriber_key"])
    df_clean["node_id"] = df_clean["node_id"].fillna("unknown")
    if "partner_code" in df_clean.columns:
        df_clean["partner_code"] = df_clean["partner_code"].fillna("no_partner")

    df_clean.loc[df_clean["duration_sec"] < 0, "duration_sec"] = 0
    df_clean.loc[df_clean["bytes_down"] < 0, "bytes_down"] = 0

    if 0 < q_clip < 1:
        q_dur = df_clean["duration_sec"].quantile(q_clip)
        q_chg = df_clean["charge"].quantile(q_clip)
        df_clean.loc[df_clean["duration_sec"] > q_dur, "duration_sec"] = q_dur
        df_clean.loc[df_clean["charge"] > q_chg, "charge"] = q_chg

    df_clean["event_ts"] = _parse_mixed_dates(df_clean["event_ts"])
    df_clean["service_type"] = df_clean["service_type"].astype(str).str.lower().str.strip()
    df_clean["direction"] = df_clean["direction"].astype(str).str.lower().str.strip()
    logger.info("CDR после очистки: %s записей", f"{len(df_clean):,}")

    # 2. Загрузка и очистка Tickets
    df_tickets = _read_csv_parts(os.path.join(raw_dir, data_cfg["tickets_glob"]), "Tickets")
    if "ticket_id" in df_tickets.columns and "resolution_code" in df_tickets.columns:
        bad_dup = df_tickets["ticket_id"].duplicated(keep=False) & (
            df_tickets["resolution_code"] == "RC9"
        )
        df_tickets = df_tickets[~bad_dup].copy()
    if "channel" in df_tickets.columns:
        df_tickets["channel"] = df_tickets["channel"].astype(str).str.strip().str.lower()

    tickets_agg = (
        df_tickets.groupby("subscriber_key")
        .agg(
            ticket_count=("ticket_id", "count"),
            main_category=("category", _safe_mode),
            main_channel=("channel", _safe_mode),
        )
        .reset_index()
    )
    logger.info("Агрегировано Tickets: %s абонентов", f"{len(tickets_agg):,}")

    # 3. Загрузка и агрегация Telemetry
    df_telemetry = _read_jsonl_parts(
        os.path.join(raw_dir, data_cfg["telemetry_glob"]), "Telemetry"
    )
    telemetry_agg = (
        df_telemetry.groupby("node_id")
        .agg(
            avg_load=("load_pct", "mean"),
            max_load=("load_pct", "max"),
            avg_error_rate=("error_rate", "mean"),
            max_error_rate=("error_rate", "max"),
            avg_latency=("latency_ms", "mean"),
            avg_temperature=("temperature_c", "mean"),
        )
        .reset_index()
    )
    logger.info("Агрегировано Telemetry: %s узлов", f"{len(telemetry_agg):,}")

    # 4. Агрегация CDR по абоненту
    cdr_agg = (
        df_clean.groupby("subscriber_key")
        .agg(
            total_duration=("duration_sec", "sum"),
            avg_duration=("duration_sec", "mean"),
            total_bytes=("bytes_down", "sum"),
            avg_bytes=("bytes_down", "mean"),
            total_charge=("charge", "sum"),
            avg_charge=("charge", "mean"),
            total_calls=("record_id", "count"),
            first_call=("event_ts", "min"),
            last_call=("event_ts", "max"),
            roaming_share=("roaming_flag", "mean"),
            unique_nodes=("node_id", "nunique"),
            unique_regions=("region_id", "nunique"),
            main_service=("service_type", _safe_mode),
            main_tariff=("tariff_id", _safe_mode),
            main_node=("node_id", _safe_mode),
        )
        .reset_index()
    )
    logger.info("Агрегировано CDR: %s абонентов", f"{len(cdr_agg):,}")

    # 5. Интеграция CDR + Tickets + Telemetry (LEFT JOIN без размножения строк)
    df_merged = cdr_agg.merge(tickets_agg, on="subscriber_key", how="left")
    df_merged["ticket_count"] = df_merged["ticket_count"].fillna(0)
    df_merged["main_category"] = df_merged["main_category"].fillna("no_tickets")
    df_merged["main_channel"] = df_merged["main_channel"].fillna("no_tickets")

    df_merged = df_merged.merge(
        telemetry_agg,
        left_on="main_node",
        right_on="node_id",
        how="left",
    )

    if len(df_merged) != len(cdr_agg):
        raise ValueError(
            f"Нарушение целостности при объединении: было {len(cdr_agg)}, стало {len(df_merged)}"
        )

    # 6. Feature Engineering (retention_contact исключён из-за утечки целевой переменной)
    df_feat = df_merged.copy()
    first_call_dt = pd.to_datetime(df_feat["first_call"])
    last_call_dt = pd.to_datetime(df_feat["last_call"])

    df_feat["first_call_hour"] = first_call_dt.dt.hour
    df_feat["last_call_hour"] = last_call_dt.dt.hour
    df_feat["first_call_day"] = first_call_dt.dt.dayofweek
    df_feat["last_call_day"] = last_call_dt.dt.dayofweek
    df_feat["is_weekend_user"] = df_feat["last_call_day"].isin([5, 6]).astype(int)

    df_feat["active_days"] = (last_call_dt - first_call_dt).dt.days
    df_feat["calls_per_day"] = df_feat["total_calls"] / (df_feat["active_days"] + 1)
    df_feat["bytes_per_call"] = df_feat["total_bytes"] / (df_feat["total_calls"] + 1)
    df_feat["charge_per_call"] = df_feat["total_charge"] / (df_feat["total_calls"] + 1)
    df_feat["duration_per_call"] = df_feat["total_duration"] / (df_feat["total_calls"] + 1)

    # Используем фиксированную reference_date вместо Timestamp.now() для воспроизводимости
    df_feat["days_since_last_call"] = (ref_date - last_call_dt).dt.days

    df_feat["log_total_bytes"] = np.log1p(df_feat["total_bytes"].clip(lower=0))
    df_feat["log_avg_bytes"] = np.log1p(df_feat["avg_bytes"].clip(lower=0))
    df_feat["log_bytes_per_call"] = np.log1p(df_feat["bytes_per_call"].clip(lower=0))

    string_cols = [
        "subscriber_key", "main_node", "node_id",
        "main_service", "main_tariff", "main_category", "main_channel",
    ]
    for col in string_cols:
        if col in df_feat.columns:
            df_feat[col] = df_feat[col].astype(str)

    for col in ["first_call", "last_call", "last_call_dt", "retention_contact"]:
        if col in df_feat.columns:
            df_feat = df_feat.drop(columns=[col])

    # Сохраняем признаки идемпотентно
    features_path = data_cfg["features_path"]
    _atomic_save_table(df_feat, features_path)
    logger.info("Признаки сохранены: %s (%s записей)", features_path, f"{len(df_feat):,}")
    return df_feat


def load_data(config: Dict[str, Any]) -> pd.DataFrame:
    """
    Загружает витрину признаков (или собирает её из сырых данных при необходимости)
    и объединяет с целевой переменной churn_truth.csv.

    Args:
        config: Словарь конфигурации конвейера.

    Returns:
        pd.DataFrame: Объединённый датасет для обучения и оценки.
    """
    data_cfg = config["data"]
    features_path = data_cfg["features_path"]
    churn_path = data_cfg["churn_path"]
    rebuild = bool(data_cfg.get("rebuild_features", False))

    try:
        logger.info("Начало загрузки данных...")

        if rebuild or not os.path.exists(features_path):
            logger.info(
                "Сборка признаков из сырых источников (rebuild=%s, exists=%s)...",
                rebuild,
                os.path.exists(features_path),
            )
            df_feat = build_features_from_raw(config)
        else:
            logger.info("Загрузка готовой витрины признаков: %s", features_path)
            df_feat = _read_table(features_path)
            logger.info("Признаки загружены: %s записей, %d колонок", f"{len(df_feat):,}", len(df_feat.columns))

        if not os.path.exists(churn_path):
            raise FileNotFoundError(f"Файл целевой переменной не найден: {churn_path}")

        df_churn = pd.read_csv(churn_path)
        id_col = config["preprocessing"].get("id_col", "subscriber_key")
        target_col = config["preprocessing"].get("target_col", "churned")

        df_churn[target_col] = df_churn[target_col].astype(int)
        logger.info("Целевая переменная загружена: %s записей", f"{len(df_churn):,}")

        df_model = df_feat.merge(
            df_churn[[id_col, target_col]],
            on=id_col,
            how="inner",
        )
        df_model[target_col] = df_model[target_col].astype(int)

        if "retention_contact" in df_model.columns:
            df_model = df_model.drop(columns=["retention_contact"])
            logger.info("Колонка retention_contact исключена для предотвращения утечки данных.")

        churn_rate = df_model[target_col].mean() * 100
        logger.info(
            "Данные объединены: %s абонентов, доля оттока: %.2f%%",
            f"{len(df_model):,}",
            churn_rate,
        )

        model_data_path = data_cfg.get("model_data_path")
        if model_data_path:
            _atomic_save_table(df_model, model_data_path)
            logger.info("Датасет для модели сохранён: %s", model_data_path)

        return df_model

    except Exception as exc:
        logger.error("Ошибка при загрузке данных: %s", exc)
        raise
