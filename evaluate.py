"""Модуль оценки качества модели, подбора бизнес-порога и идемпотентного сохранения артефактов."""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


def _find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: List[float],
    cost_fp: float,
    cost_fn: float,
) -> Tuple[float, pd.DataFrame]:
    """Подбирает порог классификации, минимизирующий бизнес-стоимость ошибок."""
    rows = []
    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        total_cost = float(fp * cost_fp + fn * cost_fn)
        rows.append(
            {
                "threshold": float(thresh),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "tn": int(tn),
                "total_cost": total_cost,
            }
        )

    df_thresholds = pd.DataFrame(rows)
    best_idx = df_thresholds["total_cost"].idxmin()
    best_threshold = float(df_thresholds.loc[best_idx, "threshold"])
    return best_threshold, df_thresholds


def _save_plots(
    model: Any,
    feature_cols: List[str],
    y_test: np.ndarray,
    y_test_proba: np.ndarray,
    df_thresholds: pd.DataFrame,
    best_threshold: float,
    config: Dict[str, Any],
) -> None:
    """Генерирует и идемпотентно сохраняет графики ROC-кривой, порога и важности признаков."""
    art_cfg = config["artifacts"]
    model_dir = Path(art_cfg["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)

    # 1. ROC-кривая
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)
    auc_val = roc_auc_score(y_test, y_test_proba)
    roc_path = model_dir / art_cfg.get("roc_plot_name", "roc_curve.png")

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f"{config['model']['type']} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random (AUC = 0.5)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC-кривая модели на Test")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(roc_path, dpi=150)
    plt.close()
    logger.info("График ROC-кривой сохранён: %s", roc_path)

    # 2. Стоимость ошибок от порога
    thresh_path = model_dir / art_cfg.get("threshold_plot_name", "threshold_analysis.png")
    plt.figure(figsize=(8, 5))
    plt.plot(
        df_thresholds["threshold"],
        df_thresholds["total_cost"],
        marker="o",
        linewidth=2,
        color="#7B2FBE",
    )
    plt.axvline(
        x=best_threshold,
        color="red",
        linestyle="--",
        label=f"Оптимальный порог: {best_threshold:.2f}",
    )
    plt.xlabel("Порог отсечения")
    plt.ylabel("Стоимость ошибок, руб.")
    plt.title("Зависимость стоимости ошибок от порога (Validation)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(thresh_path, dpi=150)
    plt.close()
    logger.info("График анализа порогов сохранён: %s", thresh_path)

    # 3. Важность признаков (для древовидных моделей)
    if hasattr(model, "feature_importances_"):
        imp_path = model_dir / art_cfg.get("importance_plot_name", "feature_importance.png")
        imp_df = (
            pd.DataFrame({"feature": feature_cols, "importance": model.feature_importances_})
            .sort_values("importance", ascending=False)
            .head(10)
            .sort_values("importance", ascending=True)
        )
        plt.figure(figsize=(9, 6))
        plt.barh(imp_df["feature"], imp_df["importance"], color="#4C72B0")
        plt.xlabel("Feature importance")
        plt.title("Топ-10 важных признаков модели")
        plt.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig(imp_path, dpi=150)
        plt.close()
        logger.info("График важности признаков сохранён: %s", imp_path)


def evaluate(
    model: Any,
    X_val: Any,
    y_val: np.ndarray,
    X_test: Any,
    y_test: np.ndarray,
    config: Dict[str, Any],
    feature_cols: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Оценивает модель на Validation и Test, подбирает оптимальный бизнес-порог на Validation
    (без утечки тестовых меток) и рассчитывает итоговые метрики на Test.

    Returns:
        dict: Словарь с метриками качества и бизнес-стоимостью.
    """
    eval_cfg = config["evaluation"]
    default_thresh = float(eval_cfg.get("default_threshold", 0.5))
    cost_fp = float(eval_cfg.get("cost_fp", 500))
    cost_fn = float(eval_cfg.get("cost_fn", 5000))
    thresholds = eval_cfg.get("thresholds", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

    logger.info("Оценка модели на Validation и Test...")
    y_val_proba = model.predict_proba(X_val)[:, 1]
    y_test_proba = model.predict_proba(X_test)[:, 1]

    # Подбираем бизнес-порог на Validation (чтобы не подгонять порог под Test)
    best_threshold, df_val_thresholds = _find_optimal_threshold(
        y_val, y_val_proba, thresholds, cost_fp, cost_fn
    )

    # Метрики на Test при стандартном пороге (0.5)
    y_test_pred_default = (y_test_proba >= default_thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred_default, labels=[0, 1]).ravel()

    # Метрики на Test при оптимальном бизнес-пороге
    y_test_pred_opt = (y_test_proba >= best_threshold).astype(int)
    tn_opt, fp_opt, fn_opt, tp_opt = confusion_matrix(y_test, y_test_pred_opt, labels=[0, 1]).ravel()
    test_cost_default = float(fp * cost_fp + fn * cost_fn)
    test_cost_opt = float(fp_opt * cost_fp + fn_opt * cost_fn)

    metrics: Dict[str, Any] = {
        "model_type": config["model"]["type"],
        "val_roc_auc": float(roc_auc_score(y_val, y_val_proba)),
        "test_roc_auc": float(roc_auc_score(y_test, y_test_proba)),
        "test_pr_auc": float(average_precision_score(y_test, y_test_proba)),
        "default_threshold": default_thresh,
        "test_f1": float(f1_score(y_test, y_test_pred_default, zero_division=0)),
        "test_precision": float(precision_score(y_test, y_test_pred_default, zero_division=0)),
        "test_recall": float(recall_score(y_test, y_test_pred_default, zero_division=0)),
        "confusion_matrix_default": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        },
        "test_cost_default": test_cost_default,
        "optimal_threshold": best_threshold,
        "test_f1_optimal": float(f1_score(y_test, y_test_pred_opt, zero_division=0)),
        "test_precision_optimal": float(precision_score(y_test, y_test_pred_opt, zero_division=0)),
        "test_recall_optimal": float(recall_score(y_test, y_test_pred_opt, zero_division=0)),
        "confusion_matrix_optimal": {
            "tn": int(tn_opt), "fp": int(fp_opt), "fn": int(fn_opt), "tp": int(tp_opt),
        },
        "test_cost_optimal": test_cost_opt,
        "cost_fp": cost_fp,
        "cost_fn": cost_fn,
    }

    logger.info(
        "Результаты — Val ROC-AUC: %.4f | Test ROC-AUC: %.4f | F1@0.5: %.4f | "
        "Оптимальный порог: %.2f (Recall: %.4f, Стоимость на Test: %,.0f руб.)",
        metrics["val_roc_auc"],
        metrics["test_roc_auc"],
        metrics["test_f1"],
        best_threshold,
        metrics["test_recall_optimal"],
        test_cost_opt,
    )

    if eval_cfg.get("save_plots", True) and feature_cols is not None:
        _save_plots(
            model=model,
            feature_cols=feature_cols,
            y_test=y_test,
            y_test_proba=y_test_proba,
            df_thresholds=df_val_thresholds,
            best_threshold=best_threshold,
            config=config,
        )

    return metrics


def _atomic_write_json(payload: Any, path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def _atomic_write_joblib(obj: Any, path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(obj, tmp_path)
    os.replace(tmp_path, path)


def save_artifacts(
    model: Any,
    scaler: Any,
    feature_cols: List[str],
    metrics: Dict[str, Any],
    config: Dict[str, Any],
) -> Dict[str, str]:
    """
    Сохраняет артефакты идемпотентно: очищает старые версии и атомарно записывает новые.

    Returns:
        dict: Пути к сохранённым артефактам.
    """
    art_cfg = config["artifacts"]
    model_dir = Path(art_cfg["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)

    artifact_paths = {
        "model": model_dir / art_cfg["model_name"],
        "scaler": model_dir / art_cfg["scaler_name"],
        "features": model_dir / art_cfg["features_name"],
        "metrics": model_dir / art_cfg["metrics_name"],
        "config": model_dir / art_cfg.get("config_snapshot_name", "config_used.json"),
    }

    # Удаляем устаревшие файлы перед записью для чистоты состояния
    for name, path in artifact_paths.items():
        if path.exists():
            path.unlink()
            logger.info("Удалён старый артефакт (%s): %s", name, path)

    _atomic_write_joblib(model, artifact_paths["model"])
    _atomic_write_joblib(scaler, artifact_paths["scaler"])
    _atomic_write_json(feature_cols, artifact_paths["features"])
    _atomic_write_json(metrics, artifact_paths["metrics"])
    _atomic_write_json(config, artifact_paths["config"])

    logger.info("Все артефакты идемпотентно сохранены в %s", model_dir)
    return {k: str(v) for k, v in artifact_paths.items()}
