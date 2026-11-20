# Архитектурная схема ML-конвейера

## Схема конвейера (Mermaid)

```mermaid
flowchart TD
    subgraph S1["Слой 1. Источники данных (data/)"]
        CDR["raw/cdr/dt=*/cdr.csv<br/>Звонки, трафик, начисления"]
        TKT["raw/tickets/dt=*/tickets.csv<br/>Обращения в поддержку"]
        TEL["raw/telemetry/dt=*/telemetry.jsonl<br/>Нагрузка и ошибки узлов"]
        TRG["reference/churn_truth.csv<br/>Целевая переменная churned"]
    end

    CFG["config.json<br/>Пути, seed, модель, пороги, логи"]

    subgraph S2["Слой 2. Загрузка, очистка и Feature Engineering (load_data.py)"]
        ETL["build_features_from_raw()<br/>Пропуск битых файлов, очистка, агрегация, LEFT JOIN,<br/>исключение retention_contact"]
        FEAT[("data/processed/features.parquet")]
        LOAD["load_data()<br/>INNER JOIN с churn_truth.csv"]
        MDATA[("data/processed/model_data.parquet")]
    end

    subgraph S3["Слой 3. Предобработка и разделение (preprocess.py)"]
        PREP["preprocess()<br/>Stratified Split 60/20/20, проверка утечек,<br/>импутация и StandardScaler (fit только на Train)"]
    end

    subgraph S4["Слой 4. Обучение и оценка (train_model.py, evaluate.py)"]
        TRAIN["train_model()<br/>LightGBM / XGBoost / RF / LogReg<br/>Опционально SMOTE на Train"]
        EVAL["evaluate()<br/>ROC-AUC, PR-AUC, F1, Precision, Recall,<br/>подбор бизнес-порога на Val (FP=500, FN=5000)"]
    end

    subgraph S5["Слой 5. Артефакты и логи (main.py + Docker)"]
        ART[("artifacts/model/<br/>best_model.pkl, scaler.pkl,<br/>features.json, metrics.json,<br/>config_used.json, *.png")]
        VERIFY["verify_saved_artifacts()<br/>Самопроверка загрузки и инференса"]
        LOG[("logs/pipeline.log")]
    end

    CDR --> ETL
    TKT --> ETL
    TEL --> ETL
    ETL --> FEAT
    FEAT --> LOAD
    TRG --> LOAD
    LOAD --> MDATA
    MDATA --> PREP
    PREP --> TRAIN
    PREP --> EVAL
    TRAIN --> EVAL
    EVAL --> ART
    ART --> VERIFY

    CFG -.-> LOAD
    CFG -.-> PREP
    CFG -.-> TRAIN
    CFG -.-> EVAL
    LOAD -.-> LOG
    PREP -.-> LOG
    TRAIN -.-> LOG
    EVAL -.-> LOG
    VERIFY -.-> LOG
```

## Описание слоёв и зависимостей

| Слой | Модуль | Входные данные | Выходные артефакты / хранилище | Ответственность |
|---|---|---|---|---|
| **1. Источники данных** | — | `data/raw/*`, `data/reference/churn_truth.csv` | Сырые партиционированные файлы CSV и JSONL | Хранение неизменяемых сырых данных (CDR, Tickets, Telemetry) и разметки оттока |
| **2. Интеграция и FE** | `load_data.py` | Сырые файлы или `features.parquet` + `churn_truth.csv` | `data/processed/features.parquet`, `data/processed/model_data.parquet` | Отказоустойчивое чтение, очистка аномалий и дублей, агрегация, расчёт 31 числового признака, исключение утечки `retention_contact`, объединение с таргетом |
| **3. Предобработка** | `preprocess.py` | `df_model`, `config.json` | `X_train/val/test`, `y_train/val/test`, `feature_cols`, `scaler` | Стратифицированное разделение 60/20/20, проверка отсутствия пересечения `subscriber_key`, импутация и `StandardScaler` строго по `Train` |
| **4. Обучение** | `train_model.py` | `X_train`, `y_train`, `config.json` | Обученный классификатор (`model`) | Обучение выбранной модели (`lightgbm`, `xgboost`, `random_forest`, `logistic_regression`), опционально `SMOTE`, фиксация `SEED=42` |
| **5. Оценка и артефакты** | `evaluate.py`, `main.py` | `model`, `X_val/test`, `y_val/test`, `scaler` | `artifacts/model/*`, `logs/pipeline.log` | Расчёт метрик, оптимизация бизнес-порога на `Val`, генерация графиков, идемпотентное сохранение артефактов и самопроверка инференса |

## Визуальная схема

Изображение схемы сохранено в файле `architecture.png`.
