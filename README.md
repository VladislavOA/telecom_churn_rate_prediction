# Прогнозирование оттока телеком-абонентов (ML-конвейер)

Модульный, конфигурируемый и воспроизводимый ML-конвейер для прогнозирования оттока телеком-абонентов, рефакторизованный из серии исследовательских ноутбуков (профилирование, очистка, интеграция данных, Feature Engineering, моделирование, подбор гиперпараметров, бизнес-порог и деплой в Docker).

## 1. Описание задачи

**Бизнес-цель:** заблаговременно выявлять абонентов с высоким риском оттока (`churned = 1`), чтобы запускать проактивные кампании удержания и минимизировать финансовые потери.

**Источники данных:**
- **CDR** (`data/raw/cdr/dt=*/cdr.csv`) — детализация вызовов, трафика и начислений (87 дней, ~8.89 млн записей).
- **Tickets** (`data/raw/tickets/dt=*/tickets.csv`) — обращения абонентов в службу поддержки (~133.5 тыс. записей).
- **Telemetry** (`data/raw/telemetry/dt=*/telemetry.jsonl`) — нагрузка, задержки, температура и уровень ошибок сетевых узлов (~1.78 млн записей).
- **Churn Truth** (`data/reference/churn_truth.csv`) — разметка целевой переменной `churned` (доля оттока ~10.35%).

**Ключевые результаты моделей (на тестовой выборке из 39 702 абонентов):**

| Модель | Test ROC-AUC | Test F1 (порог 0.5) | Precision | Recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9698 | 0.7089 | 0.5840 | 0.9017 |
| Random Forest | 0.9737 | 0.7214 | 0.5956 | 0.9146 |
| XGBoost | 0.9788 | 0.7914 | 0.8222 | 0.7628 |
| **LightGBM (tuned, по умолчанию)** | **0.9791** | **0.7991** | **0.8223** | **0.7771** |

При оптимизации бизнес-порога (стоимость FP = 500 руб., стоимость FN = 5 000 руб.) оптимальный порог составляет `0.1`, что повышает Recall до `0.9326` и снижает общую стоимость ошибок с 4.93 млн руб. до 2.80 млн руб.

## 2. Структура репозитория

```text
telecom_churn_pipeline/
├── main.py                 # Единая точка входа (run_pipeline + самопроверка)
├── load_data.py            # Загрузка, очистка, ETL из сырых данных и объединение с таргетом
├── preprocess.py           # Стратифицированное разделение 60/20/20, проверка утечек, StandardScaler
├── train_model.py          # Обучение модели (LightGBM, XGBoost, RandomForest, LogisticRegression)
├── evaluate.py             # Расчёт метрик, бизнес-порог, графики, идемпотентное сохранение артефактов
├── config.json             # Все параметры конвейера, пути и гиперпараметры
├── requirements.txt        # Зависимости Python
├── Dockerfile              # Контейнеризация конвейера
├── .dockerignore           # Исключения для контекста сборки Docker
├── architecture.md         # Описание архитектуры и Mermaid-схема
├── architecture.png        # Графическая архитектурная схема конвейера
├── refactoring_report.md   # Отчёт по рефакторингу проекта
└── README.md               # Документация проекта
```

## 3. Установка зависимостей

Требуется Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate       # Windows

pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Подготовка данных и запуск конвейера

Разместите данные в директории `data/` согласно `config.json`:
- Быстрый режим (из готовой витрины): `data/processed/features.parquet` и `data/reference/churn_truth.csv`.
- Полный режим из сырых файлов: распакуйте `raw.zip` в `data/` (`data/raw/cdr/...`, `data/raw/tickets/...`, `data/raw/telemetry/...`, `data/reference/churn_truth.csv`). Если `features.parquet` отсутствует или в `config.json` задано `"rebuild_features": true`, конвейер автоматически выполнит полный ETL.

### Локальный запуск

```bash
python main.py --config config.json
```

Сменить алгоритм (`lightgbm`, `xgboost`, `random_forest`, `logistic_regression`) или гиперпараметры можно в `config.json` без изменения кода.

### Запуск в Docker

```bash
# 1. Сборка образа
docker build -t telecom-churn-pipeline:latest .

# 2. Запуск контейнера с монтированием данных, артефактов и логов
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/artifacts:/app/artifacts" \
  -v "$(pwd)/logs:/app/logs" \
  telecom-churn-pipeline:latest
```

При необходимости передать альтернативный конфиг:

```bash
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/artifacts:/app/artifacts" \
  -v "$(pwd)/logs:/app/logs" \
  -v "$(pwd)/custom_config.json:/app/config.json:ro" \
  telecom-churn-pipeline:latest
```

## 5. Перечень артефактов

После выполнения конвейера формируются следующие файлы:

| Артефакт | Путь | Описание |
|---|---|---|
| Витрина признаков | `data/processed/features.parquet` | Агрегированные признаки по абонентам (создаётся при ETL из сырых данных) |
| Итоговый датасет | `data/processed/model_data.parquet` | Витрина признаков, объединённая с целевой переменной `churned` |
| Обученная модель | `artifacts/model/best_model.pkl` | Сериализованная модель (`joblib`) |
| Масштабировщик | `artifacts/model/scaler.pkl` | Обученный на `Train` объект `StandardScaler` |
| Список признаков | `artifacts/model/features.json` | Упорядоченный перечень признаков для инференса |
| Метрики качества | `artifacts/model/metrics.json` | ROC-AUC, PR-AUC, F1, Precision, Recall, матрицы ошибок, бизнес-порог и стоимость |
| Снимок конфига | `artifacts/model/config_used.json` | Копия `config.json`, использованная в запуске |
| ROC-кривая | `artifacts/model/roc_curve.png` | График ROC-кривой на тестовой выборке |
| Анализ порогов | `artifacts/model/threshold_analysis.png` | График зависимости бизнес-стоимости ошибок от порога |
| Важность признаков | `artifacts/model/feature_importance.png` | Топ-10 наиболее значимых признаков модели |
| Журнал выполнения | `logs/pipeline.log` | Полные логи работы всех этапов и самопроверки |
