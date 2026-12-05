# Прогнозирование оттока телеком-абонентов (ML-конвейер)

Модульный, конфигурируемый и воспроизводимый ML-конвейер для прогнозирования оттока телеком-абонентов, рефакторизованный из серии исследовательских ноутбуков (профилирование, очистка, интеграция данных, Feature Engineering, моделирование, подбор гиперпараметров, бизнес-порог и деплой в Docker).

## 1. Описание задачи

**Бизнес-цель:** заблаговременно выявлять абонентов с высоким риском оттока (`churned = 1`), чтобы запускать проактивные кампании удержания и минимизировать финансовые потери.

**Источники данных:**
- **CDR** (`data/raw/cdr/dt=*/cdr.csv`) — детализация вызовов, трафика и начислений (87 дней, ~8.89 млн записей).
- **Tickets** (`data/raw/tickets/dt=*/tickets.csv`) — обращения абонентов в службу поддержки (~133.5 тыс. записей).
- **Telemetry** (`data/raw/telemetry/dt=*/telemetry.jsonl`) — нагрузка, задержки, температура и уровень ошибок сетевых узлов (~1.78 млн записей).
- **Churn Truth** (`data/reference/churn_truth.csv`) — разметка целевой переменной `churned` (доля оттока ~10.35%).

## 2. Структура репозитория

```text
telecom_churn_pipeline/
├── main.py                 # Единая точка входа (run_pipeline + самопроверка)
├── load_data.py            # Загрузка, очистка, ETL из сырых данных и объединение с таргетом
├── preprocess.py           # Стратифицированное разделение 60/20/20, проверка утечек, StandardScaler
├── train_model.py          # Обучение модели (LightGBM, XGBoost, RandomForest, LogisticRegression)
├── evaluate.py             # Расчёт метрик, бизнес-порог, графики, идемпотентное сохранение артефактов
├── quality.py              # Pandera quality gates входного датасета
├── retry.py                # Повтор transient I/O-операций с exponential backoff
├── tracking.py             # Логирование запусков в MLflow
├── test_pipeline.py        # Unit- и data-тесты pipeline
├── config.json             # Все параметры конвейера, пути и гиперпараметры
├── requirements.txt        # Зависимости Python
├── requirements-dev.txt    # pytest, DVC и инструменты подготовки презентации
├── Dockerfile              # Контейнеризация конвейера
├── .dockerignore           # Исключения для контекста сборки Docker
├── docker-compose.yml      # Pipeline, PostgreSQL и Metabase
├── .github/workflows/ci.yml # Тесты и сборка Docker в GitHub Actions
├── architecture.md         # Описание архитектуры и Mermaid-схема
├── architecture.png        # Графическая архитектурная схема конвейера
├── presentation.pptx       # Шесть слайдов для защиты проекта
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
pip install -r requirements-dev.txt
```

В `requirements-dev.txt` включены инструменты тестирования и DVC. MLflow использует локальную SQLite-базу `mlflow.db`.

### Тесты и контроль качества

```bash
python -m pytest -q
```

Тесты проверяют обработку пропусков и бесконечных значений при предобработке, повторное сохранение артефактов, схему входных данных, quality gates и экспоненциальные retries. Перед разделением выборки конвейер проверяет наличие ключа абонента, бинарность `churned` и отсутствие отрицательных значений в счётчиках и длительности.

## 4. Версионирование данных с DVC

В Git хранятся DVC-файлы-указатели, а сами наборы данных остаются в DVC-кэше/на настроенном remote:

```bash
# Для первой публикации DVC snapshot добавьте указатели в Git:
git add .dvc .dvcignore .gitignore data/processed/features.parquet.dvc data/reference/churn_truth.csv.dvc
git commit -m "Track training data with DVC"
# Администратор проекта/каждый участник настраивает выданный общий remote:
dvc remote add -d storage <URL_или_путь_к_хранилищу> --local
# Первая публикация данных:
dvc push
```

Для нового checkout после настройки того же remote:

```bash
dvc remote add -d storage <URL_или_путь_к_хранилищу> --local
dvc pull
```

Чтобы обновить снапшот данных:

```bash
# Для обновления данных:
dvc add data/processed/features.parquet data/reference/churn_truth.csv
git add data/processed/features.parquet.dvc data/reference/churn_truth.csv.dvc
dvc push
```

Общий remote и его credentials не предоставлены вместе с проектом, поэтому укажите выданный команде адрес хранилища. Не добавляйте секреты или пользовательские credentials в Git; параметры подключения храните локально через `dvc remote modify --local`.
Текущий DVC snapshot содержит `data/processed/features.parquet` и `data/reference/churn_truth.csv`.

## 5. Подготовка данных и запуск конвейера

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

### Docker Compose (конвейер, PostgreSQL и Metabase)

После `dvc pull` запустите стек:

```bash
docker compose up --build
```

Пайплайн выполнится как одноразовый сервис; PostgreSQL и Metabase останутся запущенными. Metabase доступен на `http://localhost:3000`. PostgreSQL используется как хранилище Metabase, а MLflow tracking по умолчанию сохраняется в `mlflow/mlflow.db`. Учётные данные Compose предназначены только для локального демо и должны быть заменены при развёртывании.

## 6. CI/CD

GitHub Actions workflow `.github/workflows/ci.yml` запускается при push и pull request, устанавливает зависимости, выполняет `pytest` и собирает Docker-образ. Секреты и реальные наборы данных в CI не требуются.

## 7. Перечень артефактов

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

| Эксперименты MLflow | `mlflow.db` | Локальная SQLite-база параметров и метрик запусков |

## 8. Архитектура

```mermaid
flowchart LR
  RAW["CDR / Tickets / Telemetry"] --> ETL["ETL + feature engineering"]
  TRUTH["Churn labels"] --> JOIN["Merge + data quality gates"]
  ETL --> JOIN
  JOIN --> PREP["Stratified split + preprocessing"]
  PREP --> TRAIN["Model training"]
  TRAIN --> EVAL["Validation threshold + test metrics"]
  EVAL --> ART["Model, scaler, metrics, plots"]
  ART --> TRACK["MLflow (SQLite)"]
  DVC["DVC data pointers / remote"] -. versions .-> ETL
  CI["GitHub Actions: pytest + Docker build"] -. validates .-> PREP
  COMPOSE["Docker Compose: pipeline + PostgreSQL + Metabase"] -. runs .-> TRAIN
```

Расширенная схема и описание слоёв: [architecture.md](architecture.md). PNG-версия основного конвейера: [architecture.png](architecture.png).

## 9. Результаты текущей модели

Зафиксированный запуск LightGBM (seed 42) на тестовой выборке: ROC-AUC **0.9791**, PR-AUC **0.8804**, F1 при пороге 0.5 **0.7994**. Бизнес-порог 0.1 уменьшил оценочную стоимость ошибок на тестовой выборке с **4,923,500** до **2,808,500** руб.; он был выбран только по validation.

## 10. Материалы защиты

Шестислайдовая презентация: [presentation.pptx](presentation.pptx). В ней представлены титул, постановка задачи, архитектура и стек, результаты, надёжность/эксплуатация, ограничения и выводы.
