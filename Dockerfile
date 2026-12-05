FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

# libgomp1 необходим для работы LightGBM и XGBoost в slim-образах Debian
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.json main.py load_data.py preprocess.py train_model.py evaluate.py quality.py retry.py tracking.py ./

RUN mkdir -p data/raw data/processed data/reference artifacts/model logs mlflow

CMD ["python", "main.py", "--config", "config.json"]
