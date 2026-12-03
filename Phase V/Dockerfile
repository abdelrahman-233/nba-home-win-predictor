FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    NBA_DATA_DIR=/data \
    NBA_SEED_CSV=/app/seed/history_games.csv \
    NBA_CLIENT_DIR=/app/client

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server/app ./app
COPY client ./client
COPY data/seed ./seed

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/health', timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
