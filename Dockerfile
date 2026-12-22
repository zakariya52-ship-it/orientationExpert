FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && \
    rm -rf /var/lib/apt/lists/*

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=600 --retries=15 pyarrow numpy pandas

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=300 --retries=10 -r requirements.txt

COPY . .
RUN mkdir -p logs

EXPOSE 8000 8501

CMD ["uvicorn", "src.service.service:app", "--host", "0.0.0.0", "--port", "8000"]