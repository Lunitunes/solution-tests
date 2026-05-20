FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir pymupdf pymupdf4llm spacy \
    && python -m spacy download en_core_web_sm

COPY . /app

# Benchmark mounts:
# /app/input             read-only source documents
# /app/raw_output        pipeline-native output files
# /app/logs              runtime logs
