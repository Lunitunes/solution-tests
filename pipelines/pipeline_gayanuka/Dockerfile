FROM ollama/ollama:latest

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
ENV OLLAMA_HOST=http://127.0.0.1:11434

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip python3-venv build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

RUN pip install --no-cache-dir pymupdf ollama

RUN ollama serve > /tmp/ollama-build.log 2>&1 & \
    pid=$!; \
    until ollama list >/dev/null 2>&1; do sleep 1; done; \
    ollama pull llama3; \
    kill "$pid"

# This Dockerfile is built with the repository root as context so imports like
# pipelines.pipeline_gayanuka.main continue to work without modifying code.
COPY pipelines /app/pipelines
COPY pipelines/pipeline_gayanuka/fixed_short.json /app/fixed_short.json

ENTRYPOINT []
CMD ["sh"]

# Benchmark mounts. Ollama and the llama3 model run inside this same container.
# /app/input             read-only source documents
# /app/raw_output        pipeline-native output files
# /app/logs              runtime logs
