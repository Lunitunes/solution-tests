FROM ollama/ollama:latest

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/pipelines/pipeline_ishank/src:/app
ENV OLLAMA_HOST=http://127.0.0.1:11434

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip python3-venv build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

RUN pip install --no-cache-dir pdfplumber requests

RUN ollama serve > /tmp/ollama-build.log 2>&1 & \
    pid=$!; \
    until ollama list >/dev/null 2>&1; do sleep 1; done; \
    ollama pull llama3.2; \
    kill "$pid"

# Built with repository root as context so the benchmark command can run the
# existing script path without changing Ishank's pipeline files.
COPY pipelines/pipeline_ishank /app/pipelines/pipeline_ishank

ENTRYPOINT []
CMD ["sh"]

# Benchmark mounts. Ollama and the llama3.2 model run inside this same container.
# /app/input             read-only source documents
# /app/raw_output        pipeline-native output files
# /app/logs              runtime logs
