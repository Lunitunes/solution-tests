FROM ollama/ollama:latest

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV EXTRACTION_MODE=llm
ENV OLLAMA_BASE_URL=http://127.0.0.1:11434
ENV OLLAMA_HOST=http://127.0.0.1:11434
ENV OLLAMA_MODEL=llama3.1:8b

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip python3-venv build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

RUN ollama serve > /tmp/ollama-build.log 2>&1 & \
    pid=$!; \
    until ollama list >/dev/null 2>&1; do sleep 1; done; \
    ollama pull llama3.1:8b; \
    kill "$pid"

COPY . /app

ENTRYPOINT []
CMD ["sh"]

# Benchmark mounts. Ollama and the llama3.1:8b model run inside this same container.
# /app/input             read-only source documents
# /app/raw_output        pipeline-native output files
# /app/logs              runtime logs
