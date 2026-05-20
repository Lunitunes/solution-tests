# Docker Benchmark Harness

This harness compares heterogeneous Python extraction pipelines without rewriting their internals. Each pipeline gets its own Docker image, the same mounted input dataset, fixed Docker CPU/memory/GPU limits, per-run logs, resource samples from `docker stats` and `nvidia-smi`, raw pipeline outputs, and aggregate comparison files.

## Layout

```text
inputs/source_docs/
logs/
outputs/
pipelines/
benchmark_config.json
run_benchmark.py
monitor_container.py
benchmark_results/
```

## Add a Pipeline

1. Put the pipeline code under `pipelines/<pipeline_name>/` or point the config at its existing folder.
2. Add a Dockerfile for that pipeline. The Dockerfile should install only that pipeline's dependencies and set a working directory that matches its command.
3. Add an entry to `benchmark_config.json`:

```json
{
  "name": "pipeline_matt",
  "enabled": true,
  "path": "pipelines/pipeline_Matt",
  "image": "benchmark-pipeline-matt:latest",
  "build_context": "pipelines/pipeline_Matt",
  "dockerfile": "Dockerfile",
  "command": "python run.py --input /app/input --output /app/raw_output",
  "environment": {},
  "expected_raw_output_location": "/app/raw_output"
}
```

The runner mounts:

- `inputs/source_docs` to `/app/input` as read-only
- `outputs/<pipeline>/run_<n>/raw_output` to `/app/raw_output`
- `logs/<pipeline>/run_<n>` to `/app/logs`

Use the container paths in your command so every pipeline can keep its own internal entry point.

## Run the Benchmark

Enable at least one pipeline in `benchmark_config.json`, then run:

```bash
./run-benchmark.sh
```

or:

```bash
python run_benchmark.py --runs 3
```

Build all enabled pipeline images without running benchmarks:

```bash
python run_benchmark.py --build-only
```

Useful options:

- `--config path/to/config.json`
- `--runs N`
- `--skip-build` to use existing Docker images
- `--build-only` to build enabled Docker images and exit

Each Docker run uses the configured limits, for example `--cpus 4`, `--memory 10g`, and `--gpus all`.

GPU support requires Docker to be configured with NVIDIA GPU container support
on the host. If Docker cannot see the GPU, set `"gpus": "none"` in
`benchmark_config.json` or remove the field.

When GPU support is enabled, the harness also samples host NVIDIA GPU metrics
with `nvidia-smi` while each benchmark container is running. Because runs are
sequential, these samples correspond to the active benchmark container unless
other GPU workloads are running on the host at the same time.

LLM-backed pipelines are configured to run Ollama inside the same Docker
container as the pipeline. Their Dockerfiles pull the required model at image
build time, then the benchmark command starts `ollama serve` inside the
container before running extraction. This means Docker runtime metrics include
both the pipeline code and the LLM process.

## Results

Per run:

- `logs/<pipeline>/run_<n>/resource_usage.csv`
- `logs/<pipeline>/run_<n>/gpu_usage.csv` when `"gpus"` is enabled
- `logs/<pipeline>/run_<n>/runtime.json`
- `logs/<pipeline>/run_<n>/stdout.log`
- `logs/<pipeline>/run_<n>/stderr.log`
- `outputs/<pipeline>/run_<n>/raw_output/`
- `outputs/<pipeline>/run_<n>/summary_metrics.json`

Final comparison:

- `benchmark_results/comparison_summary.csv`
- `benchmark_results/comparison_summary.json`

The comparison includes runtime, exit code, success, peak/average memory,
peak/average CPU, peak/average GPU utilization, peak/average GPU memory,
peak/average GPU power draw, and raw output file counts/bytes.

## Fairness Limitations

This harness standardizes Docker runtime limits and input/output handling, but it cannot make every pipeline scientifically equivalent. Watch for:

- external API usage, latency, quotas, and provider-side model changes
- different model sizes or embedding models
- cached models, indexes, embeddings, or downloaded artifacts
- GPU usage from other host processes. The harness samples whole-GPU
  `nvidia-smi` metrics during each sequential run, so close unrelated GPU
  workloads for clean measurements.
- internet access differences during runs
- different chunking, filtering, prompting, or deduplication strategies
- warm-start effects between repeated runs

For stricter comparisons, pin dependency versions, pre-download models consistently, disable or standardize network access, clear caches between runs, and document any APIs or GPUs used.
