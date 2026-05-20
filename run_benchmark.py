#!/usr/bin/env python3
"""Docker-based benchmark runner for heterogeneous extraction pipelines."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def run_command(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False
    )


def require_success(result: subprocess.CompletedProcess[str], context: str) -> None:
    if result.returncode != 0:
        details = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"{context} failed with exit code {result.returncode}: {details}")


def build_image(pipeline: dict[str, Any]) -> None:
    image = pipeline["image"]
    build_context = resolve_path(pipeline.get("build_context", pipeline.get("path", ".")))
    dockerfile = Path(pipeline.get("dockerfile", "Dockerfile"))
    dockerfile_path = dockerfile if dockerfile.is_absolute() else build_context / dockerfile

    if not build_context.exists():
        raise FileNotFoundError(f"Build context does not exist: {build_context}")
    if not dockerfile_path.exists():
        raise FileNotFoundError(f"Dockerfile does not exist: {dockerfile_path}")

    args = ["docker", "build", "-t", image, "-f", str(dockerfile_path), str(build_context)]
    print(f"Building {image} from {dockerfile_path}")
    require_success(run_command(args), f"docker build for {pipeline['name']}")


def docker_mount(host: Path, container: str, read_only: bool = False) -> str:
    suffix = ":ro" if read_only else ""
    return f"{host}:{container}{suffix}"


def docker_run_args(
    pipeline: dict[str, Any],
    config: dict[str, Any],
    container_name: str,
    input_dir: Path,
    raw_dir: Path,
    log_dir: Path
) -> list[str]:
    resources = config.get("resources", {})
    container_paths = config.get("container_paths", {})
    args = [
        "docker",
        "run",
        "-d",
        "--name",
        container_name,
        "--cpus",
        str(resources.get("cpus", "2")),
        "--memory",
        str(resources.get("memory", "4g")),
    ]

    gpus = resources.get("gpus")
    if gpus and str(gpus).lower() not in {"none", "false", "0"}:
        args.extend(["--gpus", str(gpus)])

    args.extend([
        "-v",
        docker_mount(input_dir, container_paths.get("input", "/app/input"), read_only=True),
        "-v",
        docker_mount(raw_dir, container_paths.get("raw_output", "/app/raw_output")),
    ])

    args.extend([
        "-v",
        docker_mount(log_dir, container_paths.get("logs", "/app/logs"))
    ])

    for key, value in pipeline.get("environment", {}).items():
        args.extend(["-e", f"{key}={value}"])

    for extra_arg in pipeline.get("docker_args", []):
        args.append(str(extra_arg))

    args.extend([pipeline["image"], "sh", "-lc", pipeline["command"]])
    return args


def start_monitor(container_name: str, resource_csv: Path, interval: float) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            sys.executable,
            str(PROJECT_ROOT / "monitor_container.py"),
            "--container",
            container_name,
            "--output",
            str(resource_csv),
            "--interval",
            str(interval)
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True
    )


def gpu_enabled(config: dict[str, Any]) -> bool:
    gpus = config.get("resources", {}).get("gpus")
    return bool(gpus) and str(gpus).lower() not in {"none", "false", "0"}


def start_gpu_monitor(container_name: str, gpu_csv: Path, interval: float) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            sys.executable,
            str(PROJECT_ROOT / "monitor_gpu.py"),
            "--container",
            container_name,
            "--output",
            str(gpu_csv),
            "--interval",
            str(interval)
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True
    )


def collect_container_logs(container_name: str, log_dir: Path) -> None:
    with (log_dir / "stdout.log").open("w", encoding="utf-8") as stdout_handle:
        subprocess.run(
            ["docker", "logs", container_name],
            stdout=stdout_handle,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False
        )

    with (log_dir / "stderr.log").open("w", encoding="utf-8") as stderr_handle:
        subprocess.run(
            ["docker", "logs", container_name],
            stdout=subprocess.DEVNULL,
            stderr=stderr_handle,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False
        )


def remove_container(container_name: str) -> None:
    subprocess.run(
        ["docker", "rm", "-f", container_name],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False
    )


def wait_for_container(container_name: str) -> int:
    result = run_command(["docker", "wait", container_name])
    require_success(result, f"docker wait for {container_name}")
    return int(result.stdout.strip())


def summarize_raw_outputs(raw_dir: Path) -> dict[str, int]:
    files = [path for path in raw_dir.rglob("*") if path.is_file()]
    json_files = [path for path in files if path.suffix.lower() == ".json"]
    total_bytes = sum(path.stat().st_size for path in files)
    return {
        "raw_output_files": len(files),
        "raw_output_json_files": len(json_files),
        "raw_output_bytes": total_bytes
    }


def summarize_resources(resource_csv: Path) -> dict[str, float]:
    cpu_samples: list[float] = []
    memory_samples: list[float] = []

    if not resource_csv.exists():
        return {
            "peak_memory_mb": 0.0,
            "average_memory_mb": 0.0,
            "peak_cpu_percent": 0.0,
            "average_cpu_percent": 0.0
        }

    with resource_csv.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                cpu_samples.append(float(row.get("cpu_percent") or 0))
                memory_samples.append(float(row.get("memory_usage") or 0) / (1024 * 1024))
            except ValueError:
                continue

    return {
        "peak_memory_mb": max(memory_samples, default=0.0),
        "average_memory_mb": sum(memory_samples) / len(memory_samples) if memory_samples else 0.0,
        "peak_cpu_percent": max(cpu_samples, default=0.0),
        "average_cpu_percent": sum(cpu_samples) / len(cpu_samples) if cpu_samples else 0.0
    }


def summarize_gpu(gpu_csv: Path) -> dict[str, float]:
    utilization_samples: list[float] = []
    memory_samples: list[float] = []
    power_samples: list[float] = []

    if not gpu_csv.exists():
        return {
            "peak_gpu_percent": 0.0,
            "average_gpu_percent": 0.0,
            "peak_gpu_memory_mb": 0.0,
            "average_gpu_memory_mb": 0.0,
            "peak_gpu_power_watts": 0.0,
            "average_gpu_power_watts": 0.0
        }

    with gpu_csv.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("gpu_index") == "error":
                continue
            try:
                utilization_samples.append(float(row.get("gpu_utilization_percent") or 0))
                memory_samples.append(float(row.get("gpu_memory_used_mb") or 0))
                power_samples.append(float(row.get("gpu_power_draw_watts") or 0))
            except ValueError:
                continue

    return {
        "peak_gpu_percent": max(utilization_samples, default=0.0),
        "average_gpu_percent": sum(utilization_samples) / len(utilization_samples) if utilization_samples else 0.0,
        "peak_gpu_memory_mb": max(memory_samples, default=0.0),
        "average_gpu_memory_mb": sum(memory_samples) / len(memory_samples) if memory_samples else 0.0,
        "peak_gpu_power_watts": max(power_samples, default=0.0),
        "average_gpu_power_watts": sum(power_samples) / len(power_samples) if power_samples else 0.0
    }


def reset_directory(path: Path) -> None:
    """Remove and recreate a benchmark-owned run directory."""
    resolved = path.resolve()
    if PROJECT_ROOT not in resolved.parents:
        raise RuntimeError(f"Refusing to reset directory outside project root: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True, exist_ok=True)


def run_pipeline_once(
    pipeline: dict[str, Any],
    config: dict[str, Any],
    run_number: int,
    input_dir: Path,
    outputs_dir: Path,
    logs_dir: Path
) -> dict[str, Any]:
    pipeline_name = pipeline["name"]
    run_name = f"run_{run_number}"
    run_output_dir = outputs_dir / pipeline_name / run_name
    raw_dir = run_output_dir / "raw_output"
    run_log_dir = logs_dir / pipeline_name / run_name

    reset_directory(run_output_dir)
    reset_directory(run_log_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    run_log_dir.mkdir(parents=True, exist_ok=True)

    container_name = f"benchmark_{pipeline_name}_{run_number}_{int(time.time())}"
    resource_csv = run_log_dir / "resource_usage.csv"
    gpu_csv = run_log_dir / "gpu_usage.csv"
    monitor_interval = float(config.get("monitoring", {}).get("sample_interval_seconds", 1))

    started_at = utc_now()
    start = time.perf_counter()
    monitor_process: subprocess.Popen[str] | None = None
    gpu_monitor_process: subprocess.Popen[str] | None = None
    exit_code = -1

    try:
        run_result = run_command(
            docker_run_args(pipeline, config, container_name, input_dir, raw_dir, run_log_dir)
        )
        require_success(run_result, f"docker run for {pipeline_name}")
        monitor_process = start_monitor(container_name, resource_csv, monitor_interval)
        if gpu_enabled(config):
            gpu_monitor_process = start_gpu_monitor(container_name, gpu_csv, monitor_interval)
        exit_code = wait_for_container(container_name)
        runtime_seconds = time.perf_counter() - start
        collect_container_logs(container_name, run_log_dir)
    finally:
        if monitor_process:
            try:
                monitor_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                monitor_process.terminate()
        if gpu_monitor_process:
            try:
                gpu_monitor_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                gpu_monitor_process.terminate()
        remove_container(container_name)

    finished_at = utc_now()
    raw_output_summary = summarize_raw_outputs(raw_dir)
    resource_summary = summarize_resources(resource_csv)
    gpu_summary = summarize_gpu(gpu_csv)

    runtime = {
        "pipeline_name": pipeline_name,
        "run_number": run_number,
        "container_name": container_name,
        "started_at": started_at,
        "finished_at": finished_at,
        "runtime_seconds": runtime_seconds,
        "exit_code": exit_code,
        "success": exit_code == 0,
        "resources": config.get("resources", {})
    }
    write_json(run_log_dir / "runtime.json", runtime)

    summary = {
        **runtime,
        **resource_summary,
        **gpu_summary,
        **raw_output_summary
    }
    write_json(run_output_dir / "summary_metrics.json", summary)

    return {
        "pipeline_name": pipeline_name,
        "run_number": run_number,
        "runtime_seconds": runtime_seconds,
        "exit_code": exit_code,
        "success": exit_code == 0,
        **resource_summary,
        **gpu_summary,
        **raw_output_summary
    }


def write_comparison(results_dir: Path, rows: list[dict[str, Any]]) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "comparison_summary.csv"
    fieldnames = [
        "pipeline_name",
        "run_number",
        "runtime_seconds",
        "exit_code",
        "success",
        "peak_memory_mb",
        "average_memory_mb",
        "peak_cpu_percent",
        "average_cpu_percent",
        "peak_gpu_percent",
        "average_gpu_percent",
        "peak_gpu_memory_mb",
        "average_gpu_memory_mb",
        "peak_gpu_power_watts",
        "average_gpu_power_watts",
        "raw_output_files",
        "raw_output_json_files",
        "raw_output_bytes"
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    write_json(results_dir / "comparison_summary.json", rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Docker benchmark comparisons.")
    parser.add_argument("--config", default="benchmark_config.json", help="Benchmark config JSON path.")
    parser.add_argument("--runs", type=int, default=None, help="Override runs_per_pipeline.")
    parser.add_argument("--skip-build", action="store_true", help="Use existing images without docker build.")
    parser.add_argument("--build-only", action="store_true", help="Build enabled pipeline images and exit.")
    args = parser.parse_args()

    config = load_json(resolve_path(args.config))
    runs_per_pipeline = args.runs or int(config.get("runs_per_pipeline", 1))
    paths = config.get("paths", {})
    input_dir = resolve_path(paths.get("input_dataset", "inputs/source_docs"))
    outputs_dir = resolve_path(paths.get("outputs_dir", "outputs"))
    logs_dir = resolve_path(paths.get("logs_dir", "logs"))
    results_dir = resolve_path(paths.get("results_dir", "benchmark_results"))

    if not input_dir.exists():
        raise FileNotFoundError(f"Input dataset folder does not exist: {input_dir}")

    pipelines = [p for p in config.get("pipelines", []) if p.get("enabled", True)]
    if not pipelines:
        raise RuntimeError("No enabled pipelines found in benchmark_config.json.")

    rows: list[dict[str, Any]] = []
    for pipeline in pipelines:
        if not args.skip_build:
            build_image(pipeline)
        if args.build_only:
            continue
        for run_number in range(1, runs_per_pipeline + 1):
            print(f"Running {pipeline['name']} run {run_number}/{runs_per_pipeline}")
            rows.append(run_pipeline_once(pipeline, config, run_number, input_dir, outputs_dir, logs_dir))

    if args.build_only:
        print("Build-only mode complete.")
        return 0

    write_comparison(results_dir, rows)
    print(f"Wrote comparison results to {results_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
