#!/usr/bin/env python3
"""Sample NVIDIA GPU usage while a benchmark container is running."""

from __future__ import annotations

import argparse
import csv
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


FIELDNAMES = [
    "timestamp",
    "gpu_index",
    "gpu_name",
    "gpu_utilization_percent",
    "gpu_memory_used_mb",
    "gpu_memory_total_mb",
    "gpu_power_draw_watts"
]


def run_command(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False
    )


def is_running(container: str) -> bool:
    result = run_command(["docker", "inspect", "-f", "{{.State.Running}}", container])
    return result.returncode == 0 and result.stdout.strip().lower() == "true"


def to_float(value: str) -> float:
    value = value.strip()
    if not value or value.upper() in {"N/A", "[N/A]"}:
        return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def sample_gpu() -> list[dict[str, str | float]]:
    result = run_command([
        "nvidia-smi",
        "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,power.draw",
        "--format=csv,noheader,nounits"
    ])
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "nvidia-smi failed")

    rows: list[dict[str, str | float]] = []
    timestamp = datetime.now(timezone.utc).isoformat()
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 6:
            continue
        rows.append({
            "timestamp": timestamp,
            "gpu_index": parts[0],
            "gpu_name": parts[1],
            "gpu_utilization_percent": to_float(parts[2]),
            "gpu_memory_used_mb": to_float(parts[3]),
            "gpu_memory_total_mb": to_float(parts[4]),
            "gpu_power_draw_watts": to_float(parts[5])
        })
    return rows


def monitor(container: str, output: Path, interval: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
        writer.writeheader()
        while is_running(container):
            try:
                writer.writerows(sample_gpu())
                csv_file.flush()
            except RuntimeError as exc:
                writer.writerow({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "gpu_index": "error",
                    "gpu_name": str(exc),
                    "gpu_utilization_percent": 0,
                    "gpu_memory_used_mb": 0,
                    "gpu_memory_total_mb": 0,
                    "gpu_power_draw_watts": 0
                })
                csv_file.flush()
                break
            time.sleep(interval)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample nvidia-smi while a container is running.")
    parser.add_argument("--container", required=True, help="Container name or id to monitor.")
    parser.add_argument("--output", required=True, type=Path, help="CSV file to write.")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between samples.")
    args = parser.parse_args()

    monitor(args.container, args.output, args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
