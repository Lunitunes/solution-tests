#!/usr/bin/env python3
"""Sample Docker container resource usage into a CSV file."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


SIZE_UNITS = {
    "b": 1,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4
}


def run_docker(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False
    )


def is_running(container: str) -> bool:
    result = run_docker(["inspect", "-f", "{{.State.Running}}", container])
    return result.returncode == 0 and result.stdout.strip().lower() == "true"


def parse_percent(value: str) -> float:
    return float(value.strip().replace("%", "") or 0)


def parse_size(value: str) -> float:
    match = re.match(r"^\s*([0-9.]+)\s*([A-Za-z]+)?\s*$", value)
    if not match:
        return 0.0
    number = float(match.group(1))
    unit = (match.group(2) or "b").lower()
    return number * SIZE_UNITS.get(unit, 1)


def parse_memory_pair(value: str) -> tuple[float, float]:
    parts = value.split("/")
    usage = parse_size(parts[0]) if parts else 0.0
    limit = parse_size(parts[1]) if len(parts) > 1 else 0.0
    return usage, limit


def sample_stats(container: str) -> dict[str, str | float]:
    result = run_docker(["stats", "--no-stream", "--format", "{{json .}}", container])
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError(result.stderr.strip() or "docker stats returned no data")

    data = json.loads(result.stdout)
    memory_usage, memory_limit = parse_memory_pair(data.get("MemUsage", "0B / 0B"))
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cpu_percent": parse_percent(data.get("CPUPerc", "0%")),
        "memory_usage": memory_usage,
        "memory_limit": memory_limit,
        "memory_percent": parse_percent(data.get("MemPerc", "0%")),
        "net_io": data.get("NetIO", ""),
        "block_io": data.get("BlockIO", "")
    }


def monitor(container: str, output: Path, interval: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "cpu_percent",
        "memory_usage",
        "memory_limit",
        "memory_percent",
        "net_io",
        "block_io"
    ]

    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        while is_running(container):
            try:
                writer.writerow(sample_stats(container))
                csv_file.flush()
            except RuntimeError:
                # The container can disappear between inspect and stats.
                if not is_running(container):
                    break
            time.sleep(interval)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample docker stats for a running container.")
    parser.add_argument("--container", required=True, help="Container name or id to monitor.")
    parser.add_argument("--output", required=True, type=Path, help="CSV file to write.")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between samples.")
    args = parser.parse_args()

    monitor(args.container, args.output, args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
