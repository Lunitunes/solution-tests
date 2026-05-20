"""Lightweight performance tracker for the extraction pipeline."""

import time
from datetime import datetime, timezone

try:
    import psutil as _psutil
    _HAS_PSUTIL = True
except ImportError:
    _psutil = None  # type: ignore
    _HAS_PSUTIL = False


class _PipelineStageTimer:
    def __init__(self) -> None:
        self._start: float | None = None
        self.elapsed: float = 0.0

    def start(self) -> None:
        self._start = time.perf_counter()

    def stop(self) -> None:
        if self._start is not None:
            self.elapsed += time.perf_counter() - self._start
            self._start = None


class PerformanceTracker:
    """Track runtime and optional process metrics for one pipeline run."""

    _STAGES = (
        "ingestion", "chunking", "prefilter",
        "paragraph_screen", "anchor_context", "candidate_comparison",
        "extraction", "validation", "deduplication", "reporting",
    )

    def __init__(self, input_path: str, output_dir: str) -> None:
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.input_path = input_path
        self.output_dir = output_dir
        self._pipeline_started_at = time.perf_counter()
        self._process = _psutil.Process() if _HAS_PSUTIL else None
        self._cpu_samples: list[float] = []
        self._peak_rss: int = 0
        self._timers: dict[str, _PipelineStageTimer] = {
            stage: _PipelineStageTimer() for stage in self._STAGES
        }
        self._sample_process_metrics()

    def _sample_process_metrics(self) -> None:
        if self._process is None:
            return
        try:
            resident_memory = self._process.memory_info().rss
            if resident_memory > self._peak_rss:
                self._peak_rss = resident_memory
            self._cpu_samples.append(_psutil.cpu_percent(interval=None))
        except Exception:
            pass

    def start(self, stage: str) -> None:
        self._sample_process_metrics()
        self._timers[stage].start()

    def stop(self, stage: str) -> None:
        self._timers[stage].stop()
        self._sample_process_metrics()

    def to_dict(
        self,
        input_files: int = 1,
        pdf_files: int = 0,
        txt_files: int = 0,
        chunks_created: int = 0,
        accepted_entries: int = 0,
        rejected_chunks: int = 0,
        validation_errors: int = 0,
        ingestion_warnings: int = 0,
    ) -> dict:
        self._sample_process_metrics()
        total_runtime = round(time.perf_counter() - self._pipeline_started_at, 4)

        peak_memory_mb: float | None = (
            round(self._peak_rss / 1_048_576, 2) if self._peak_rss else None
        )
        average_cpu_percent: float | None = (
            round(sum(self._cpu_samples) / len(self._cpu_samples), 1)
            if self._cpu_samples else None
        )

        return {
            "run_id":                 self.run_id,
            "input_path":             self.input_path,
            "output_path":            self.output_dir,
            "total_runtime_seconds":  total_runtime,
            "peak_memory_mb":         peak_memory_mb,
            "average_cpu_percent":    average_cpu_percent,
            "input_files":            input_files,
            "pdf_files":              pdf_files,
            "txt_files":              txt_files,
            "chunks_created":         chunks_created,
            "accepted_entries":       accepted_entries,
            "rejected_chunks":        rejected_chunks,
            "validation_errors":      validation_errors,
            "ingestion_warnings":     ingestion_warnings,
            "stage_timings": {
                "ingestion_seconds":            round(self._timers["ingestion"].elapsed, 4),
                "chunking_seconds":             round(self._timers["chunking"].elapsed, 4),
                "prefilter_seconds":            round(self._timers["prefilter"].elapsed, 4),
                "paragraph_screen_seconds":     round(self._timers["paragraph_screen"].elapsed, 4),
                "anchor_context_seconds":       round(self._timers["anchor_context"].elapsed, 4),
                "candidate_comparison_seconds": round(self._timers["candidate_comparison"].elapsed, 4),
                "extraction_seconds":           round(self._timers["extraction"].elapsed, 4),
                "validation_seconds":           round(self._timers["validation"].elapsed, 4),
                "deduplication_seconds":        round(self._timers["deduplication"].elapsed, 4),
                "reporting_seconds":            round(self._timers["reporting"].elapsed, 4),
            },
        }
