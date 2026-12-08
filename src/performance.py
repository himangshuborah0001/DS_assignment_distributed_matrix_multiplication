"""Performance calculations and report helpers."""

from __future__ import annotations


def calculate_speedup(sequential_seconds: float, distributed_seconds: float) -> float | None:
    if distributed_seconds <= 0:
        return None
    return sequential_seconds / distributed_seconds


def calculate_efficiency(speedup: float | None, process_count: int) -> float | None:
    if speedup is None or process_count <= 0:
        return None
    return (speedup / process_count) * 100.0


def format_bytes(byte_count: int) -> str:
    value = float(byte_count)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} GB"
