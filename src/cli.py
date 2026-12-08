"""Interactive terminal interface for distributed matrix multiplication."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from config import (
    DEFAULT_PROCESS_COUNT,
    MATRIX_BLOCK_SIZES,
    MPIEXEC_OPTIONS,
    PROCESS_OPTIONS,
    RESULTS_DIR,
)

EVENT_PREFIX = "@@DMM_EVENT@@"


def _prompt_choice(prompt: str, choices: tuple[int, ...], default: int) -> int:
    choices_text = "/".join(str(value) for value in choices)
    while True:
        raw = input(f"{prompt} [{choices_text}] (default {default}): ").strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("Please enter a number from the listed choices.")
            continue
        if value in choices:
            return value
        print(f"Choose one of: {choices_text}.")


def _format_bytes(byte_count: int) -> str:
    value = float(byte_count)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def _print_event(event: dict[str, Any]) -> dict[str, Any] | None:
    name = event.get("event")
    messages = {
        "started": "Preparing matrices and the distributed workload...",
        "matrices_generated": "Matrices A and B generated.",
        "reference_ready": "Sequential reference result computed.",
        "decomposition_ready": "2-D block decomposition and process assignments prepared.",
        "distribution_started": "MPI_Scatter started: distributing input blocks to ranks.",
        "distribution_complete": "MPI_Scatter completed: all ranks received their input data.",
        "computation_started": "MPI_Barrier completed: all ranks entered parallel computation.",
        "result_blocks_gathered": "MPI_Gather completed: output blocks returned to rank 0.",
        "parallel_computation_completed": "All ranks completed their assigned computation.",
        "verification_started": "Verifying the distributed result against the sequential result...",
    }
    if name in messages:
        print(f"[MPI] {messages[name]}")
        if name == "decomposition_ready":
            for item in event.get("processes", []):
                print(
                    f"      Rank {item['rank']}: {item['assigned_output_blocks']} output blocks; "
                    f"A block-rows {item['input_a_block_rows']}; "
                    f"B block-columns {item['input_b_block_columns']}"
                )
    elif name == "rank_computation_completed":
        rank = event.get("rank", "?")
        print(
            f"[Rank {rank}] completed {event.get('blocks_completed', 0)}/"
            f"{event.get('blocks_assigned', 0)} output blocks in "
            f"{event.get('compute_seconds', 0.0):.6f} s."
        )
    elif name == "completed":
        return event.get("report")
    return None


def _print_report(report: dict[str, Any], output_dir: Path) -> None:
    print("\n" + "=" * 76)
    print("DISTRIBUTED MATRIX MULTIPLICATION — COMPUTATION REPORT")
    print("=" * 76)
    size = report["matrix_size"]
    grid = report["process_grid"]
    print(f"Matrix dimensions       : {size} × {size}")
    print(f"Block dimensions        : {report['block_size']} × {report['block_size']}")
    print(f"Output blocks           : {report['total_output_blocks']}")
    print(f"MPI processes           : {report['process_count']}")
    print(f"Process grid            : {grid[0]} × {grid[1]}")
    print(f"Matrix generation       : {report['generation_seconds']:.6f} s")
    print(f"Sequential execution    : {report['sequential_seconds']:.6f} s")
    print(f"Distributed total       : {report['distributed_seconds']:.6f} s")
    print(f"Max-rank distribution   : {report['max_process_distribution_seconds']:.6f} s")
    print(f"Max-rank computation    : {report['max_process_compute_seconds']:.6f} s")
    print(f"Max-rank output gather  : {report['max_process_gather_seconds']:.6f} s")
    print(f"Statistics gather       : {report['statistics_gather_seconds']:.6f} s")
    print(f"Speedup                 : {report['speedup']:.3f}×")
    print(f"Parallel efficiency     : {report['parallel_efficiency_percent']:.1f}%")
    print(f"Verification            : {'PASSED' if report['verified'] else 'FAILED'} "
          f"(maximum absolute error: {report['max_absolute_error']})")

    print("\nPER-PROCESS DETAILS")
    print("-" * 100)
    header = (
        f"{'Rank':>4}  {'Host':<18} {'PID':>8} {'Out':>5} {'In':>5} "
        f"{'Received':>11} {'Sent':>11} {'Compute (s)':>13}"
    )
    print(header)
    print("-" * 100)
    for process in report.get("processes", []):
        print(
            f"{process['rank']:>4}  {process['hostname']:<18.18} "
            f"{process['pid']:>8} {process['assigned_output_blocks']:>5} "
            f"{process['input_blocks_received']:>5} "
            f"{_format_bytes(process['bytes_received']):>11} "
            f"{_format_bytes(process['bytes_sent']):>11} "
            f"{process['compute_seconds']:>13.6f}"
        )

    print("\nRESULT PREVIEW (top-left corner)")
    for row in report.get("result_preview", []):
        print("  " + "  ".join(f"{int(value):>7}" for value in row))

    print("\nCOMMUNICATION MODEL")
    print("  MPI_Barrier : synchronizes ranks before distributed timing/computation.")
    print("  MPI_Scatter : distributes each rank's A block-rows, B block-columns and assignments.")
    print("  MPI_Gather  : collects output blocks and process statistics at rank 0.")
    print("  Byte counts : logical NumPy application payloads; MPI runtime overhead excluded.")
    print(f"\nSaved report             : {output_dir / 'report.json'}")
    print(f"Saved result matrix      : {output_dir / 'result_matrix.npy'}")
    print("=" * 76)


def run_cli(
    project_root: Path,
    matrix_size: int | None = None,
    process_count: int | None = None,
) -> int:
    """Prompt for configuration and execute the shared MPI worker."""
    if matrix_size is None:
        print("\nDISTRIBUTED MATRIX MULTIPLICATION — TERMINAL MODE")
        print("Available matrix dimensions:")
        for index, size in enumerate(MATRIX_BLOCK_SIZES, start=1):
            print(f"  {index}. {size} × {size}  (block {MATRIX_BLOCK_SIZES[size]} × {MATRIX_BLOCK_SIZES[size]})")
        selected_index = _prompt_choice(
            "Select matrix option", tuple(range(1, len(MATRIX_BLOCK_SIZES) + 1)), 2
        )
        matrix_size = list(MATRIX_BLOCK_SIZES)[selected_index - 1]

    if matrix_size not in MATRIX_BLOCK_SIZES:
        print(f"Unsupported matrix size. Choose: {', '.join(map(str, MATRIX_BLOCK_SIZES))}.")
        return 2

    if process_count is None:
        process_count = _prompt_choice(
            "Number of MPI processes", PROCESS_OPTIONS, DEFAULT_PROCESS_COUNT
        )
    elif process_count not in PROCESS_OPTIONS:
        print(f"Unsupported process count. Choose: {', '.join(map(str, PROCESS_OPTIONS))}.")
        return 2

    mpiexec = shutil.which("mpiexec") or shutil.which("mpirun")
    if not mpiexec:
        print("ERROR: Open MPI was not found. Install it with:")
        print("  sudo apt install openmpi-bin libopenmpi-dev")
        return 1

    block_size = MATRIX_BLOCK_SIZES[matrix_size]
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output_dir = RESULTS_DIR / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    command = [
        mpiexec,
        *MPIEXEC_OPTIONS,
        "-n",
        str(process_count),
        sys.executable,
        "-m",
        "src.mpi_worker",
        "--size",
        str(matrix_size),
        "--block-size",
        str(block_size),
        "--output-dir",
        str(output_dir),
    ]
    environment = os.environ.copy()
    environment.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )

    print("\nCONFIGURATION")
    print(f"  Matrix size : {matrix_size} × {matrix_size}")
    print(f"  Block size  : {block_size} × {block_size}")
    print(f"  MPI ranks   : {process_count}")
    print(f"  Output      : {output_dir}")
    print("\nEXECUTION TRACE")
    print("-" * 76)

    report: dict[str, Any] | None = None
    try:
        process = subprocess.Popen(
            command,
            cwd=project_root,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for raw_line in process.stdout:
            line = raw_line.rstrip("\n")
            if line.startswith(EVENT_PREFIX):
                try:
                    candidate = _print_event(json.loads(line[len(EVENT_PREFIX) :]))
                    if candidate is not None:
                        report = candidate
                except json.JSONDecodeError:
                    print(f"[MPI output] {line}")
            elif line.strip():
                print(line)
        return_code = process.wait()
    except OSError as exc:
        print(f"Could not launch MPI: {exc}")
        return 1

    if return_code != 0:
        print(f"\nMPI execution failed with exit code {return_code}.")
        return return_code
    if report is None:
        print("\nMPI completed, but no final report event was received.")
        return 1

    _print_report(report, output_dir)
    return 0 if report.get("verified") else 2
