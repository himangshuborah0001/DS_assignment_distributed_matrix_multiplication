"""MPI entry point for distributed 2-D block matrix multiplication.

Run with:
    mpiexec -n 4 python -m src.mpi_worker --size 100 --block-size 25
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from mpi4py import MPI

from config import MATRIX_BLOCK_SIZES
from src.matrix_operations import generate_matrices, matrix_preview, sequential_multiply
from src.mpi_communication import (
    build_rank_payloads,
    payload_nbytes,
    result_nbytes,
    build_visualization_metadata,
)
from src.performance import calculate_efficiency, calculate_speedup

EVENT_PREFIX = "@@DMM_EVENT@@"


def emit_event(event: str, **payload: Any) -> None:
    """Emit a root-rank progress event for the desktop GUI and terminal UI."""
    message = {"event": event, **payload}
    print(EVENT_PREFIX + json.dumps(message, separators=(",", ":")), flush=True)


def emit_rank_event(event: str, rank: int, **payload: Any) -> None:
    """Emit an event from an individual rank after its measured work is complete.

    These small events are emitted after the local compute timer stops, so the
    reporting output is not included in the reported matrix-computation time.
    """
    message = {"event": event, "rank": rank, **payload}
    print(EVENT_PREFIX + json.dumps(message, separators=(",", ":")), flush=True)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MPI distributed matrix multiplication")
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--block-size", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def calculate_local_output(
    payload: dict[str, Any],
    blocks_per_dimension: int,
    block_size: int,
) -> list[tuple[int, int, np.ndarray]]:
    """Calculate every C block assigned to this MPI rank."""
    local_results: list[tuple[int, int, np.ndarray]] = []
    a_rows = payload["a_block_rows"]
    b_columns = payload["b_block_columns"]

    for block_row, block_column in payload["assignments"]:
        output_block = np.zeros((block_size, block_size), dtype=np.int64)
        for k in range(blocks_per_dimension):
            output_block += a_rows[block_row][k] @ b_columns[block_column][k]
        local_results.append((block_row, block_column, output_block))

    return local_results


def run() -> int:
    args = parse_arguments()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    process_count = comm.Get_size()
    hostname = socket.gethostname()
    pid = os.getpid()

    if args.size not in MATRIX_BLOCK_SIZES:
        raise ValueError(f"Unsupported matrix size: {args.size}")
    expected_block_size = MATRIX_BLOCK_SIZES[args.size]
    if args.block_size != expected_block_size:
        raise ValueError(
            f"Block size for {args.size}x{args.size} must be {expected_block_size}x{expected_block_size}."
        )
    if args.size % args.block_size != 0:
        raise ValueError("Matrix size must be divisible by its configured block size.")

    matrix_size = args.size
    block_size = args.block_size
    blocks_per_dimension = matrix_size // block_size
    total_output_blocks = blocks_per_dimension**2

    a: np.ndarray | None = None
    b: np.ndarray | None = None
    payloads: list[dict[str, Any]] | None = None
    sequential_seconds: float | None = None
    sequential_result: np.ndarray | None = None
    generation_seconds = 0.0

    if rank == 0:
        emit_event("started", message="Preparing matrices and MPI workload.")
        generation_start = time.perf_counter()
        a, b = generate_matrices(matrix_size)
        generation_seconds = time.perf_counter() - generation_start
        emit_event("matrices_generated", message="Random matrices A and B generated.")

        sequential_start = time.perf_counter()
        sequential_result = sequential_multiply(a, b)
        sequential_seconds = time.perf_counter() - sequential_start
        emit_event("reference_ready", message="Sequential reference result computed.")

        payloads = build_rank_payloads(a, b, block_size, process_count)
        visualization = build_visualization_metadata(payloads, blocks_per_dimension)
        emit_event(
            "decomposition_ready",
            message="The 2-D process grid and block assignments are prepared.",
            matrix_size=matrix_size,
            block_size=block_size,
            blocks_per_dimension=blocks_per_dimension,
            **visualization,
        )

    comm.Barrier()
    total_start = MPI.Wtime()
    distribution_start = MPI.Wtime()
    if rank == 0:
        emit_event(
            "distribution_started",
            message="MPI_Scatter is distributing each rank's input blocks and assignments.",
        )
    local_payload = comm.scatter(payloads, root=0)
    distribution_seconds = MPI.Wtime() - distribution_start
    if rank == 0:
        emit_event(
            "distribution_complete",
            message="MPI_Scatter completed; every rank has received its workload.",
        )

    comm.Barrier()
    if rank == 0:
        emit_event(
            "computation_started",
            message="MPI_Barrier completed; all ranks are entering the compute phase.",
        )
    compute_start = MPI.Wtime()
    local_results = calculate_local_output(
        local_payload, blocks_per_dimension, block_size
    )
    compute_seconds = MPI.Wtime() - compute_start

    # Every rank reports its own completion. The GUI can therefore update
    # worker cards as processes finish, rather than animating assumed progress.
    emit_rank_event(
        "rank_computation_completed",
        rank,
        hostname=hostname,
        pid=pid,
        blocks_completed=len(local_results),
        blocks_assigned=len(local_payload["assignments"]),
        compute_seconds=float(compute_seconds),
    )

    local_input_bytes = payload_nbytes(local_payload)
    local_output_bytes = result_nbytes(local_results)
    gather_start = MPI.Wtime()
    gathered_results = comm.gather(local_results, root=0)
    result_gather_seconds = MPI.Wtime() - gather_start
    if rank == 0:
        emit_event(
            "result_blocks_gathered",
            message="MPI_Gather collected the completed output blocks at rank 0.",
        )

    local_stats = {
        "rank": rank,
        "hostname": hostname,
        "pid": pid,
        "process_row": local_payload["process_coordinates"][0],
        "process_column": local_payload["process_coordinates"][1],
        "assigned_output_blocks": len(local_payload["assignments"]),
        "input_a_block_rows": len(local_payload["a_block_rows"]),
        "input_b_block_columns": len(local_payload["b_block_columns"]),
        "input_blocks_received": (
            len(local_payload["a_block_rows"])
            + len(local_payload["b_block_columns"])
        )
        * blocks_per_dimension,
        "input_payload_bytes": local_input_bytes,
        "output_payload_bytes": local_output_bytes,
        "distribution_seconds": distribution_seconds,
        "compute_seconds": compute_seconds,
        "gather_seconds": result_gather_seconds,
        "assigned_output_coordinates": [
            [int(i), int(j)] for i, j in local_payload["assignments"]
        ],
        "input_a_block_rows": list(local_payload["a_block_rows"].keys()),
        "input_b_block_columns": list(local_payload["b_block_columns"].keys()),
    }
    stats_gather_start = MPI.Wtime()
    all_stats = comm.gather(local_stats, root=0)
    stats_gather_seconds = MPI.Wtime() - stats_gather_start
    total_seconds = MPI.Wtime() - total_start

    if rank == 0:
        assert a is not None and b is not None
        assert sequential_result is not None and sequential_seconds is not None
        assert gathered_results is not None and all_stats is not None

        emit_event(
            "parallel_computation_completed",
            message="All MPI ranks completed their assigned work and returned timing statistics.",
            processes=all_stats,
        )
        emit_event("verification_started", message="Comparing the distributed result with NumPy reference output.")

        final_result = np.zeros((matrix_size, matrix_size), dtype=np.int64)
        for rank_results in gathered_results:
            for block_row, block_column, output_block in rank_results:
                row_start = block_row * block_size
                column_start = block_column * block_size
                final_result[
                    row_start : row_start + block_size,
                    column_start : column_start + block_size,
                ] = output_block

        verified = bool(np.array_equal(final_result, sequential_result))
        max_absolute_error = int(np.max(np.abs(final_result - sequential_result)))
        distributed_seconds = float(total_seconds)
        speedup = calculate_speedup(sequential_seconds, distributed_seconds)
        efficiency = calculate_efficiency(speedup, process_count)

        # Report logical application payloads. MPI runtime protocol overhead is excluded.
        for stats in all_stats:
            if stats["rank"] == 0:
                stats["bytes_sent"] = int(
                    sum(item["input_payload_bytes"] for item in all_stats[1:])
                )
                stats["bytes_received"] = int(
                    sum(item["output_payload_bytes"] for item in all_stats[1:])
                )
            else:
                stats["bytes_received"] = stats["input_payload_bytes"]
                stats["bytes_sent"] = stats["output_payload_bytes"]

        grid_rows = local_payload["process_grid"]
        report = {
            "project": "Distributed Matrix Multiplication",
            "matrix_size": matrix_size,
            "matrix_a_shape": [matrix_size, matrix_size],
            "matrix_b_shape": [matrix_size, matrix_size],
            "result_shape": [matrix_size, matrix_size],
            "block_size": block_size,
            "blocks_per_dimension": blocks_per_dimension,
            "total_output_blocks": total_output_blocks,
            "process_count": process_count,
            "process_grid": list(grid_rows),
            "generation_seconds": generation_seconds,
            "sequential_seconds": float(sequential_seconds),
            "distributed_seconds": distributed_seconds,
            "speedup": speedup,
            "parallel_efficiency_percent": efficiency,
            "max_process_compute_seconds": max(
                item["compute_seconds"] for item in all_stats
            ),
            "max_process_distribution_seconds": max(
                item["distribution_seconds"] for item in all_stats
            ),
            "max_process_gather_seconds": max(
                item["gather_seconds"] for item in all_stats
            ),
            "statistics_gather_seconds": float(stats_gather_seconds),
            "verified": verified,
            "max_absolute_error": max_absolute_error,
            "processes": all_stats,
            "a_block_recipients": visualization["a_block_recipients"],
            "b_block_recipients": visualization["b_block_recipients"],
            "result_preview": matrix_preview(final_result),
            "communication_note": (
                "Byte counts represent NumPy application payloads transferred by the "
                "program; MPI protocol/runtime overhead is not included."
            ),
        }

        args.output_dir.mkdir(parents=True, exist_ok=True)
        np.save(args.output_dir / "result_matrix.npy", final_result)
        with (args.output_dir / "report.json").open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2)

        emit_event(
            "completed",
            report=report,
            report_path=str(args.output_dir / "report.json"),
            result_path=str(args.output_dir / "result_matrix.npy"),
        )
        if not verified:
            return 2

    return 0


def main() -> None:
    try:
        exit_code = run()
    except Exception as exc:  # pragma: no cover - exercised by real MPI runs
        comm = MPI.COMM_WORLD
        if comm.Get_rank() == 0:
            print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        comm.Abort(1)
        return
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
