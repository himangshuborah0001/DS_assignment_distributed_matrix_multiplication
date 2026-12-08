"""Helpers for 2-D block distribution and MPI workload accounting."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def process_grid(process_count: int) -> tuple[int, int]:
    """Choose a near-square process grid (rows, columns) for the MPI ranks."""
    if process_count < 1:
        raise ValueError("MPI process count must be at least one.")

    process_rows = math.isqrt(process_count)
    while process_count % process_rows != 0:
        process_rows -= 1
    process_columns = process_count // process_rows
    return process_rows, process_columns


def build_rank_payloads(
    a: np.ndarray,
    b: np.ndarray,
    block_size: int,
    process_count: int,
) -> list[dict[str, Any]]:
    """Prepare each rank's required A block-rows and B block-columns.

    Output blocks are assigned on a 2-D process grid. Each rank receives only
    the block rows of A and block columns of B needed for its output region.
    """
    n = a.shape[0]
    if a.shape != (n, n) or b.shape != (n, n):
        raise ValueError("This project currently supports square matrices only.")
    if n % block_size != 0:
        raise ValueError("Matrix dimension must be divisible by the block size.")

    blocks_per_dimension = n // block_size
    grid_rows, grid_columns = process_grid(process_count)
    payloads: list[dict[str, Any]] = []

    for rank in range(process_count):
        process_row = rank // grid_columns
        process_column = rank % grid_columns

        output_rows = [
            i for i in range(blocks_per_dimension) if i % grid_rows == process_row
        ]
        output_columns = [
            j for j in range(blocks_per_dimension) if j % grid_columns == process_column
        ]

        a_block_rows = {
            i: np.stack(
                [
                    a[
                        i * block_size : (i + 1) * block_size,
                        k * block_size : (k + 1) * block_size,
                    ]
                    for k in range(blocks_per_dimension)
                ]
            )
            for i in output_rows
        }
        b_block_columns = {
            j: np.stack(
                [
                    b[
                        k * block_size : (k + 1) * block_size,
                        j * block_size : (j + 1) * block_size,
                    ]
                    for k in range(blocks_per_dimension)
                ]
            )
            for j in output_columns
        }

        assignments = [(i, j) for i in output_rows for j in output_columns]
        payloads.append(
            {
                "assignments": assignments,
                "a_block_rows": a_block_rows,
                "b_block_columns": b_block_columns,
                "process_grid": (grid_rows, grid_columns),
                "process_coordinates": (process_row, process_column),
            }
        )

    return payloads


def payload_nbytes(payload: dict[str, Any]) -> int:
    """Count NumPy array bytes in a rank's input payload."""
    a_bytes = sum(array.nbytes for array in payload["a_block_rows"].values())
    b_bytes = sum(array.nbytes for array in payload["b_block_columns"].values())
    return int(a_bytes + b_bytes)


def result_nbytes(results: list[tuple[int, int, np.ndarray]]) -> int:
    """Count NumPy array bytes in a rank's output blocks."""
    return int(sum(block.nbytes for _, _, block in results))


def build_visualization_metadata(
    payloads: list[dict[str, Any]], blocks_per_dimension: int
) -> dict[str, Any]:
    """Describe actual input-block recipients and output-block owners for the GUI.

    The metadata is derived from the same rank payloads passed to MPI_Scatter, so
    the visualizer can display the real distribution rather than an illustration.
    """
    if not payloads:
        raise ValueError("At least one rank payload is required.")

    grid_rows, grid_columns = payloads[0]["process_grid"]
    processes: list[dict[str, Any]] = []
    for rank, payload in enumerate(payloads):
        process_row, process_column = payload["process_coordinates"]
        processes.append(
            {
                "rank": rank,
                "process_row": process_row,
                "process_column": process_column,
                "assigned_output_blocks": len(payload["assignments"]),
                "input_a_block_rows": list(payload["a_block_rows"].keys()),
                "input_b_block_columns": list(payload["b_block_columns"].keys()),
                "input_blocks_received": (
                    len(payload["a_block_rows"]) + len(payload["b_block_columns"])
                )
                * blocks_per_dimension,
                "assigned_output_coordinates": [
                    [int(i), int(j)] for i, j in payload["assignments"]
                ],
            }
        )

    a_recipients = []
    b_recipients = []
    for row in range(blocks_per_dimension):
        for column in range(blocks_per_dimension):
            a_recipients.append(
                {
                    "row": row,
                    "column": column,
                    "ranks": [
                        rank for rank, payload in enumerate(payloads)
                        if row in payload["a_block_rows"]
                    ],
                }
            )
            b_recipients.append(
                {
                    "row": row,
                    "column": column,
                    "ranks": [
                        rank for rank, payload in enumerate(payloads)
                        if column in payload["b_block_columns"]
                    ],
                }
            )

    return {
        "process_grid": [grid_rows, grid_columns],
        "processes": processes,
        "a_block_recipients": a_recipients,
        "b_block_recipients": b_recipients,
    }
