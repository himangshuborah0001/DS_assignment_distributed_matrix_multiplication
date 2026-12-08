"""Matrix generation, block configuration, and sequential reference operations."""

from __future__ import annotations

import numpy as np

from config import MATRIX_BLOCK_SIZES, RANDOM_MAX, RANDOM_MIN, RANDOM_SEED


def get_block_size(matrix_size: int) -> int:
    """Return the recommended block size for a supported matrix dimension."""
    try:
        return MATRIX_BLOCK_SIZES[matrix_size]
    except KeyError as exc:
        supported = ", ".join(str(value) for value in MATRIX_BLOCK_SIZES)
        raise ValueError(
            f"Unsupported matrix size {matrix_size}. Choose one of: {supported}."
        ) from exc


def generate_matrices(matrix_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate two square matrices with small random integer values."""
    if matrix_size not in MATRIX_BLOCK_SIZES:
        get_block_size(matrix_size)

    rng = np.random.default_rng(RANDOM_SEED)
    a = rng.integers(
        RANDOM_MIN, RANDOM_MAX, size=(matrix_size, matrix_size), dtype=np.int64
    )
    b = rng.integers(
        RANDOM_MIN, RANDOM_MAX, size=(matrix_size, matrix_size), dtype=np.int64
    )
    return a, b


def sequential_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute the reference product using NumPy's optimized matrix multiply."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("Both inputs must be two-dimensional matrices.")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible matrix dimensions: {a.shape} and {b.shape}.")
    return a @ b


def matrix_preview(matrix: np.ndarray, limit: int = 6) -> list[list[int | float]]:
    """Return a small JSON-friendly top-left preview of a matrix."""
    preview = matrix[:limit, :limit]
    return preview.tolist()
