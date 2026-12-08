"""Unit tests for matrix configuration and 2-D block partitioning."""

import unittest

import numpy as np

from config import MATRIX_BLOCK_SIZES
from src.matrix_operations import generate_matrices, get_block_size, sequential_multiply
from src.mpi_communication import build_rank_payloads, build_visualization_metadata, process_grid
from src.performance import calculate_efficiency, calculate_speedup, format_bytes


class MatrixConfigurationTests(unittest.TestCase):
    def test_recommended_block_sizes(self):
        for size, expected in MATRIX_BLOCK_SIZES.items():
            self.assertEqual(get_block_size(size), expected)

    def test_unknown_size_is_rejected(self):
        with self.assertRaises(ValueError):
            get_block_size(123)

    def test_process_grid_shapes(self):
        self.assertEqual(process_grid(1), (1, 1))
        self.assertEqual(process_grid(2), (1, 2))
        self.assertEqual(process_grid(4), (2, 2))
        self.assertEqual(process_grid(8), (2, 4))


class BlockDistributionTests(unittest.TestCase):
    def test_every_output_block_is_assigned_once(self):
        size = 100
        block_size = 25
        a = np.arange(size * size, dtype=np.int64).reshape(size, size)
        b = np.flipud(a.copy())
        payloads = build_rank_payloads(a, b, block_size, process_count=4)

        assignments = [
            assignment
            for payload in payloads
            for assignment in payload["assignments"]
        ]
        expected = {
            (i, j)
            for i in range(size // block_size)
            for j in range(size // block_size)
        }
        self.assertEqual(len(assignments), len(expected))
        self.assertEqual(set(assignments), expected)

    def test_all_supported_sizes_cover_all_output_blocks(self):
        for size, block_size in MATRIX_BLOCK_SIZES.items():
            a = np.zeros((size, size), dtype=np.int64)
            b = np.zeros((size, size), dtype=np.int64)
            expected_count = (size // block_size) ** 2
            for process_count in (1, 2, 4, 8):
                payloads = build_rank_payloads(a, b, block_size, process_count)
                assignments = [
                    block
                    for payload in payloads
                    for block in payload["assignments"]
                ]
                self.assertEqual(len(assignments), expected_count)
                self.assertEqual(len(set(assignments)), expected_count)
                self.assertTrue(all(payload["assignments"] for payload in payloads))

    def test_reconstructed_block_product_matches_sequential(self):
        rng = np.random.default_rng(42)
        size = 100
        block_size = 25
        a = rng.integers(0, 10, size=(size, size), dtype=np.int64)
        b = rng.integers(0, 10, size=(size, size), dtype=np.int64)
        payloads = build_rank_payloads(a, b, block_size, process_count=4)
        result = np.zeros((size, size), dtype=np.int64)
        blocks_per_dimension = size // block_size

        for payload in payloads:
            for block_row, block_column in payload["assignments"]:
                output = np.zeros((block_size, block_size), dtype=np.int64)
                for k in range(blocks_per_dimension):
                    output += (
                        payload["a_block_rows"][block_row][k]
                        @ payload["b_block_columns"][block_column][k]
                    )
                r0 = block_row * block_size
                c0 = block_column * block_size
                result[r0 : r0 + block_size, c0 : c0 + block_size] = output

        np.testing.assert_array_equal(result, sequential_multiply(a, b))

    def test_visualization_metadata_matches_actual_scatter_payloads(self):
        size = 100
        block_size = 25
        a = np.zeros((size, size), dtype=np.int64)
        b = np.zeros((size, size), dtype=np.int64)
        payloads = build_rank_payloads(a, b, block_size, process_count=4)
        metadata = build_visualization_metadata(payloads, size // block_size)

        self.assertEqual(metadata["process_grid"], [2, 2])
        self.assertEqual(len(metadata["processes"]), 4)
        self.assertEqual(len(metadata["a_block_recipients"]), 16)
        self.assertEqual(len(metadata["b_block_recipients"]), 16)
        self.assertEqual(
            [item["assigned_output_blocks"] for item in metadata["processes"]],
            [4, 4, 4, 4],
        )

        # Every A block row is duplicated across the two process columns.
        for block in metadata["a_block_recipients"]:
            self.assertEqual(len(block["ranks"]), 2)
        # Every B block column is duplicated across the two process rows.
        for block in metadata["b_block_recipients"]:
            self.assertEqual(len(block["ranks"]), 2)

        owners = [
            tuple(coordinate)
            for process in metadata["processes"]
            for coordinate in process["assigned_output_coordinates"]
        ]
        self.assertEqual(len(owners), 16)
        self.assertEqual(len(set(owners)), 16)

    def test_processes_receive_balanced_output_blocks_for_1000(self):
        size = 1000
        block_size = 100
        a = np.zeros((size, size), dtype=np.int64)
        b = np.zeros((size, size), dtype=np.int64)
        payloads = build_rank_payloads(a, b, block_size, process_count=4)
        counts = [len(payload["assignments"]) for payload in payloads]
        self.assertEqual(counts, [25, 25, 25, 25])


if __name__ == "__main__":
    unittest.main()


class SeededGenerationTests(unittest.TestCase):
    def test_generated_matrices_have_requested_shape_and_range(self):
        a, b = generate_matrices(50)
        self.assertEqual(a.shape, (50, 50))
        self.assertEqual(b.shape, (50, 50))
        self.assertTrue(((a >= 1) & (a < 10)).all())

    def test_same_seed_gives_same_matrices(self):
        import config
        from unittest import mock

        with mock.patch.object(config, "RANDOM_SEED", 7), \
                mock.patch("src.matrix_operations.RANDOM_SEED", 7):
            first_a, first_b = generate_matrices(50)
            second_a, second_b = generate_matrices(50)
        np.testing.assert_array_equal(first_a, second_a)
        np.testing.assert_array_equal(first_b, second_b)


class PerformanceHelperTests(unittest.TestCase):
    def test_speedup_and_efficiency(self):
        speedup = calculate_speedup(4.0, 1.0)
        self.assertEqual(speedup, 4.0)
        self.assertEqual(calculate_efficiency(speedup, 4), 100.0)

    def test_zero_distributed_time_is_not_divided(self):
        self.assertIsNone(calculate_speedup(1.0, 0.0))

    def test_format_bytes(self):
        self.assertEqual(format_bytes(512), "512.00 B")
        self.assertEqual(format_bytes(2048), "2.00 KB")

