"""Central configuration for Distributed Matrix Multiplication."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"

# Matrix sizes and their recommended square block sizes.
MATRIX_BLOCK_SIZES = {
    50: 10,
    100: 25,
    250: 25,
    500: 50,
    1000: 100,
}

# One process is useful as an MPI baseline; four is the default demonstration.
PROCESS_OPTIONS = (1, 2, 4, 8)
DEFAULT_PROCESS_COUNT = 4
RANDOM_MIN = 1
RANDOM_MAX = 10  # np.random integers are generated in [min, max).

# Set DMM_SEED=<integer> to reproduce the same input matrices on every run.
# When unset, each run uses fresh random inputs.
_seed_text = os.environ.get("DMM_SEED", "").strip()
RANDOM_SEED = int(_seed_text) if _seed_text else None

# Open MPI refuses to start more ranks than CPU cores unless told to
# oversubscribe. This lets the 4-rank demo run on laptops with fewer cores.
MPIEXEC_OPTIONS = ("--oversubscribe",)

APP_NAME = "Distributed Matrix Multiplication"
APP_VERSION = "1.3.0"
