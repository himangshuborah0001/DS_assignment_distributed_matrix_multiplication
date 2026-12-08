#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if ! command -v mpiexec >/dev/null 2>&1; then
    echo "Open MPI is not installed. Install it with:"
    echo "  sudo apt update && sudo apt install -y openmpi-bin libopenmpi-dev"
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3 was not found. Install Python 3 first."
    exit 1
fi

if ! python3 -m venv --help >/dev/null 2>&1; then
    echo "The venv module is missing. Install it with: sudo apt install python3-venv"
    exit 1
fi

python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo
echo "Environment setup complete. Activate it with:"
echo "  source \"$PROJECT_DIR/.venv/bin/activate\""
echo "Then launch the application with:"
echo "  python \"$PROJECT_DIR/main.py\""
