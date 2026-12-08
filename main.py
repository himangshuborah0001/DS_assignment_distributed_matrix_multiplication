"""Entry point with interactive GUI/CLI selection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _choose_mode() -> str:
    # File-manager launches may not have a terminal attached. In that case,
    # open the GUI instead of attempting to read an unavailable stdin stream.
    if not sys.stdin.isatty():
        return "gui"

    print("\nDistributed Matrix Multiplication")
    print("Choose how you want to run the application:")
    print("  1. GUI — visual execution and performance dashboard")
    print("  2. CLI — terminal prompts and text report")
    while True:
        choice = input("Select mode [1/2] (default 1): ").strip()
        if choice in ("", "1"):
            return "gui"
        if choice == "2":
            return "cli"
        print("Please enter 1 for GUI or 2 for CLI.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Distributed 2-D block matrix multiplication using MPI."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gui", action="store_true", help="launch the desktop GUI")
    mode.add_argument("--cli", action="store_true", help="launch the terminal interface")
    parser.add_argument("--size", type=int, help="matrix dimension for CLI mode")
    parser.add_argument("--processes", type=int, help="MPI process count for CLI mode")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    selected_mode = "gui" if args.gui else "cli" if args.cli else _choose_mode()

    if selected_mode == "cli":
        from src.cli import run_cli

        return run_cli(project_root, args.size, args.processes)

    if args.size is not None or args.processes is not None:
        parser.error("--size and --processes are CLI-only options; use --cli.")

    from PySide6.QtWidgets import QApplication
    from gui.main_window import MainWindow
    from config import APP_NAME, APP_VERSION

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    window = MainWindow(project_root)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
