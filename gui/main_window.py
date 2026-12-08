"""Advanced PySide6 visualizer for MPI-based 2-D block matrix multiplication."""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from config import (
    DEFAULT_PROCESS_COUNT,
    MATRIX_BLOCK_SIZES,
    MPIEXEC_OPTIONS,
    PROCESS_OPTIONS,
    RESULTS_DIR,
)

EVENT_PREFIX = "@@DMM_EVENT@@"
RANK_COLORS = ["#397CEB", "#159B76", "#9870D8", "#D18B37", "#D65D83", "#2697A8", "#8A9A3C", "#A66C4C"]


class MainWindow(QMainWindow):
    def __init__(self, project_root: Path) -> None:
        super().__init__()
        self.project_root = project_root
        self.process = QProcess(self)
        self.process.readyReadStandardOutput.connect(self._read_stdout)
        self.process.readyReadStandardError.connect(self._read_stderr)
        self.process.finished.connect(self._process_finished)
        self._stdout_buffer = ""
        self._stderr_text = ""
        self._last_report: dict[str, Any] | None = None
        self.current_output_dir: Path | None = None
        self.process_card_labels: dict[int, dict[str, QLabel]] = {}
        self.process_layout_data: list[dict[str, Any]] = []
        self.lifecycle_rows: dict[str, int] = {}
        self.completed_ranks: set[int] = set()

        self.setWindowTitle("Distributed Matrix Multiplication")
        self.resize(1380, 960)
        self.setMinimumSize(1120, 780)
        self._build_ui()
        self._apply_style()
        self._reset_lifecycle()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(12)

        heading = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Distributed Matrix Multiplication")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Open MPI · 2-D block decomposition · NumPy · Live rank monitor")
        subtitle.setObjectName("subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        heading.addLayout(title_box, 1)
        self.mode_label = QLabel("MPI PROCESS GRID")
        self.mode_label.setObjectName("modePill")
        heading.addWidget(self.mode_label, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(heading)

        config_group = QGroupBox("Computation configuration")
        config_layout = QFormLayout(config_group)
        config_layout.setContentsMargins(16, 18, 16, 14)
        config_layout.setHorizontalSpacing(18)
        config_layout.setVerticalSpacing(9)

        self.matrix_combo = QComboBox()
        for size in MATRIX_BLOCK_SIZES:
            self.matrix_combo.addItem(f"{size} × {size}", size)
        self.matrix_combo.currentIndexChanged.connect(self._update_block_label)

        self.process_combo = QComboBox()
        for count in PROCESS_OPTIONS:
            self.process_combo.addItem(f"{count} process" if count == 1 else f"{count} processes", count)
        default_index = self.process_combo.findData(DEFAULT_PROCESS_COUNT)
        self.process_combo.setCurrentIndex(max(default_index, 0))

        self.block_label = QLabel()
        self.block_label.setObjectName("mutedLabel")
        config_layout.addRow("Matrix dimensions", self.matrix_combo)
        config_layout.addRow("MPI processes", self.process_combo)
        config_layout.addRow("Automatic block configuration", self.block_label)

        self.start_button = QPushButton("Start distributed multiplication")
        self.start_button.setObjectName("primaryButton")
        self.start_button.clicked.connect(self._start_computation)
        config_layout.addRow("", self.start_button)
        root.addWidget(config_group)

        status_group = QGroupBox("Execution status")
        status_layout = QVBoxLayout(status_group)
        status_layout.setContentsMargins(16, 14, 16, 12)
        self.status_label = QLabel("Ready. Choose a matrix size and MPI process count.")
        self.status_label.setObjectName("statusLabel")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        status_layout.addWidget(self.status_label)
        status_layout.addWidget(self.progress)
        root.addWidget(status_group)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_execution_tab(), "Execution visualizer")
        self.tabs.addTab(self._build_performance_tab(), "Performance")
        self.tabs.addTab(self._build_results_tab(), "Results")
        root.addWidget(self.tabs, 1)

        self.setCentralWidget(central)
        self._update_block_label()

    def _scrollable_tab(self, content: QWidget) -> QWidget:
        from PySide6.QtWidgets import QScrollArea

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(content)
        return scroll

    def _build_execution_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 12, 8, 8)
        layout.setSpacing(12)

        lifecycle_group = QGroupBox("Distributed computation lifecycle")
        lifecycle_layout = QVBoxLayout(lifecycle_group)
        self.lifecycle_table = QTableWidget(7, 3)
        self.lifecycle_table.setHorizontalHeaderLabels(["Stage", "State", "What is happening"])
        self.lifecycle_table.verticalHeader().setVisible(False)
        self.lifecycle_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.lifecycle_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.lifecycle_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.lifecycle_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.lifecycle_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.lifecycle_table.setMaximumHeight(235)
        lifecycle_layout.addWidget(self.lifecycle_table)
        layout.addWidget(lifecycle_group)

        matrix_group = QGroupBox("2-D matrix block decomposition")
        matrix_layout = QHBoxLayout(matrix_group)
        matrix_layout.setSpacing(10)
        self.a_grid = self._create_block_grid("Matrix A", "Input blocks — delivered by process row")
        self.b_grid = self._create_block_grid("Matrix B", "Input blocks — delivered by process column")
        self.c_grid = self._create_block_grid("Output matrix C", "Output blocks — computed by the indicated rank")
        matrix_layout.addWidget(self.a_grid[0], 1)
        matrix_layout.addWidget(self.b_grid[0], 1)
        matrix_layout.addWidget(self.c_grid[0], 1)
        layout.addWidget(matrix_group)
        matrix_legend = QLabel(
            "C-block colors identify the owning MPI rank. A/B cells list every rank "
            "receiving that input block; input blocks may be replicated across ranks."
        )
        matrix_legend.setObjectName("mutedLabel")
        matrix_legend.setWordWrap(True)
        layout.addWidget(matrix_legend)

        lower = QHBoxLayout()
        process_group = QGroupBox("MPI process grid and workload")
        self.process_cards_container = QWidget()
        self.process_cards_layout = QGridLayout(self.process_cards_container)
        self.process_cards_layout.setContentsMargins(6, 6, 6, 6)
        self.process_cards_layout.setSpacing(8)
        process_layout = QVBoxLayout(process_group)
        process_layout.addWidget(self.process_cards_container)
        lower.addWidget(process_group, 3)

        trace_group = QGroupBox("Actual MPI communication trace")
        trace_layout = QVBoxLayout(trace_group)
        self.communication_trace = QListWidget()
        self.communication_trace.setMinimumWidth(360)
        self.communication_trace.setMinimumHeight(210)
        trace_layout.addWidget(self.communication_trace)
        note = QLabel("This implementation uses collectives: Barrier, Scatter and Gather. No worker-to-worker links are simulated.")
        note.setObjectName("mutedLabel")
        note.setWordWrap(True)
        trace_layout.addWidget(note)
        lower.addWidget(trace_group, 2)
        layout.addLayout(lower)
        return self._scrollable_tab(page)

    def _create_block_grid(self, title: str, subtitle: str) -> tuple[QGroupBox, QTableWidget]:
        group = QGroupBox(title)
        layout = QVBoxLayout(group)
        label = QLabel(subtitle)
        label.setObjectName("mutedLabel")
        label.setWordWrap(True)
        table = QTableWidget()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setDefaultSectionSize(42)
        table.verticalHeader().setDefaultSectionSize(42)
        table.setMinimumHeight(230)
        table.setMaximumHeight(330)
        layout.addWidget(label)
        layout.addWidget(table)
        return group, table

    def _build_performance_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 12, 8, 8)
        layout.setSpacing(12)

        metrics_group = QGroupBox("Performance overview")
        metrics_layout = QGridLayout(metrics_group)
        self.metric_values: dict[str, QLabel] = {}
        metric_specs = [
            ("speedup", "Speedup", "—"),
            ("efficiency", "Parallel efficiency", "—"),
            ("distributed", "Distributed total", "—"),
            ("sequential", "Sequential reference", "—"),
        ]
        for index, (key, label_text, value) in enumerate(metric_specs):
            card = QWidget()
            card.setObjectName("metricCard")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(14, 10, 14, 10)
            label = QLabel(label_text)
            label.setObjectName("metricLabel")
            value_label = QLabel(value)
            value_label.setObjectName("metricValue")
            card_layout.addWidget(label)
            card_layout.addWidget(value_label)
            metrics_layout.addWidget(card, 0, index)
            self.metric_values[key] = value_label
        layout.addWidget(metrics_group)

        timing_group = QGroupBox("Timing breakdown")
        timing_layout = QVBoxLayout(timing_group)
        self.timing_table = QTableWidget(0, 3)
        self.timing_table.setHorizontalHeaderLabels(["Phase", "Time (seconds)", "Interpretation"])
        self.timing_table.verticalHeader().setVisible(False)
        self.timing_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.timing_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.timing_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.timing_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        timing_layout.addWidget(self.timing_table)
        layout.addWidget(timing_group)

        processes_group = QGroupBox("Per-process workload and communication")
        processes_layout = QVBoxLayout(processes_group)
        self.process_table = QTableWidget(0, 11)
        self.process_table.setHorizontalHeaderLabels(
            ["Rank", "Host", "PID", "Output", "Input", "Received", "Sent", "Distribution", "Compute", "Gather", "Grid position"]
        )
        self.process_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.process_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.process_table.setAlternatingRowColors(True)
        self.process_table.verticalHeader().setVisible(False)
        self.process_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.process_table.horizontalHeader().setStretchLastSection(True)
        self.process_table.setMinimumHeight(260)
        processes_layout.addWidget(self.process_table)
        layout.addWidget(processes_group)
        return self._scrollable_tab(page)

    def _build_results_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 12, 8, 8)
        layout.setSpacing(12)

        summary_group = QGroupBox("Computation report")
        summary_layout = QVBoxLayout(summary_group)
        self.report_summary = QLabel("The report will appear here after computation.")
        self.report_summary.setObjectName("reportSummary")
        self.report_summary.setWordWrap(True)
        summary_layout.addWidget(self.report_summary)
        layout.addWidget(summary_group)

        preview_group = QGroupBox("Result matrix preview")
        preview_layout = QVBoxLayout(preview_group)
        self.result_preview = QLabel("Result preview will appear after a successful run.")
        self.result_preview.setObjectName("previewLabel")
        self.result_preview.setWordWrap(True)
        preview_layout.addWidget(self.result_preview)
        layout.addWidget(preview_group)

        footer_group = QGroupBox("Saved output")
        footer_layout = QHBoxLayout(footer_group)
        self.report_path_label = QLabel("Reports are saved in the project's results/ folder.")
        self.report_path_label.setObjectName("mutedLabel")
        self.report_path_label.setWordWrap(True)
        self.open_results_button = QPushButton("Open this run's folder")
        self.open_results_button.setEnabled(False)
        self.open_results_button.clicked.connect(self._open_results_folder)
        footer_layout.addWidget(self.report_path_label, 1)
        footer_layout.addWidget(self.open_results_button)
        layout.addWidget(footer_group)
        layout.addStretch(1)
        return self._scrollable_tab(page)

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #111827; color: #e5e7eb; }
            QLabel#pageTitle { font-size: 25px; font-weight: 750; color: #f9fafb; }
            QLabel#subtitle, QLabel#mutedLabel { color: #9ca3af; }
            QLabel#statusLabel { font-size: 13px; font-weight: 650; }
            QLabel#modePill { background: #172d4a; border: 1px solid #315889; color: #93c5fd; border-radius: 10px; padding: 6px 10px; font-size: 10px; font-weight: 750; }
            QLabel#metricLabel { color: #9ca3af; font-size: 11px; }
            QLabel#metricValue { color: #f8fafc; font-size: 23px; font-weight: 750; }
            QWidget#metricCard { background: #172033; border: 1px solid #34445e; border-radius: 9px; }
            QLabel#reportSummary { color: #d1d5db; padding: 5px; line-height: 1.35; }
            QLabel#previewLabel { color: #93c5fd; font-family: monospace; padding: 8px; }
            QGroupBox { border: 1px solid #374151; border-radius: 9px; margin-top: 10px; padding-top: 12px; font-weight: 650; color: #f3f4f6; }
            QGroupBox::title { subcontrol-origin: margin; left: 13px; padding: 0 6px; }
            QComboBox { background: #1f2937; border: 1px solid #4b5563; border-radius: 6px; padding: 7px 10px; min-width: 170px; color: #f9fafb; }
            QComboBox QAbstractItemView { background: #1f2937; selection-background-color: #2563eb; }
            QPushButton { background: #273449; border: 1px solid #475569; border-radius: 7px; padding: 8px 13px; color: #f9fafb; font-weight: 600; }
            QPushButton:hover { background: #334155; }
            QPushButton:disabled { color: #6b7280; background: #1f2937; }
            QPushButton#primaryButton { background: #2563eb; border: 0; padding: 10px 16px; }
            QPushButton#primaryButton:hover { background: #1d4ed8; }
            QProgressBar { background: #1f2937; border: 0; border-radius: 5px; height: 10px; text-align: center; color: transparent; }
            QProgressBar::chunk { background: #3b82f6; border-radius: 5px; }
            QTableWidget { background: #172033; alternate-background-color: #1b263b; border: 1px solid #374151; border-radius: 6px; gridline-color: #374151; }
            QHeaderView::section { background: #263449; color: #e5e7eb; border: 0; padding: 6px; font-weight: 650; }
            QTableWidget::item { padding: 4px; }
            QListWidget { background: #172033; border: 1px solid #374151; border-radius: 6px; padding: 5px; }
            QTabWidget::pane { border: 1px solid #374151; border-radius: 8px; top: -1px; }
            QTabBar::tab { background: #1f2937; color: #9ca3af; border: 1px solid #374151; padding: 9px 15px; margin-right: 4px; border-top-left-radius: 6px; border-top-right-radius: 6px; }
            QTabBar::tab:selected { background: #263c5b; color: #f9fafb; border-bottom-color: #3b82f6; }
            """
        )

    # ---------------------------------------------------------- UI helpers
    def _reset_lifecycle(self) -> None:
        stages = [
            ("Matrix generation", "Waiting", "Generate random input matrices A and B."),
            ("Sequential reference", "Waiting", "Compute the reference result with NumPy."),
            ("Block decomposition", "Waiting", "Prepare the 2-D process grid and block assignments."),
            ("MPI_Scatter", "Waiting", "Distribute each rank's required input blocks."),
            ("Parallel computation", "Waiting", "Each rank computes its assigned output blocks."),
            ("MPI_Gather", "Waiting", "Collect output blocks and process statistics at rank 0."),
            ("Verification", "Waiting", "Compare the distributed result with the reference result."),
        ]
        self.lifecycle_table.setRowCount(len(stages))
        self.lifecycle_rows = {}
        for row, (name, state, details) in enumerate(stages):
            self.lifecycle_rows[name] = row
            for col, value in enumerate((name, state, details)):
                item = QTableWidgetItem(value)
                if col < 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.lifecycle_table.setItem(row, col, item)
        self.lifecycle_table.resizeRowsToContents()

    def _set_stage(self, name: str, state: str, details: str | None = None) -> None:
        row = self.lifecycle_rows.get(name)
        if row is None:
            return
        state_item = self.lifecycle_table.item(row, 1)
        state_item.setText(state)
        color = {
            "Running": QColor("#315b91"),
            "Complete": QColor("#175b49"),
            "Passed": QColor("#175b49"),
            "Failed": QColor("#7f3030"),
        }.get(state, QColor("#263449"))
        state_item.setBackground(color)
        if details is not None:
            self.lifecycle_table.item(row, 2).setText(details)

    def _update_block_label(self) -> None:
        size = int(self.matrix_combo.currentData())
        block = MATRIX_BLOCK_SIZES[size]
        count = (size // block) ** 2
        self.block_label.setText(f"{block} × {block} blocks  ·  {size // block} × {size // block} grid  ·  {count} output blocks")

    def _clear_layout(self, layout: QGridLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _prepare_grid(self, table: QTableWidget, q: int) -> None:
        table.clear()
        table.setRowCount(q)
        table.setColumnCount(q)
        table.setHorizontalHeaderLabels([str(i) for i in range(q)])
        table.setVerticalHeaderLabels([str(i) for i in range(q)])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.setMinimumHeight(min(330, max(220, q * 31)))

    def _render_decomposition(self, event: dict[str, Any]) -> None:
        q = int(event["blocks_per_dimension"])
        processes = event.get("processes", [])
        a_recipients = {(x["row"], x["column"]): x["ranks"] for x in event.get("a_block_recipients", [])}
        b_recipients = {(x["row"], x["column"]): x["ranks"] for x in event.get("b_block_recipients", [])}
        output_owner: dict[tuple[int, int], int] = {}
        for process in processes:
            for coordinate in process.get("assigned_output_coordinates", []):
                output_owner[(int(coordinate[0]), int(coordinate[1]))] = int(process["rank"])

        for table, recipient_map, prefix in (
            (self.a_grid[1], a_recipients, "A"),
            (self.b_grid[1], b_recipients, "B"),
        ):
            self._prepare_grid(table, q)
            for row in range(q):
                for column in range(q):
                    ranks = recipient_map.get((row, column), [])
                    text = f"{prefix}{row}{column}\n" + ",".join(f"R{x}" for x in ranks)
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    item.setToolTip(f"{prefix}[{row},{column}] recipients: " + ", ".join(f"rank {x}" for x in ranks))
                    # A/B input blocks can be replicated to multiple ranks, so use a
                    # neutral fill and show all recipients in the cell instead of
                    # suggesting that one rank is the sole owner.
                    if ranks:
                        item.setBackground(QColor("#303b4b"))
                    table.setItem(row, column, item)

        output_table = self.c_grid[1]
        self._prepare_grid(output_table, q)
        for row in range(q):
            for column in range(q):
                rank = output_owner.get((row, column), -1)
                item = QTableWidgetItem(f"C{row}{column}\n" + (f"R{rank}" if rank >= 0 else "—"))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setToolTip(f"Output block C[{row},{column}] assigned to rank {rank}" if rank >= 0 else "No rank assignment reported")
                if rank >= 0:
                    item.setBackground(QColor(RANK_COLORS[rank % len(RANK_COLORS)]).darker(145))
                output_table.setItem(row, column, item)

        self._render_process_cards(processes, event.get("process_grid", [1, len(processes)]))

    def _render_process_cards(self, processes: list[dict[str, Any]], grid: list[int]) -> None:
        self._clear_layout(self.process_cards_layout)
        self.process_card_labels = {}
        columns = max(1, int(grid[1]))
        for item in processes:
            rank = int(item["rank"])
            card = QGroupBox(f"Rank {rank} · ({item['process_row']}, {item['process_column']})")
            card.setStyleSheet(f"QGroupBox {{ border: 1px solid {RANK_COLORS[rank % len(RANK_COLORS)]}; }}")
            box = QVBoxLayout(card)
            state = QLabel("Assigned · waiting")
            identity = QLabel("Host: pending  |  PID: pending")
            output = QLabel(f"Output blocks: {item['assigned_output_blocks']}")
            inputs = QLabel(f"Input blocks: {item['input_blocks_received']}  |  A rows: {item['input_a_block_rows']}  |  B cols: {item['input_b_block_columns']}")
            traffic = QLabel("Received: pending  |  Sent: pending")
            timing = QLabel("Compute: pending")
            for label in (state, identity, output, inputs, traffic, timing):
                label.setWordWrap(True)
                box.addWidget(label)
            state.setObjectName("processState")
            self.process_card_labels[rank] = {
                "state": state,
                "identity": identity,
                "output": output,
                "inputs": inputs,
                "traffic": traffic,
                "timing": timing,
            }
            self.process_cards_layout.addWidget(card, rank // columns, rank % columns)
        self.process_cards_layout.setColumnStretch(columns, 1)

    def _update_process_cards(self, processes: list[dict[str, Any]], state_text: str) -> None:
        for process in processes:
            rank = int(process.get("rank", -1))
            labels = self.process_card_labels.get(rank)
            if not labels:
                continue
            labels["state"].setText(state_text)
            labels["identity"].setText(
                f"Host: {process.get('hostname', 'unknown')}  |  PID: {process.get('pid', 'unknown')}"
            )
            labels["traffic"].setText(
                f"Received: {self._format_bytes(process.get('bytes_received', 0))}  |  "
                f"Sent: {self._format_bytes(process.get('bytes_sent', 0))}"
            )
            labels["timing"].setText(
                f"Distribution: {process.get('distribution_seconds', 0.0):.6f} s  |  "
                f"Compute: {process.get('compute_seconds', 0.0):.6f} s  |  "
                f"Gather: {process.get('gather_seconds', 0.0):.6f} s"
            )

    def _trace(self, message: str) -> None:
        self.communication_trace.addItem(message)
        self.communication_trace.scrollToBottom()

    @staticmethod
    def _format_bytes(byte_count: int) -> str:
        value = float(byte_count)
        for unit in ("B", "KB", "MB", "GB"):
            if value < 1024 or unit == "GB":
                return f"{value:.1f} {unit}"
            value /= 1024
        return f"{value:.1f} GB"

    # --------------------------------------------------------------- MPI
    def _start_computation(self) -> None:
        if self.process.state() != QProcess.ProcessState.NotRunning:
            return
        mpiexec = shutil.which("mpiexec") or shutil.which("mpirun")
        if not mpiexec:
            QMessageBox.critical(self, "MPI not found", "Open MPI was not found. Install it with:\n\nsudo apt install openmpi-bin libopenmpi-dev")
            return

        matrix_size = int(self.matrix_combo.currentData())
        process_count = int(self.process_combo.currentData())
        block_size = MATRIX_BLOCK_SIZES[matrix_size]
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        output_dir = RESULTS_DIR / run_name
        output_dir.mkdir(parents=True, exist_ok=True)
        self.current_output_dir = output_dir

        arguments = [
            *MPIEXEC_OPTIONS,
            "-n", str(process_count), sys.executable, "-m", "src.mpi_worker",
            "--size", str(matrix_size), "--block-size", str(block_size),
            "--output-dir", str(output_dir),
        ]
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("OMP_NUM_THREADS", "1")
        environment.insert("OPENBLAS_NUM_THREADS", "1")
        environment.insert("MKL_NUM_THREADS", "1")
        environment.insert("NUMEXPR_NUM_THREADS", "1")
        environment.insert("PYTHONUNBUFFERED", "1")
        self.process.setProcessEnvironment(environment)
        self.process.setWorkingDirectory(str(self.project_root))

        self._stdout_buffer = ""
        self._stderr_text = ""
        self._last_report = None
        self.process_table.setRowCount(0)
        self.timing_table.setRowCount(0)
        self.report_summary.setText("Waiting for the MPI computation to finish...")
        self.result_preview.setText("Result preview will appear after verification.")
        self.report_path_label.setText(f"Output folder: {output_dir}")
        self.open_results_button.setEnabled(False)
        self.communication_trace.clear()
        self._reset_lifecycle()
        self._clear_layout(self.process_cards_layout)
        self.completed_ranks.clear()
        for table in (self.a_grid[1], self.b_grid[1], self.c_grid[1]):
            table.clear()
            table.setRowCount(0)
            table.setColumnCount(0)
        self.start_button.setEnabled(False)
        self.matrix_combo.setEnabled(False)
        self.process_combo.setEnabled(False)
        self.progress.setValue(2)
        self.status_label.setText(f"Launching {process_count} MPI ranks for {matrix_size} × {matrix_size} matrices...")
        self.tabs.setCurrentIndex(0)
        self.process.start(mpiexec, arguments)
        if not self.process.waitForStarted(5000):
            self._restore_controls()
            QMessageBox.critical(self, "Could not start MPI", self.process.errorString())

    def _read_stdout(self) -> None:
        self._stdout_buffer += bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        while "\n" in self._stdout_buffer:
            line, self._stdout_buffer = self._stdout_buffer.split("\n", 1)
            line = line.strip()
            if not line.startswith(EVENT_PREFIX):
                if line:
                    self._trace(line)
                continue
            try:
                self._handle_event(json.loads(line[len(EVENT_PREFIX):]))
            except json.JSONDecodeError:
                self._trace("Received a malformed progress event; continuing.")

    def _read_stderr(self) -> None:
        self._stderr_text += bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")
        self._stderr_text = self._stderr_text[-16000:]

    def _handle_event(self, event: dict[str, Any]) -> None:
        name = event.get("event")
        if name == "started":
            self.progress.setValue(5)
            self.status_label.setText(event.get("message", "Preparing matrices..."))
            self._set_stage("Matrix generation", "Running")
        elif name == "matrices_generated":
            self.progress.setValue(14)
            self._set_stage("Matrix generation", "Complete", "Random matrices generated on rank 0.")
            self._set_stage("Sequential reference", "Running")
            self._trace("Rank 0 generated matrices A and B.")
        elif name == "reference_ready":
            self.progress.setValue(24)
            self._set_stage("Sequential reference", "Complete", "NumPy reference result is ready (outside distributed timing).")
            self._set_stage("Block decomposition", "Running")
        elif name == "decomposition_ready":
            self.progress.setValue(34)
            self._render_decomposition(event)
            grid = event.get("process_grid", [1, 1])
            self._set_stage("Block decomposition", "Complete", f"{event['blocks_per_dimension']} × {event['blocks_per_dimension']} output block grid; process grid {grid[0]} × {grid[1]}.")
            self._set_stage("MPI_Scatter", "Running")
            self._trace(f"2-D decomposition prepared: {event['matrix_size']} × {event['matrix_size']} matrix, {event['block_size']} × {event['block_size']} blocks.")
            for process in event.get("processes", []):
                self._trace(f"Rank {process['rank']} assigned {process['assigned_output_blocks']} output blocks.")
        elif name == "distribution_started":
            self.progress.setValue(40)
            self.status_label.setText("MPI_Scatter: distributing input block rows, columns and assignments...")
            self._trace("MPI_Scatter started at root rank 0.")
        elif name == "distribution_complete":
            self.progress.setValue(52)
            self._set_stage("MPI_Scatter", "Complete", "All ranks received their prepared input payloads.")
            self._set_stage("Parallel computation", "Running")
            self._trace("MPI_Scatter completed successfully.")
        elif name == "computation_started":
            self.progress.setValue(58)
            self.status_label.setText("All MPI ranks are computing their assigned output blocks...")
            for rank, labels in self.process_card_labels.items():
                if rank not in self.completed_ranks:
                    labels["state"].setText("Computing")
            self._trace("MPI_Barrier completed; ranks entered the parallel compute phase.")
        elif name == "rank_computation_completed":
            rank = int(event.get("rank", -1))
            self.completed_ranks.add(rank)
            labels = self.process_card_labels.get(rank)
            if labels:
                completed = int(event.get("blocks_completed", 0))
                assigned = int(event.get("blocks_assigned", 0))
                labels["identity"].setText(
                    f"Host: {event.get('hostname', 'unknown')}  |  PID: {event.get('pid', 'unknown')}"
                )
                labels["state"].setText("Local computation complete")
                labels["output"].setText(f"Output blocks: {completed}/{assigned} completed")
                labels["timing"].setText(
                    f"Compute: {float(event.get('compute_seconds', 0.0)):.6f} s"
                )
            total_ranks = max(1, len(self.process_card_labels))
            self.progress.setValue(58 + int(18 * len(self.completed_ranks) / total_ranks))
            self.status_label.setText(
                f"Local computation completed on {len(self.completed_ranks)} of {total_ranks} MPI ranks."
            )
            self._trace(
                f"Rank {rank} completed {event.get('blocks_completed', 0)} output blocks "
                f"in {float(event.get('compute_seconds', 0.0)):.6f} s."
            )
        elif name == "result_blocks_gathered":
            self.progress.setValue(79)
            self._set_stage("Parallel computation", "Complete", "All local results returned from the ranks.")
            self._set_stage("MPI_Gather", "Running")
            self._trace("MPI_Gather collected output blocks at rank 0.")
        elif name == "parallel_computation_completed":
            processes = event.get("processes", [])
            self._update_process_cards(processes, "Computed · results returned")
            self.progress.setValue(88)
            self._set_stage("MPI_Gather", "Complete", "Output blocks and per-process timing statistics collected.")
            self._set_stage("Verification", "Running")
            self._trace("A second MPI_Gather collected per-process timing and workload statistics.")
        elif name == "verification_started":
            self.progress.setValue(92)
            self.status_label.setText("Reconstructing and verifying the distributed result...")
        elif name == "completed":
            self.progress.setValue(100)
            self.status_label.setText("Computation completed. Verification and performance report are ready.")
            self._last_report = event.get("report")
            if self._last_report:
                self._display_report(self._last_report)
                self._set_stage("Verification", "Passed" if self._last_report.get("verified") else "Failed", f"Maximum absolute error: {self._last_report.get('max_absolute_error', 'N/A')}.")
            self._trace("Verification completed; final report and result matrix saved.")
            self.open_results_button.setEnabled(True)
            # Keep the live decomposition/process view visible after the run.
            # Performance and Results remain one click away in their own tabs.
            self.tabs.setCurrentIndex(0)

    # ---------------------------------------------------------- report views
    def _display_report(self, report: dict[str, Any]) -> None:
        speedup = float(report.get("speedup", 0.0))
        efficiency = float(report.get("parallel_efficiency_percent", 0.0))
        self.metric_values["speedup"].setText(f"{speedup:.3f}×")
        self.metric_values["efficiency"].setText(f"{efficiency:.1f}%")
        self.metric_values["distributed"].setText(f"{report['distributed_seconds']:.6f} s")
        self.metric_values["sequential"].setText(f"{report['sequential_seconds']:.6f} s")

        grid = report["process_grid"]
        verification = "PASSED" if report.get("verified") else "FAILED"
        self.report_summary.setText(
            f"Matrix: {report['matrix_size']} × {report['matrix_size']}    |    "
            f"Block: {report['block_size']} × {report['block_size']}    |    "
            f"MPI processes: {report['process_count']}    |    Process grid: {grid[0]} × {grid[1]}\n"
            f"Output blocks: {report['total_output_blocks']}    |    "
            f"Generation: {report['generation_seconds']:.6f} s    |    "
            f"Sequential: {report['sequential_seconds']:.6f} s    |    "
            f"Distributed total: {report['distributed_seconds']:.6f} s\n"
            f"Speedup: {speedup:.3f}×    |    Parallel efficiency: {efficiency:.1f}%    |    "
            f"Verification: {verification} (maximum error {report['max_absolute_error']})\n"
            f"Communication counts are logical NumPy payload bytes; MPI protocol/runtime overhead is excluded."
        )

        preview = report.get("result_preview", [])
        preview_text = "\n".join("  " + "  ".join(f"{value:>7}" for value in row) for row in preview)
        self.result_preview.setText("Top-left result preview:\n\n" + preview_text)

        timing_rows = [
            ("Matrix generation", report["generation_seconds"], "Root process; excluded from distributed timing."),
            ("Sequential reference", report["sequential_seconds"], "NumPy reference multiplication."),
            ("Distribution", report["max_process_distribution_seconds"], "Maximum time reported by an MPI rank."),
            ("Parallel computation", report["max_process_compute_seconds"], "Maximum local compute time across ranks."),
            ("Output block collection", report["max_process_gather_seconds"], "Maximum MPI_Gather time for result blocks across ranks."),
            ("Statistics collection", report["statistics_gather_seconds"], "Rank 0 observed time for the process-statistics MPI_Gather."),
            ("Distributed total", report["distributed_seconds"], "Scatter through output and statistics collection."),
        ]
        self.timing_table.setRowCount(len(timing_rows))
        for row, (phase, seconds, note) in enumerate(timing_rows):
            for column, value in enumerate((phase, f"{seconds:.9f}", note)):
                self.timing_table.setItem(row, column, QTableWidgetItem(str(value)))
        self.timing_table.resizeRowsToContents()

        processes = report.get("processes", [])
        self.process_table.setRowCount(len(processes))
        for row, process in enumerate(processes):
            values = [
                process.get("rank", ""), process.get("hostname", ""), process.get("pid", ""),
                process.get("assigned_output_blocks", ""), process.get("input_blocks_received", ""),
                self._format_bytes(process.get("bytes_received", 0)), self._format_bytes(process.get("bytes_sent", 0)),
                f"{process.get('distribution_seconds', 0.0):.6f}",
                f"{process.get('compute_seconds', 0.0):.6f}",
                f"{process.get('gather_seconds', 0.0):.6f}",
                f"({process.get('process_row', 0)}, {process.get('process_column', 0)})",
            ]
            for column, value in enumerate(values):
                cell = QTableWidgetItem(str(value))
                if column in (0, 2, 3, 4, 7, 8, 9, 10):
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.process_table.setItem(row, column, cell)
        self.process_table.resizeRowsToContents()
        self.report_path_label.setText(f"Output folder: {self.current_output_dir}")

    # ----------------------------------------------------------- lifecycle
    def _restore_controls(self) -> None:
        self.start_button.setEnabled(True)
        self.matrix_combo.setEnabled(True)
        self.process_combo.setEnabled(True)

    def _process_finished(self, exit_code: int, _exit_status: QProcess.ExitStatus) -> None:
        self._read_stdout()
        self._read_stderr()
        self._restore_controls()
        if exit_code != 0:
            self.progress.setValue(0)
            self.status_label.setText("MPI computation failed. Check the error details.")
            details = self._stderr_text.strip() or "The MPI process exited with an error."
            QMessageBox.critical(self, "MPI execution failed", details[-6000:])
        elif self._last_report is None:
            self.status_label.setText("MPI finished, but no final report was received.")
            QMessageBox.warning(self, "Missing report", "The MPI run ended without a final report event.")

    def _open_results_folder(self) -> None:
        if self.current_output_dir and self.current_output_dir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.current_output_dir.resolve())))
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(RESULTS_DIR.resolve())))
