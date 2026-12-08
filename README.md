# Distributed Matrix Multiplication Using MPI

**Student Name:** Himangshu Borah  
**Roll Number:** 230710007015  
**Project:** Distributed Systems Assignment

---

## 1. Project Overview

Distributed Matrix Multiplication is a Python-based application that demonstrates how large matrix multiplication tasks can be divided among multiple processes and executed in parallel using the **Message Passing Interface (MPI)**.

The project implements a two-dimensional block decomposition technique. Instead of assigning the entire matrix multiplication operation to a single process, the application divides the input matrices into smaller blocks and distributes the computational workload among multiple MPI processes.

The application provides two interfaces:

- **Graphical User Interface (GUI):** A visual interface for configuring, executing, and monitoring distributed matrix multiplication.
- **Command Line Interface (CLI):** A terminal-based interface that displays the execution trace, individual process information, communication statistics, and performance report.

Both interfaces use the same MPI computation backend, ensuring that the underlying distributed algorithm remains consistent.

## 2. Objective of the Project

The primary objective is to understand and demonstrate the practical implementation of distributed computation using MPI.

The project aims to:

1. Divide large matrices into smaller blocks using two-dimensional block decomposition.
2. Distribute computational workloads among multiple MPI processes.
3. Perform matrix multiplication concurrently across independent processes.
4. Demonstrate inter-process communication using MPI collective operations.
5. Reconstruct the final result from the output blocks returned by individual processes.
6. Verify the distributed result against a sequential matrix multiplication result.
7. Measure execution time, speedup, and parallel efficiency to evaluate performance.

The project also demonstrates how distributed computation can be visualized and monitored through a desktop application.

## 2A. Changes From the Reference Version

This version is a modified copy of the reference project. The main changes are:

- **Shared matrix generation:** the MPI worker now calls `generate_matrices()` from `src/matrix_operations.py` instead of repeating the random-generation code.
- **Reproducible runs:** setting the `DMM_SEED` environment variable fixes the random inputs, so a run can be repeated exactly. Without it, each run uses fresh random matrices.
- **Oversubscription support:** `MPIEXEC_OPTIONS` in `config.py` passes `--oversubscribe` to `mpiexec`, so the 4-rank demonstration also runs on machines with fewer than four CPU cores.
- **Additional tests:** the test suite now covers seeded matrix generation and the speedup, efficiency, and byte-formatting helpers (13 tests in total).
- **Version and interface text:** the application version is now 1.3.0, and the GUI subtitle has been updated.
- **New screenshots and results:** all GUI screenshots and the CLI/GUI result folders were regenerated from runs of this version, replacing the reference project's runs.

The distributed algorithm (2-D block decomposition, MPI_Scatter, MPI_Barrier, MPI_Gather) is unchanged.

---

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Matrix generation, block operations, and sequential reference multiplication |
| MPI | Communication and coordination between processes |
| mpi4py | Python interface for MPI |
| Open MPI | MPI implementation and process execution |
| PySide6 | Graphical user interface |
| Linux / Ubuntu | Development and execution environment |

## 4. Basic Working Principle

### 4.1 Matrix Multiplication

Consider two square matrices:

- Matrix A
- Matrix B

The objective is to calculate their product:

$$
C = A \times B
$$

For ordinary matrix multiplication, each element of the resulting matrix is calculated as:

$$
C_{ij} = \sum_{k=0}^{N-1} A_{ik}B_{kj}
$$

For large matrices, this operation involves a considerable number of calculations.

Instead of executing the entire operation within one process, this project divides the matrices into smaller blocks and distributes the output calculations among multiple MPI processes.

### 4.2 Example: 1000 × 1000 Matrices with 4 MPI Processes

For the demonstration, consider:

- Matrix A: 1000 × 1000
- Matrix B: 1000 × 1000
- Number of MPI processes: 4
- Block dimensions: 100 × 100

Each matrix is divided into blocks of size 100 × 100.

Therefore:

$$
\frac{1000}{100}=10
$$

Each matrix contains a 10 × 10 grid of blocks.

The resulting matrix C also contains:

$$
10 \times 10 = 100 \text{ output blocks}
$$

The four MPI processes are organized into a 2 × 2 process grid.

Each process is assigned 25 output blocks.

| MPI Process | Grid Position | Output Block Rows | Output Block Columns | Output Blocks |
|---|---|---|---|---:|
| Rank 0 | (0, 0) | 0, 2, 4, 6, 8 | 0, 2, 4, 6, 8 | 25 |
| Rank 1 | (0, 1) | 0, 2, 4, 6, 8 | 1, 3, 5, 7, 9 | 25 |
| Rank 2 | (1, 0) | 1, 3, 5, 7, 9 | 0, 2, 4, 6, 8 | 25 |
| Rank 3 | (1, 1) | 1, 3, 5, 7, 9 | 1, 3, 5, 7, 9 | 25 |

Thus, the 100 output blocks are distributed evenly among the four processes.

### 4.3 Distribution of Input Blocks

Each process receives the input blocks required to calculate its assigned output blocks.

The distribution follows two rules:

- Matrix A is distributed according to the process-grid row.
- Matrix B is distributed according to the process-grid column.

For example:

- Rank 0 receives the required even-indexed block rows of A and even-indexed block columns of B.
- Rank 1 receives the same A block rows but odd-indexed block columns of B.
- Rank 2 receives odd-indexed block rows of A and even-indexed block columns of B.
- Rank 3 receives odd-indexed block rows of A and odd-indexed block columns of B.

Each process receives:

- 50 blocks from Matrix A.
- 50 blocks from Matrix B.
- 100 input blocks in total.

Some input blocks are replicated across processes belonging to the same process-grid row or column. This ensures that every process has the data needed for its assigned calculations.

### 4.4 Parallel Computation

Each process independently calculates its assigned output blocks.

For example, an individual output block is calculated as:

$$
C_{ij} =
A_{i0}B_{0j}+
A_{i1}B_{1j}+
\cdots+
A_{i9}B_{9j}
$$

Each output block therefore requires ten block multiplications and their accumulation.

Since each block is 100 × 100, all four processes can work on their assigned output blocks concurrently.

After computation, all output blocks are returned to Rank 0, which reconstructs the complete 1000 × 1000 result matrix.

### 4.5 MPI Communication

The project uses MPI collective communication operations.

| MPI Operation | Purpose |
|---|---|
| `MPI_Barrier` | Synchronizes all processes before the parallel computation phase. |
| `MPI_Scatter` | Distributes the prepared input blocks and workload assignments from Rank 0 to the processes. |
| `MPI_Gather` | Collects calculated output blocks from all processes at Rank 0. |
| `MPI_Gather` | Collects per-process performance and workload statistics at Rank 0. |

The implementation uses collective communication rather than simulated worker-to-worker communication.

**Note:** The four MPI processes in this demonstration execute on a single computer. They are independent MPI processes, not four separate physical computers.

## 5. Technology Implementation

The project combines NumPy and MPI to perform distributed matrix multiplication.

**NumPy** is used for:

- Generating random input matrices.
- Performing matrix multiplication on individual blocks.
- Calculating the sequential reference result.
- Comparing the sequential and distributed results.

**mpi4py and Open MPI** are responsible for:

- Creating and managing MPI processes.
- Distributing input data.
- Synchronizing processes.
- Collecting output blocks.
- Gathering process-level statistics.

**PySide6** provides the graphical interface, while the CLI provides a terminal-based execution environment.

Both interfaces invoke the same MPI computation backend.

## 6. Command Line Interface (CLI)

The CLI allows users to execute distributed matrix multiplication directly from the terminal.

Run the following command:

```bash
python main.py --cli
```

The application displays the available matrix dimensions and asks the user to select the required matrix size and number of MPI processes.

For this demonstration:

```text
DISTRIBUTED MATRIX MULTIPLICATION — TERMINAL MODE

Available matrix dimensions:
  1. 50 × 50  (block 10 × 10)
  2. 100 × 100  (block 25 × 25)
  3. 250 × 250  (block 25 × 25)
  4. 500 × 500  (block 50 × 50)
  5. 1000 × 1000  (block 100 × 100)

Select matrix option [1/2/3/4/5] (default 2): 5
Number of MPI processes [1/2/4/8] (default 4): 4
```

The application configures the workload and launches four MPI processes.

### 6.1 Execution Trace

During execution, the terminal displays the major computation stages (captured from the modified version's run):

```text
[MPI] Preparing matrices and the distributed workload...
[MPI] Matrices A and B generated.
[MPI] Sequential reference result computed.
[MPI] 2-D block decomposition and process assignments prepared.
      Rank 0: 25 output blocks; A block-rows [0, 2, 4, 6, 8]; B block-columns [0, 2, 4, 6, 8]
      Rank 1: 25 output blocks; A block-rows [0, 2, 4, 6, 8]; B block-columns [1, 3, 5, 7, 9]
      Rank 2: 25 output blocks; A block-rows [1, 3, 5, 7, 9]; B block-columns [0, 2, 4, 6, 8]
      Rank 3: 25 output blocks; A block-rows [1, 3, 5, 7, 9]; B block-columns [1, 3, 5, 7, 9]
[MPI] MPI_Scatter started: distributing input blocks to ranks.
[MPI] MPI_Scatter completed: all ranks received their input data.
[MPI] MPI_Barrier completed: all ranks entered parallel computation.
[Rank 3] completed 25/25 output blocks in 0.299505 s.
[Rank 2] completed 25/25 output blocks in 0.301144 s.
[Rank 0] completed 25/25 output blocks in 0.416315 s.
[Rank 1] completed 25/25 output blocks in 0.420476 s.
[MPI] MPI_Gather completed: output blocks returned to rank 0.
[MPI] All ranks completed their assigned computation.
[MPI] Verifying the distributed result against the sequential result...
```

The execution trace demonstrates how input distribution, synchronization, parallel computation, and result collection take place.

### 6.2 Computation and Performance Report

After completing the computation, the application displays a detailed report. The values below are from an actual 1000 × 1000, four-process run of this modified version:

```text
DISTRIBUTED MATRIX MULTIPLICATION — COMPUTATION REPORT
============================================================================
Matrix dimensions       : 1000 × 1000
Block dimensions        : 100 × 100
Output blocks           : 100
MPI processes           : 4
Process grid            : 2 × 2
Matrix generation       : 0.026595 s
Sequential execution    : 1.307470 s
Distributed total       : 0.510698 s
Max-rank distribution   : 0.085467 s
Max-rank computation    : 0.420476 s
Max-rank output gather  : 0.120061 s
Statistics gather       : 0.000105 s
Speedup                 : 2.560×
Parallel efficiency     : 64.0%
Verification            : PASSED (maximum absolute error: 0)
```

### 6.3 Per-Process Details

The CLI also displays individual process information, including the MPI rank, hostname, process ID, number of output blocks, input blocks, communication payload, and computation time. Values from the same run:

| Rank | Output Blocks | Input Blocks | Received | Sent | Compute Time |
|---:|---:|---:|---:|---:|---:|
| 0 | 25 | 100 | 6.0 MB | 24.0 MB | 0.416315 s |
| 1 | 25 | 100 | 8.0 MB | 2.0 MB | 0.420476 s |
| 2 | 25 | 100 | 8.0 MB | 2.0 MB | 0.301144 s |
| 3 | 25 | 100 | 8.0 MB | 2.0 MB | 0.299505 s |

The communication byte counts represent logical NumPy application payloads. MPI protocol and runtime overhead are excluded.

### 6.4 Result Preview

The terminal also displays a small preview of the resulting matrix (top-left corner):

```text
       24065     24090     23982     24366     25507     24664
       25598     25299     25118     24929     26327     25606
       25461     24447     24627     24892     26370     25749
       24474     24509     24194     24245     25324     24942
       24848     24176     24924     24826     26138     25374
       25244     24379     24989     24876     26044     25291
```

The complete result matrix and computation report are saved automatically.

- `result_matrix.npy` — complete output matrix.
- `report.json` — execution details and performance statistics.

Each execution creates a separate timestamped directory inside the `results/` folder.

## 7. Graphical User Interface (GUI)

The project also provides a PySide6-based graphical interface for configuring and observing distributed matrix multiplication.

Launch the GUI using:

```bash
python main.py --gui
```

The GUI provides configuration controls, execution status, an MPI process visualizer, a matrix decomposition view, performance statistics, and the final computation result.

The following screenshots demonstrate the GUI using 1000 × 1000 matrices and four MPI processes.

### 7.1 Initial Configuration

![GUI initial configuration](screenshots/gui-01-initial-state.png)

The initial screen allows the user to configure the computation.

The available settings include:

- Matrix dimensions.
- Number of MPI processes.
- Automatically selected block dimensions.

For this demonstration, the selected configuration is:

```text
Matrix dimensions : 1000 × 1000
MPI processes     : 4
Block dimensions  : 100 × 100
Block grid        : 10 × 10
Output blocks     : 100
```

Clicking **Start distributed multiplication** begins execution.

### 7.2 Distributed Computation Lifecycle

![Distributed computation lifecycle](screenshots/gui-02-computation-lifecycle.png)

The lifecycle section displays the different stages of distributed computation and their execution states.

The stages include:

1. Matrix generation.
2. Sequential reference computation.
3. Two-dimensional block decomposition.
4. MPI Scatter.
5. Parallel computation.
6. MPI Gather.
7. Result verification and report generation.

The interface updates the stage information as the actual computation progresses.

This helps users understand the complete execution sequence without having to interpret terminal logs.

### 7.3 Two-Dimensional Matrix Block Decomposition

![2D matrix block decomposition](screenshots/gui-03-block-decomposition.png)

This section visually represents how the input and output matrices are divided into smaller blocks.

It contains three panels:

**Matrix A:** Displays the input blocks distributed according to the process-grid rows.

**Matrix B:** Displays the input blocks distributed according to the process-grid columns.

**Output Matrix C:** Displays the output blocks and identifies their owning MPI processes using different colours.

For the 1000 × 1000 example, each matrix is represented as a 10 × 10 grid of 100 × 100 blocks.

The colours in Matrix C help distinguish which process is responsible for calculating each output block.

### 7.4 MPI Process Grid and Communication Trace

![MPI process grid and communication trace](screenshots/gui-04-process-grid-and-communication.png)

This section displays the four MPI processes and their assigned workloads.

Each process card contains information such as:

- MPI rank and process-grid position.
- Hostname and process ID.
- Number of assigned output blocks.
- Input block rows from Matrix A.
- Input block columns from Matrix B.
- Distribution, computation, and gather timings.

The communication trace on the right displays the actual execution events, including:

- Matrix generation.
- Process workload preparation.
- MPI Scatter.
- MPI Barrier.
- Completion of individual process computations.
- MPI Gather.
- Collection of process statistics.
- Final verification.

The visualizer is based on the actual workload assignments and execution events generated by the MPI backend.

### 7.5 Performance Dashboard

![Performance dashboard](screenshots/gui-05-performance.png)

The Performance tab provides an overview of the computational performance.

It contains three major sections.

**Performance Overview**

Displays:

- Speedup.
- Parallel efficiency.
- Distributed execution time.
- Sequential reference execution time.

**Timing Breakdown**

Displays the time spent in the distributed execution phases.

**Per-Process Workload and Communication**

Provides a detailed table containing:

- MPI rank.
- Hostname.
- Process ID.
- Output blocks.
- Input blocks.
- Received and sent payload sizes.
- Distribution time.
- Computation time.
- Gather time.
- Process-grid position.

This section helps compare the workload and execution behaviour of individual MPI processes.

### 7.6 Final Results and Verification

![Final computation results](screenshots/gui-06-results.png)

After completing the computation, the Results tab displays the final computation report.

For the GUI demonstration shown above (a separate run of this modified version):

```text
Matrix dimensions     : 1000 × 1000
Block dimensions      : 100 × 100
MPI processes         : 4
Process grid          : 2 × 2
Output blocks         : 100

Sequential execution : 1.078121 s
Distributed total    : 0.617435 s

Speedup              : 1.746×
Parallel efficiency  : 43.7%

Verification         : PASSED
Maximum error        : 0
```

The result matrix preview displays the top-left portion of the calculated matrix.

The saved output section provides the location of the generated result files and an option to open the execution directory.

**Note:** The GUI and CLI screenshots represent separate executions. Since new random matrices are generated for each run and execution timings depend on system conditions, their numerical matrix values and performance measurements are expected to differ.

## 8. Performance Evaluation

The application compares the distributed execution with a sequential NumPy reference implementation.

Two important performance measures are calculated.

### 8.1 Speedup

Speedup measures how much faster the distributed execution is compared with sequential execution.

$$
\text{Speedup} = \frac{T_{\text{sequential}}}{T_{\text{distributed}}}
$$

For the CLI demonstration:

$$
\text{Speedup} = \frac{1.307470}{0.510698}
$$

$$
\text{Speedup} \approx 2.560
$$

The distributed execution was approximately 2.56 times faster than the sequential reference in that particular run.

### 8.2 Parallel Efficiency

Parallel efficiency measures how effectively the available processes are utilized.

$$
\text{Efficiency} = \frac{\text{Speedup}}{P} \times 100
$$

where $P$ represents the number of MPI processes.

For four processes:

$$
\text{Efficiency} = \frac{2.560}{4} \times 100
$$

$$
\text{Efficiency} \approx 64.0\%
$$

The observed performance depends on matrix size, system load, communication overhead, and available hardware resources.

These measurements are experimental results from the demonstration environment, not guaranteed performance values for every computer.

## 9. Project Structure

```text
DS-assignment-distributed-matrix-multiplication/
│
├── gui/
│   ├── __init__.py
│   └── main_window.py
│
├── src/
│   ├── __init__.py
│   ├── cli.py
│   ├── matrix_operations.py
│   ├── mpi_communication.py
│   ├── mpi_worker.py
│   └── performance.py
│
├── tests/
│   ├── __init__.py
│   └── test_matrix.py
│
├── results/
│   ├── 1000x1000_CLI/
│   └── 1000x1000_GUI/
│
├── config.py
├── main.py
├── requirements.txt
├── setup_ubuntu.sh
├── .gitignore
└── README.md
```

### Important Files

| File | Responsibility |
|---|---|
| `main.py` | Application entry point and GUI/CLI selection |
| `config.py` | Matrix dimensions, block sizes, and process configuration |
| `src/cli.py` | Terminal-based interface and execution report |
| `src/matrix_operations.py` | Matrix generation and sequential multiplication |
| `src/mpi_communication.py` | Process-grid creation and block distribution |
| `src/mpi_worker.py` | MPI execution and distributed matrix multiplication |
| `src/performance.py` | Speedup and parallel efficiency calculations |
| `gui/main_window.py` | PySide6 graphical interface |
| `tests/test_matrix.py` | Unit tests for matrix operations and block distribution |
| `setup_ubuntu.sh` | Automated Python environment setup |

## 10. How to Install and Run the Project

The following instructions explain how to reproduce the project on an Ubuntu Linux system.

### Step 1: Install Prerequisites

Update the package lists:

```bash
sudo apt update
```

Install Python, virtual environment support, build tools, and Open MPI:

```bash
sudo apt install -y \
    python3 \
    python3-venv \
    python3-pip \
    python3-dev \
    build-essential \
    openmpi-bin \
    libopenmpi-dev
```

Verify that Open MPI is available:

```bash
mpiexec --version
```

### Step 2: Clone the Repository

Clone the project from GitHub:

```bash
git clone https://github.com/birajkalita008/DS-assignment-distributed-matrix-multiplication.git
```

Navigate into the project directory:

```bash
cd DS-assignment-distributed-matrix-multiplication
```

### Step 3: Set Up the Python Environment

Make the setup script executable:

```bash
chmod +x setup_ubuntu.sh
```

Run the setup script:

```bash
./setup_ubuntu.sh
```

This script automatically:

1. Checks for Open MPI and Python.
2. Creates a Python virtual environment named `.venv`.
3. Activates the environment.
4. Upgrades pip.
5. Installs the dependencies listed in `requirements.txt`.

The required Python packages are:

```text
numpy
mpi4py
PySide6
```

### Step 4: Activate the Virtual Environment

```bash
source .venv/bin/activate
```

Verify the installed dependencies:

```bash
python -c "import numpy, mpi4py, PySide6; print('All dependencies installed successfully.')"
```

### Step 5: Run the Graphical Interface

```bash
python main.py --gui
```

Select the matrix size and number of MPI processes from the graphical interface.

For the demonstration, select:

```text
Matrix dimensions : 1000 × 1000
MPI processes     : 4
```

Click **Start distributed multiplication** to execute the computation.

### Step 6: Run the Command Line Interface

```bash
python main.py --cli
```

Select:

```text
Matrix option : 5
MPI processes : 4
```

The application will execute the distributed calculation and display the execution trace and performance report.

### Step 7: Run Directly with Configuration Arguments

The CLI also supports non-interactive execution:

```bash
python main.py --cli --size 1000 --processes 4
```

This directly launches the 1000 × 1000 matrix multiplication using four MPI processes.

### Step 8: Run the Unit Tests

The project includes unit tests for matrix configuration, process-grid selection, block distribution, and result reconstruction.

Execute them using:

```bash
python -m unittest discover -s tests -v
```

### Step 9: Access the Generated Results

Every execution creates a timestamped directory inside the `results/` folder.

Each execution directory contains:

```text
results/
└── run_timestamp/
    ├── report.json
    └── result_matrix.npy
```

The JSON report contains the configuration, process information, communication statistics, timing measurements, and verification status.

The NumPy file stores the complete resulting matrix.

## 11. Supported Configurations

The application currently supports the following matrix dimensions and recommended block sizes.

| Matrix Dimensions | Block Dimensions | Output Block Grid | Total Output Blocks |
|---:|---:|---:|---:|
| 50 × 50 | 10 × 10 | 5 × 5 | 25 |
| 100 × 100 | 25 × 25 | 4 × 4 | 16 |
| 250 × 250 | 25 × 25 | 10 × 10 | 100 |
| 500 × 500 | 50 × 50 | 10 × 10 | 100 |
| 1000 × 1000 | 100 × 100 | 10 × 10 | 100 |

Supported MPI process counts:

```text
1, 2, 4, 8
```

The process grid is selected automatically according to the number of MPI processes.

## 12. Conclusion

This project demonstrates the practical implementation of distributed matrix multiplication using MPI and two-dimensional block decomposition.

By dividing the matrices into smaller blocks and distributing the output calculations among multiple MPI processes, the application performs parallel computation and reconstructs the final result using collective communication.

The project also demonstrates process synchronization, workload distribution, result gathering, numerical verification, and performance evaluation.

The availability of both GUI and CLI interfaces makes it possible to observe the same distributed computation through either a visual dashboard or a terminal-based execution trace.

Overall, the project provides a practical demonstration of how MPI can be used to distribute computational workloads and improve execution performance for matrix operations.

---

**Developed by: Himangshu Borah**  
**Roll Number: 230710007015**