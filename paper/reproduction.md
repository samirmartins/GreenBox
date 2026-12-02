# Reproduction of the GreenBox paper

There are two distinct workflows. Archived-data reanalysis and the table and figure generators read existing results. Experiment entry points identify models, simulate trajectories or measure execution and require the corresponding platform. The paper used the archived results.

## Reanalyse the archived results

Clone the GreenBox repository (https://github.com/thalitanazare/GreenBox) and run every command from its root with Python 3.10 or later. The experiment scripts, archived results, derived tables and figures are under `paper/`, next to the `greenbox/` package.

```sh
python paper/experiments/analyse_archived.py
```

This script uses only the Python standard library. It never imports the identification pipeline, invokes a compiler or executes a model. Its inputs are `runtime.json`, `platforms.json`, `benchmarks.json` and `rho.json` under `paper/results/windows/`. Input SHA-256 hashes are recorded in `paper/analysis/archived_summary.json`.

Outputs include the fixed-candidate-pool comparison, descriptive runtime diagnostics, all archived paired decimal timings in CSV, and their LaTeX tables. The raw experiment records are never overwritten.

The fixed-pool comparison uses the saved candidate order, term counts, test scores and complexities. Multiplication counts are recovered from the calibrated cost and checked for integer consistency. It applies the normalisation and tie policy of `choose_from_pool`, before re-estimation and boundedness fallback. It does not reconstruct missing candidate equations or new validation trajectories. A term objective may generate a different pool in a complete identification run, which is a separate comparison.

Runtime diagnostics evaluate the raw processor-latency sum against archived C timings. Affine regression and Spearman correlation describe association. Median absolute percentage error evaluates the uncorrected prediction. Regression fits are not held-out corrections and are not applied by the software.

The paired decimal table retains all 15 method-specific records, including repeated model pairs. Positive saving means the calibrated selection is faster. Validation scores accompany each pair, so accuracy differences are visible. The archive does not retain repeat timing distributions or paired binary128 execution timings.

## Regenerate tables and figures

The original generators require NumPy and Matplotlib. The table generator also reads the bundled input data to recover sample counts, without identifying models. They are independent of the measurement driver.

```sh
python paper/experiments/make_tables.py
python paper/experiments/make_figures.py
python paper/experiments/analyse_archived.py
```

Tables are written to `paper/tables/` and figures to `paper/figures/`.

## Experimental environment recorded in the archive

| Component | Recorded information | Evidence |
|---|---|---|
| Host | Windows 11, AMD64, Intel Core i5-8500 at 3.00 GHz | Windows result JSON metadata |
| Python | 3.14.5 | Windows result JSON metadata |
| NumPy | 2.3.5 | Windows result JSON metadata |
| C compiler | `gcc`, version not recorded | `calibration.json` |
| Microcontroller targets | Cortex-M3 and Cortex-M4F, 32-bit and 64-bit floating point | `mcu.json` and `exp_mcu.py` |
| RISC-V target | MicroBlaze-V core 1.0, 128 KB local memory, RV32I/RV32IM/RV32IMF | `fpga.json` |
| FPGA tools | Default paths in the script refer to release 2026.1 | `exp_fpga.py`, configured defaults rather than captured version output |
| Package | NumPy required, SciPy optional for MAT import | `pyproject.toml`, not a historical environment lock |

Exact versions or revisions of GCC, Arm/RISC-V toolchains, Vivado, Unicorn, SysIdentPy, MATLAB, System Identification Toolbox, NonSysId, R, narmax and plotting tools were not archived with the results. No current local version is substituted for a historical version. Recover these from the original experimental machine or retained installation records before claiming a fully pinned replication environment.

The machine-readable environment companion is `paper/analysis/reproduction_manifest.json`. It lists the recorded host and the SHA-256 hashes of the archived result files and experiment scripts. The full tool environment used for the measurements remains unrecorded.

## Archived equations

`paper/analysis/frozen_narx_models.json` preserves the 22 distinct equations, coefficients and available scores from the archived latency run. It can be inspected without a new identification run.

The three reproduction routes must be kept separate.

| Route | Available material | What remains unverified |
|---|---|---|
| Recalculate published numerical analyses | Archived results, `analyse_archived.py`, hashes and derived tables | Independent replication of the measurements |
| Evaluate the archived equations | `benchmarks.json`, `frozen_narx_models.json`, input data and `exp_runtime.py` | New timing results and their uncertainty on another environment |
| Identify models from the data again | The `greenbox` package, the experiment scripts and the example data | Unrecorded dependency versions |

`exp_runtime.py` reads model codes and coefficients from `benchmarks.json`, so repeating equation execution need not repeat identification. Such execution is a new measurement.

## Experiment stage map

The commands below describe how to repeat measurements. They can overwrite archived files, so preserve the original result directory first. The driver does not resolve dependencies for a manually selected subset.

| Stage | Entry point | Prerequisites and outputs |
|---|---|---|
| Processor and implementation calibration | `exp_calibration.py --machine windows` | Host C compiler, outputs `calibration.json` |
| Benchmark identification | `exp_benchmarks.py --machine windows` | Calibration and example data, outputs `benchmarks.json` |
| Python comparison methods | `exp_baselines.py --machine windows` | Benchmarks and SysIdentPy, outputs baselines and external configuration |
| Runtime | `exp_runtime.py --machine windows` | Calibration, benchmarks and C compiler |
| Ratio sensitivity | `exp_rho.py --machine windows` | Calibration and example data, reruns identification |
| Software arithmetic | `exp_platforms.py --machine windows` | Benchmarks, Python decimal, compatible compiler for optional binary128 calibration |
| Candidate analysis | `exp_selection.py --machine windows` | Calibration and example data, rebuilds candidate pools and validates candidates |
| Term and split analysis | `exp_terms.py --machine windows` | Calibration and benchmarks, reruns identification |
| Published structures | `exp_literature.py --machine windows` | Calibration, data and `literature_values.json` |
| Energy | `exp_energy.py --machine windows` | Benchmarks, C compiler and accessible Windows Energy Meter counters |
| Microcontrollers | `exp_mcu.py --machine windows` | Arm GNU toolchain and Unicorn, separate from the driver |
| FPGA | `exp_fpga.py --machine windows` | Vivado, MicroBlaze-V support, RISC-V GNU toolchain, supplied `fpga/` files |

Python entry points are under `paper/experiments/`. The driver `run_all.py --machine windows` includes the listed Python stages except microcontrollers. `--only` restricts stages but does not satisfy missing prerequisites. The complete driver includes FPGA and energy stages, which are not portable host-only commands.

Microcontroller tool discovery uses `ARM_GCC_BIN`. FPGA tools use `VIVADO_BIN` and `RISCV_GCC_BIN`; `FPGA_WORK` can select the working directory. Vivado licensing must be configured where required. Processor configuration, startup assembly, linker script and testbench are stored under `paper/experiments/fpga/`. No physical board was used for those cycle measurements.

MATLAB/NonSysId and R comparisons are separate from `run_all.py`.

```sh
matlab -batch "addpath('paper/experiments'); external_tools('PATH_TO_NonSysID')"
Rscript paper/experiments/external_narmax_r.R
```

The first command requires MATLAB with System Identification Toolbox and the NonSysId source. The second requires R with narmax and jsonlite. Both read `external_config.json` and currently write to the Windows result directory. Their versions are not recoverable from the archived output alone.

## Software tests

GreenBox includes unit, regression, data-format and synthetic-identification tests under `tests/`. Run them with `python -m pytest -q` from the repository root.
