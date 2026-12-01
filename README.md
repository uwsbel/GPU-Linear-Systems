# GPU-Linear-Systems

Code to reproduce the results of

> G. Arivoli, H. Unjhawala, A. Jyothish Gopal, R. Serban, D. Negrut,
> *GPU-Accelerated Linear Solvers for Implicit Multibody Dynamics*.

The paper compares NVIDIA cuDSS (GPU) with Intel oneMKL Pardiso (CPU) on the Newton systems of implicit
multibody dynamics from two ANCF models in Project Chrono: a shell panel refined from 10×10 to 600×600 elements,
and 1 to 100 replicated airless-tire test rigs. It does so offline, on matrices exported from Chrono, and end to
end, inside Chrono's time-integration loop.

## What is in this repository

| Branch   | Contents |
|----------|----------|
| `main`   | Offline drivers (`run_pardiso`, `run_cudss`), run scripts, sample matrices, this README |
| `chrono` | Project Chrono 10.0.0 plus the changes used in the paper: the cuDSS solver module, the analysis-once option for backward Euler, the ANCF airless tire and replicated tire rigs, and the programs that export the matrices and run the end-to-end study |

The changes on `chrono` relative to upstream Chrono 10.0.0 are visible by comparing the tags `chrono-10.0.0` and
`jcnd-2026-chrono`.

| Paper | How to reproduce |
|-------|------------------|
| Table 1, Fig. 2 (offline benchmark) | `scripts/export.sh`, then `scripts/offline.sh`, then `scripts/summarize.py` |
| Table 2, Fig. 3 (end-to-end study)  | `scripts/endtoend.sh`, then `scripts/summarize.py` |

## Requirements

| Item | Minimum | Used in the paper |
|------|---------|-------------------|
| OS | Linux x86-64 | Ubuntu 24.04 |
| GPU | NVIDIA, compute capability 7.5 (Turing) or newer | RTX PRO 6000 Blackwell Max-Q, 96 GB |
| CUDA Toolkit | 12.8 or newer, same major version as the cuDSS build | 13.2 (driver 595.71) |
| cuDSS | 1.0.0 | 1.0.0 |
| oneMKL | a oneAPI release that provides `MKLConfig.cmake` | 2026.2 |
| CPU | x86-64 (Intel or AMD) | AMD Threadripper PRO 7975WX, 32 cores |
| Compiler | GCC 11 or Clang 14 (C++17) | GCC 13.3 |
| CMake | 3.18 | |
| Eigen (Chrono only) | 3.3 | 3.4.0 |

The minimums come from the cuDSS, oneMKL and Chrono documentation; only the right-hand column was tested.
Absolute times depend on the hardware; the speedups in the paper are for the machine above.

Memory grows with the problem size. Peak GPU memory reported by cuDSS:

| Case | Panel 100×100 | Panel 200×200 | Panel 400×400 | Panel 600×600 | 50 rigs | 100 rigs |
|------|---------------|---------------|---------------|---------------|---------|----------|
| GPU memory | 1.0 GB | 4.4 GB | 19.5 GB | 46.4 GB | 3.1 GB | 6.2 GB |

Pardiso needs about 70 GB of host memory for the 600×600 panel. On a smaller machine, run fewer sizes (see `SIZES`
below).

## Build

### 1. Chrono (branch `chrono`)

```bash
git clone --single-branch -b chrono https://github.com/uwsbel/GPU-Linear-Systems chrono
cmake -S chrono -B chrono-build -DCMAKE_BUILD_TYPE=Release \
      -DCH_ENABLE_MODULE_PARDISO_MKL=ON -DCH_ENABLE_MODULE_CUDSS=ON -DCH_ENABLE_MODULE_VEHICLE=ON
cmake --build chrono-build -j
```

Load the oneMKL environment first (`source /opt/intel/oneapi/setvars.sh`, or your install's equivalent). If cmake
does not find cuDSS, pass `-Dcudss_DIR=<cuDSS install>/lib/cmake/cudss`. Thrust is not needed.

This builds the three programs used by the scripts:

| Program | Purpose |
|---------|---------|
| `demo_FEA_ShellPanel_Pardiso` | Shell panel with Pardiso: matrix export, end-to-end runs |
| `demo_FEA_ShellPanel_CuDSS` | Shell panel with cuDSS: end-to-end runs |
| `demo_VEH_ManyTireTestRig` | Replicated tire rigs: matrix export |

### 2. Offline drivers (branch `main`)

```bash
git clone --single-branch -b main https://github.com/uwsbel/GPU-Linear-Systems
cd GPU-Linear-Systems
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Quick try with the sample matrices

`data/sample/` holds the two smallest systems of the paper, the 10×10 panel (n = 1,507) and one tire rig
(n = 24,687), exported with the `chrono` branch.

```bash
gunzip -k data/sample/*/*.gz
build/run_pardiso data/sample/panel_10x10/solve_4_0 --threads 16
build/run_cudss   data/sample/panel_10x10/solve_4_0
```

A system is given by the path prefix of its files: `<prefix>_Z.dat` (matrix), `<prefix>_rhs.dat` (right-hand
side), and `<prefix>_Dv.dat` and `<prefix>_Dl.dat` (Chrono's solution). Each driver prints the time of the
analysis, factorization and solve phases, the relative error against Chrono's solution, and the relative backward
error. `--threads` sets the number of Pardiso threads (default: the oneMKL default).

## Reproduce the paper

The scripts are plain loops. They take their settings from environment variables:

<!-- TODO(M3): final variable names and defaults -->
| Variable | Meaning | Default |
|----------|---------|---------|
| `CHRONO_BUILD` | Chrono build directory | (required) |
| `DRIVERS_BUILD` | driver build directory | `./build` |
| `OUT` | where matrices and logs are written | `./out` |
| `SIZES` | panel grids and rig counts to run | the paper's sizes |
| `REPS` | repetitions per case | 5 offline, 3 end to end |
| `PARDISO_THREADS` | Pardiso threads | the paper's value |

1. `scripts/export.sh` writes the Newton-system matrices: panels 10×10 to 600×600 (first Newton iteration of the
   fourth step) and 1 to 100 rigs (first Newton iteration at t = 0.1 s). The full set takes about 12 GB of disk.
2. `scripts/offline.sh` solves every matrix with Pardiso and cuDSS, `REPS` times each.
3. `scripts/endtoend.sh` runs the panel simulation (ten backward Euler steps) with each solver, with the analysis
   at every Newton iteration and with the analysis once, for the 13 grids from 10×10 to 600×600.
4. `scripts/summarize.py` reads the logs and prints the medians and speedups in Tables 1 and 2.

On the reference machine, the largest end-to-end run (600×600 panel, Pardiso, analysis at every call) takes about
35 minutes.

## Solver settings

These settings are fixed in the code:

- **cuDSS:** general (unsymmetric) matrix, no matching, pivot perturbation threshold 1e-8, no iterative
  refinement, hybrid memory and hybrid execution modes off.
- **Pardiso:** unsymmetric matrix with matching and scaling (the oneMKL default), iterative refinement only on
  perturbed pivots (`iparm[7] = 0`), `PARDISO_THREADS` threads.

Offline, cuDSS is timed with CUDA events after the matrix is on the device, and Pardiso with the host clock.
In the end-to-end runs, the linear-solve time includes the host-device transfers.

## Notes

- The tire rig keeps a bug from the lab's original rig: with gravity along −z, the prescribed normal load is
  discarded and the chassis keeps its default mass. It is kept so that the exported matrices are the ones used in
  the paper; see `ChTireTestRig::CreateMechanism` on the `chrono` branch.

## Citation

<!-- TODO: add the reference once the paper is published -->
