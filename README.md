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

The `chrono` branch is Project Chrono 10.0.0 (commit `9faf13dd8`, tagged `10.0.0` in projectchrono/chrono) plus six
commits with the changes used in the paper; see
https://github.com/uwsbel/GPU-Linear-Systems/compare/9faf13dd8...chrono.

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

Pardiso needs about 70 GB of host memory for the 600×600 panel. On a smaller machine, run fewer sizes (see
`PANELS`, `RIGS` and `GRIDS` below).

## Build

### 1. Chrono (branch `chrono`)

```bash
git clone --single-branch -b chrono https://github.com/uwsbel/GPU-Linear-Systems chrono
cmake -S chrono -B chrono-build -DCMAKE_BUILD_TYPE=Release \
      -DCH_ENABLE_MODULE_PARDISO_MKL=ON -DCH_ENABLE_MODULE_CUDSS=ON -DCH_ENABLE_MODULE_VEHICLE=ON
cmake --build chrono-build
```

Load the oneMKL environment first (`source /opt/intel/oneapi/setvars.sh`, or your install's equivalent). If cmake
does not find cuDSS, pass `-Dcudss_DIR=<cuDSS install>/lib/cmake/cudss`. Thrust is not needed.

On a machine with several CUDA or oneMKL versions installed (these apply to the driver build below too):

- Put the `bin` folder of the CUDA version that matches your cuDSS build (12.x or 13.x) first in `PATH`, and pass
  `-DCUDAToolkit_ROOT=<that CUDA install>`; otherwise cmake may pick up an older `nvcc`.
- Pass `-DMKL_DIR=$MKLROOT/lib/cmake/mkl`, so that cmake uses the oneMKL loaded by `setvars.sh`.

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
cmake --build build
```

## Quick try with the sample matrices

`data/sample/` holds the two smallest systems of the paper, the 10×10 panel (n = 1,507) and one tire rig
(n = 24,687), exported with the `chrono` branch.

```bash
gunzip -k data/sample/*/*.gz
build/run_pardiso data/sample/panel_10x10/solve_4_0 --threads 16
build/run_cudss   data/sample/panel_10x10/solve_4_0
build/run_pardiso data/sample/rigs_1/solve_201_0 --threads 16
build/run_cudss   data/sample/rigs_1/solve_201_0
```

A system is given by the path prefix of its files: `<prefix>_Z.dat` (matrix), `<prefix>_rhs.dat` (right-hand
side), and `<prefix>_Dv.dat` and `<prefix>_Dl.dat` (Chrono's solution). Each driver prints the time of the
analysis, factorization and solve phases, the relative error against Chrono's solution, and the relative backward
error. `--threads` sets the number of Pardiso threads (default: the oneMKL default).

## Reproduce the paper

The scripts are plain loops, run from the repository root. They take their settings from environment variables:

| Variable | Meaning | Default |
|----------|---------|---------|
| `CHRONO_BUILD` | Chrono build directory (for `export.sh` and `endtoend.sh`) | (required) |
| `DRIVERS_BUILD` | driver build directory | `build` |
| `OUT` | where matrices and logs are written | `out` |
| `PANELS` | panel grids to export | `10 20 30 40 50 70 100 140 200 400 600` |
| `RIGS` | rig counts to export | `1 2 4 8 10 25 50 100` |
| `GRIDS` | panel grids for the end-to-end study | `10 20 30 40 50 70 100 140 200 300 400 500 600` |
| `REPS` | repetitions per case | 5 in `offline.sh`, 3 in `endtoend.sh` |
| `THREADS` | Pardiso threads, and Chrono assembly threads in `endtoend.sh` | 16 |

An empty `PANELS`, `RIGS` or `GRIDS` (for example `RIGS=""`) skips that set. Each script prints the sizes it will
run before it starts.

1. `scripts/export.sh` writes the Newton systems to `$OUT/matrices`: the panels at the first Newton iteration of
   the fourth step and the rigs at the first Newton iteration at t = 0.1 s.
2. `scripts/offline.sh` solves every exported system with Pardiso and cuDSS, `REPS` times each, and writes the
   logs to `$OUT/offline`. It sets `CUDA_MODULE_LOADING=EAGER`, so that the cuDSS GPU kernels are loaded when the
   program starts rather than inside the timed phases, as in the paper. The first cuDSS run on a new machine also
   compiles some GPU kernels and is slower; the median over `REPS` runs is not affected.
3. `scripts/endtoend.sh` runs the panel simulation (ten backward Euler steps) with each solver, with the analysis
   at every Newton iteration and with the analysis once, and writes the logs to `$OUT/endtoend`. The paper used 10
   repetitions for the grids up to 70×70 and 3 for the larger ones.
4. `scripts/summarize.py` reads the logs and prints the medians and speedups of Tables 1 and 2.

The exported matrices are large: the 600×600 panel alone takes about 30 GB of disk. To limit the space, export and
solve a few sizes at a time, for example `PANELS="400 600" RIGS="" scripts/export.sh`, then `scripts/offline.sh`,
then delete `$OUT/matrices` before the next sizes. The logs stay in `$OUT/offline`.

On the reference machine, the largest end-to-end run (600×600 panel, Pardiso, analysis at every call) takes about
35 minutes.

## Solver settings

These settings are fixed in the code:

- **cuDSS:** general (unsymmetric) matrix, no matching, pivot perturbation threshold 1e-8, no iterative
  refinement, hybrid memory and hybrid execution modes off.
- **Pardiso:** unsymmetric matrix with matching and scaling (the oneMKL default), iterative refinement only on
  perturbed pivots (`iparm[7] = 0`), `THREADS` threads.

Offline, cuDSS is timed with CUDA events after the matrix is on the device, and Pardiso with the host clock.
In the end-to-end runs, the linear-solve time includes the matrix transfer to the device.

## Notes

- The tire rig keeps a bug from the lab's original rig: with gravity along −z, the prescribed normal load is
  discarded and the chassis keeps its default mass. It is kept so that the exported matrices are the ones used in
  the paper; see `ChTireTestRig::CreateMechanism` on the `chrono` branch.

## Citation

<!-- TODO: add the reference once the paper is published -->
