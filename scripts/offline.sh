#!/bin/bash
# Offline benchmark (Table 1, Fig. 2): solve every exported system with Pardiso and cuDSS, REPS times each.
# Usage: scripts/offline.sh   (after scripts/export.sh)

OUT=${OUT:-out}
DRIVERS_BUILD=${DRIVERS_BUILD:-build}
REPS=${REPS:-5}
THREADS=${THREADS:-16}

# Load the cuDSS GPU kernels when the program starts, not inside the timed phases (as in the paper)
export CUDA_MODULE_LOADING=EAGER

echo "cases: $(cd "$OUT/matrices" 2>/dev/null && ls -d */ | tr -d / | tr '\n' ' ')"
echo "repetitions: $REPS; Pardiso threads: $THREADS"

mkdir -p "$OUT/offline"
for d in "$OUT"/matrices/*/; do
    case=$(basename "$d")
    z=$(ls "$d"solve_*_0_Z.dat 2>/dev/null | head -1)
    if [ -z "$z" ]; then
        echo "$case: no exported matrix, skipped"
        continue
    fi
    prefix=${z%_Z.dat}
    echo "$case"
    for i in $(seq "$REPS"); do
        "$DRIVERS_BUILD/run_pardiso" "$prefix" --threads "$THREADS" > "$OUT/offline/pardiso_${case}_$i.log" 2>&1
        "$DRIVERS_BUILD/run_cudss" "$prefix" > "$OUT/offline/cudss_${case}_$i.log" 2>&1
    done
done
