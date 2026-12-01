#!/bin/bash
# End-to-end study (Table 2, Fig. 3): shell panel, ten backward Euler steps, with Pardiso and with cuDSS,
# with the analysis at every Newton iteration and with the analysis once, REPS times each.
# Usage: CHRONO_BUILD=<Chrono build directory> scripts/endtoend.sh

: "${CHRONO_BUILD:?set CHRONO_BUILD to the Chrono build directory}"
OUT=${OUT:-out}
GRIDS=${GRIDS-"10 20 30 40 50 70 100 140 200 300 400 500 600"}
REPS=${REPS:-3}
THREADS=${THREADS:-16}
BIN=$CHRONO_BUILD/bin

echo "grids: ${GRIDS:-none}; repetitions: $REPS; threads: $THREADS"

mkdir -p "$OUT/endtoend"
for g in $GRIDS; do
    for solver in Pardiso CuDSS; do
        for analysis in every once; do
            flag=""
            [ "$analysis" = once ] && flag="--analyze_once"
            echo "panel ${g}x${g}, $solver, analysis $analysis"
            for i in $(seq "$REPS"); do
                "$BIN/demo_FEA_ShellPanel_$solver" --grid "$g" --nthreads "$THREADS" $flag \
                    > "$OUT/endtoend/${solver}_${analysis}_${g}_$i.log" 2>&1
            done
        done
    done
done
