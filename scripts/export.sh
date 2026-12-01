#!/bin/bash
# Export the Newton systems of the offline benchmark (Table 1, Fig. 2) with the Chrono programs.
#   panels: first Newton iteration of the fourth time step
#   rigs:   first Newton iteration at t = 0.1 s
# Usage: CHRONO_BUILD=<Chrono build directory> scripts/export.sh

: "${CHRONO_BUILD:?set CHRONO_BUILD to the Chrono build directory}"
OUT=${OUT:-out}
PANELS=${PANELS:-"10 20 30 40 50 70 100 140 200 400 600"}
RIGS=${RIGS:-"1 2 4 8 10 25 50 100"}
BIN=$(cd "$CHRONO_BUILD" && pwd)/bin

for g in $PANELS; do
    d=$OUT/matrices/panel_$g
    mkdir -p "$d"
    echo "panel ${g}x${g}"
    "$BIN/demo_FEA_ShellPanel_Pardiso" --grid "$g" --export_step 3 --export_dir "$d" > "$d/export.log" 2>&1 \
        || echo "  failed, see $d/export.log"
done

for r in $RIGS; do
    d=$OUT/matrices/rigs_$r
    mkdir -p "$d"
    echo "$r rigs"
    # The rig program writes into DEMO_OUTPUT/<r>_rigs under the current directory
    (cd "$d" && "$BIN/demo_VEH_ManyTireTestRig" --testrigs "$r" > export.log 2>&1 \
        && mv DEMO_OUTPUT/"${r}"_rigs/* . && rm -r DEMO_OUTPUT) \
        || echo "  failed, see $d/export.log"
done
