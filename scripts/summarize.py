#!/usr/bin/env python3
"""Medians and speedups from the logs of offline.sh (Table 1) and endtoend.sh (Table 2).

Usage: scripts/summarize.py [OUT directory, default: $OUT or out]

Offline: phase times in ms; cold-start speedup = total Pardiso / total cuDSS, steady-state speedup =
(factorization + solve) Pardiso / (factorization + solve) cuDSS.
End to end: wall time of the ten-step loop in s; the linear-solve time is Chrono's cumulative
analyze+factorize timer (which includes the matrix transfer for cuDSS) plus the solve phases.
"""
import glob
import os
import re
import statistics
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("OUT", "out")
NUMBER = r"([0-9.eE+-]+)"


def find(text, pattern):
    match = re.search(pattern, text)
    return float(match.group(1)) if match else None


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else float("nan")


def phase_seconds(text, name):
    return sum(float(x) for x in re.findall(rf"(?:CuDSS|PARDISO) {name} Phase\.\.\. Done in {NUMBER} ms", text)) / 1e3


# ------------------------------------------------------------------------------------------ offline
offline = {}
for path in glob.glob(f"{OUT}/offline/*.log"):
    solver, case = re.match(r"(pardiso|cudss)_(.+)_\d+\.log", os.path.basename(path)).groups()
    text = open(path, errors="replace").read()
    offline.setdefault(case, {}).setdefault(solver, []).append({
        "A": find(text, rf"Analysis time:\s*{NUMBER}"),
        "F": find(text, rf"Factorization time:\s*{NUMBER}"),
        "S": find(text, rf"Solve time:\s*{NUMBER}"),
        "be": find(text, rf"Backward [Ee]rror:\s*{NUMBER}"),
        "n": find(text, r"(?:dimension =|dimensions:)\s*(\d+)"),
    })


def case_order(case):
    kind, size = case.rsplit("_", 1)
    return (kind != "panel", int(size))


if offline:
    print("Offline benchmark (medians; times in ms)")
    print(f"{'case':>10} {'n':>9} | {'Pardiso A':>10} {'F':>9} {'S':>8} {'total':>9} | "
          f"{'cuDSS A':>9} {'F':>9} {'S':>8} {'total':>9} | {'cold':>5} {'steady':>6} | {'BE Pardiso':>10} {'BE cuDSS':>9}")
    for case in sorted(offline, key=case_order):
        P, C = offline[case].get("pardiso", []), offline[case].get("cudss", [])
        if not P or not C:
            continue
        p = {k: median(r[k] for r in P) for k in "AFS"}
        c = {k: median(r[k] for r in C) for k in "AFS"}
        cold = sum(p.values()) / sum(c.values())
        steady = (p["F"] + p["S"]) / (c["F"] + c["S"])
        print(f"{case:>10} {median(r['n'] for r in P):9.0f} | {p['A']:10.1f} {p['F']:9.1f} {p['S']:8.2f} "
              f"{sum(p.values()):9.1f} | {c['A']:9.1f} {c['F']:9.1f} {c['S']:8.2f} {sum(c.values()):9.1f} | "
              f"{cold:5.2f} {steady:6.2f} | {median(r['be'] for r in P):10.1e} {median(r['be'] for r in C):9.1e}")
    print()

# ------------------------------------------------------------------------------------------ end to end
endtoend = {}
for path in glob.glob(f"{OUT}/endtoend/*.log"):
    solver, analysis, grid = re.match(r"(Pardiso|CuDSS)_(every|once)_(\d+)_\d+\.log", os.path.basename(path)).groups()
    text = open(path, errors="replace").read()
    setup = re.findall(rf"timer analyze\+factorize:\s+{NUMBER} s", text)
    run = {
        "wall": find(text, rf"Wall time \(loop\)\s+:\s+{NUMBER}"),
        "solve": (float(setup[-1]) if setup else 0.0) + phase_seconds(text, "Solve"),
        "tip": re.findall(r"Final avg tip pos\s+:\s+\((.+)\) m", text),
    }
    endtoend.setdefault((int(grid), analysis), {}).setdefault(solver, []).append(run)

if endtoend:
    print("End-to-end study (medians; times in s for the ten-step loop)")
    print(f"{'grid':>5} {'analysis':>8} | {'Pardiso':>9} {'cuDSS':>9} {'speedup':>7} | "
          f"{'solve P':>9} {'solve C':>9} {'speedup':>7} | tip positions identical")
    for grid, analysis in sorted(endtoend, key=lambda k: (k[1] != "every", k[0])):
        P, C = endtoend[(grid, analysis)].get("Pardiso", []), endtoend[(grid, analysis)].get("CuDSS", [])
        if not P or not C:
            continue
        wp, wc = median(r["wall"] for r in P), median(r["wall"] for r in C)
        sp, sc = median(r["solve"] for r in P), median(r["solve"] for r in C)
        same_tip = len({tuple(r["tip"]) for r in P + C}) == 1
        print(f"{grid:>5} {analysis:>8} | {wp:9.2f} {wc:9.2f} {wp / wc:7.2f} | {sp:9.2f} {sc:9.2f} {sp / sc:7.2f} | {same_tip}")
