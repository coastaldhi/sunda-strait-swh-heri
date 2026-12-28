r"""
run_all_r3.py  —  [R3-R2] run all round 3 analyses on THIS PC and compare with the cloud results
================================================================================================
FILE FOR: re-running every round 3 calculation on your PC, so that all numbers in the v7
manuscript / response letter have also been computed here.
  1. Runs r3_00 ... r3_05b and the Fig. S2 script, in order, with the .venv Python.
  2. Writes the PC results into a SEPARATE folder: revision_round3_R2\pc_run\
     (the cloud results in revision_round3_R2\ are NOT overwritten).
  3. Compares every CSV in pc_run\ with the cloud CSV of the same name and writes
     revision_round3_R2\pc_run\pc_vs_cloud.csv (largest difference per file).

HOW TO RUN (PowerShell, 2 lines):
    cd "H:\My Drive\000 KELAUTAN ITERA\001 penelitian\24 project selat sunda ML\DL_SelatSunda"
    & ".\.venv\Scripts\python.exe" revision_round3_R2\run_all_r3.py

Total time: about 1-3 minutes. Needs: pandas, numpy, matplotlib, scikit-learn, xgboost (all in .venv).
If one script fails, the others still run; the error is shown at the end.

HOW TO CHANGE:
    - Run only some scripts: edit SCRIPTS (comment out a line with #)
    - Comparison tolerance: TOL (difference below TOL counts as identical)
    - Output folder: PC_OUT
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent              # ...\DL_SelatSunda\revision_round3_R2
DL = HERE.parent                                     # ...\DL_SelatSunda
PC_OUT = HERE / "pc_run"
TOL = 1e-6
SCRIPTS = [
    "r3_00_check_baseline.py",       # point 0: paper numbers reproduce
    "r3_01_episodes.py",             # point 1: episodes, wave-dominated subset
    "r3_02_timing.py",               # point 2: 24 h / +-1 day windows, persistence rule
    "r3_03_index_form.py",           # point 3: multiplicative / gated forms, thresholds
    "r3_04_direct_classifier.py",    # point 4: direct classifiers (slowest, ~30-60 s)
    "r3_05_tails_dm.py",             # point 5: tail errors, Holm-corrected DM
    "r3_05b_paired_s2_s0.py",        # point 5: paired test S2 vs S0
    "r3_fig_threshold_sweep.py",     # Fig. S2 (uses r3_04 output from pc_run)
]


def compare(pc, cloud):
    a, b = pd.read_csv(pc), pd.read_csv(cloud)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return dict(status="DIFFERENT SHAPE/COLUMNS", max_abs_diff=np.nan, column="")
    worst, col, txt = 0.0, "", 0
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            d = np.nanmax(np.abs(x.to_numpy(float) - y.to_numpy(float))) if len(x) else 0.0
            if (x.isna() != y.isna()).any():
                d = np.inf
            if d > worst:
                worst, col = float(d), c
        else:
            txt += int(((x.astype(str) != y.astype(str)) & ~(x.isna() & y.isna())).sum())  # empty = empty
    status = "IDENTICAL" if worst <= TOL and txt == 0 else ("SMALL DIFF" if worst < 0.01 and txt == 0 else "CHECK")
    return dict(status=status, max_abs_diff=worst, column=col, text_cells_different=txt)


def main():
    os.chdir(DL)
    PC_OUT.mkdir(exist_ok=True)
    env = dict(os.environ, DL_BASE=str(DL), R3_OUT=str(PC_OUT), PYTHONIOENCODING="utf-8")
    failed = []
    for s in SCRIPTS:
        print(f"\n=== {s} ===", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, str(HERE / s)], env=env)
        print(f"--- {s}: {'OK' if r.returncode == 0 else 'FAILED'} ({time.time() - t0:.0f} s)")
        if r.returncode != 0:
            failed.append(s)

    rows = []
    for f in sorted(PC_OUT.glob("*.csv")):
        if f.name == "pc_vs_cloud.csv":
            continue
        cloud = HERE / f.name
        rows.append(dict(file=f.name, **(compare(f, cloud) if cloud.exists() else
                                         dict(status="NO CLOUD FILE", max_abs_diff=np.nan, column=""))))
    res = pd.DataFrame(rows)
    res.to_csv(PC_OUT / "pc_vs_cloud.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n================ PC vs cloud ================")
    print(res.to_string(index=False))
    print("\nIDENTICAL = same numbers; SMALL DIFF (< 0.01) = rounding/library version, fine;"
          "\nCHECK = send pc_run\\pc_vs_cloud.csv and the CSV to Claude.")
    if failed:
        print("\nFAILED scripts:", ", ".join(failed), "-> copy the error text above to Claude.")
    print(f"\nPC results in: {PC_OUT}")


if __name__ == "__main__":
    main()
