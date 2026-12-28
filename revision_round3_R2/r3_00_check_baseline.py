r"""
r3_00_check_baseline.py  —  # R3-R2 point 0: reproduce the paper's existing results
====================================================================================
FILE FOR: a check before the new analyses. Recomputes HERI + incident detection with the
same functions as 10_base_rate.py and confirms the paper's numbers: 6/6 calibration,
7/7 other, P(chance) 0.0010 (other), Bakauheni 0/3, SWH>P95 12/13.

USAGE (from the DL_SelatSunda folder):
    .\.venv\Scripts\python.exe revision_round3_R2\r3_00_check_baseline.py
OUTPUT: revision_round3_R2\r3_00_check_baseline.csv
HOW TO CHANGE: nothing; this script only checks.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from r3_common import (load, heri, override, base_rate_eval, BASE, THETA_BAK, THR_D,
                       BAKAUHENI, OUT)

df = load()
h = heri(df, **BASE)
danger = (h >= THR_D) | override(df)
p95 = df.SWH.quantile(0.95)
rules = {'HERI': danger, f'SWH>P95 ({p95:.2f} m)': df.SWH > p95}
rows = []
for name, d in rules.items():
    r = base_rate_eval(d)
    for s, g in r.groupby('set'):
        rows.append(dict(rule=name, set=s, detected=f"{g.detected.sum()}/{len(g)}",
                         mean_base_rate=round(g.base_rate.mean(), 4),
                         p_all_by_chance=float(f"{g.base_rate.prod():.2g}")))
    rows.append(dict(rule=name, set='all 13', detected=f"{r.detected.sum()}/{len(r)}"))
hb = heri(df, **{**BASE, 'theta': THETA_BAK})
db = (hb >= THR_D) | override(df)
nb = sum(bool(db.loc[f"{a} 00:00":f"{b} 23:00"].any()) for _, a, b in BAKAUHENI)
rows.append(dict(rule='HERI (theta Bakauheni)', set='Bakauheni', detected=f"{nb}/{len(BAKAUHENI)}"))
res = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
res.to_csv(OUT / 'r3_00_check_baseline.csv', index=False)
print(res.to_string(index=False))
