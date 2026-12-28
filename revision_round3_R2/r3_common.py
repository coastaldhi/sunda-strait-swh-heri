r"""
r3_common.py  —  [R3-R2] shared helpers for the round 3 analyses (Reviewer 2)
==============================================================================
FILE FOR: shared functions used by all r3_0*.py scripts. Not run directly.
Contents copied (unchanged) from 10_base_rate.py, 09_incidents_and_neighbors.py and
12_param_sensitivity.py, so the r3 results use EXACTLY the same HERI as the paper.

USAGE (from the DL_SelatSunda folder, Windows):
    .\.venv\Scripts\python.exe revision_round3_R2\r3_00_check_baseline.py
    (the other r3_0*.py scripts are run the same way; all output goes to revision_round3_R2\)

HOW TO CHANGE:
    - Data folder: env variable DL_BASE (default "." = DL_SelatSunda folder)
    - Output folder: env variable R3_OUT (default "revision_round3_R2")
    - HERI parameters: BASE (same as paper; DO NOT change for the main results)
    - Incident list: INCIDENTS (same as 10_base_rate.py) + BAKAUHENI (3, 4, 16)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

DL_BASE = Path(os.environ.get("DL_BASE", "."))
OUT = Path(os.environ.get("R3_OUT", "revision_round3_R2"))
CSV = DL_BASE / "data/era5_processed/era5_titik1_tengah_selat_2010_2025.csv"
if not CSV.exists() and CSV.with_suffix(".csv.gz").exists():   # repository copy is gzipped
    CSV = CSV.with_suffix(".csv.gz")

BASE = dict(Tn=5.5, beta=0.30, Rmin=0.30, Wh=0.70, Wd=0.30, Smax=2.5, theta=243.8)
THETA_BAK = 130.8
THR_D, CAT_BOUNDS = 0.50, [0.382, 0.50, 0.727]
SWH_LIMIT, WS10_LIMIT = 2.5, 21.0 * 0.514444       # m, m/s (21 kn)

# no, start, end (WIB), set  -- identical to 10_base_rate.py / 12_param_sensitivity.py
INCIDENTS = [
    (5, "2020-12-20", "2020-12-20", "calibration"), (7, "2021-11-28", "2021-11-28", "calibration"),
    (8, "2021-12-06", "2021-12-07", "calibration"), (9, "2022-02-09", "2022-02-10", "calibration"),
    (12, "2024-03-07", "2024-03-08", "calibration"), (13, "2024-03-08", "2024-03-09", "calibration"),
    (1, "2015-12-19", "2015-12-21", "other"), (2, "2017-11-30", "2017-11-30", "other"),
    (6, "2021-03-08", "2021-03-08", "other"), (10, "2022-12-22", "2022-12-22", "other"),
    (11, "2022-12-28", "2022-12-31", "other"),
    (14, "2024-03-15", "2024-03-16", "other"), (15, "2024-12-03", "2024-12-03", "other"),
]
BAKAUHENI = [(3, "2018-05-23", "2018-05-23"), (4, "2019-06-07", "2019-06-07"),
             (16, "2024-12-07", "2024-12-07")]


def load():
    """ERA5 at P1, 2010-2024, index converted UTC -> WIB (+7 h), as in 10_base_rate.py."""
    df = pd.read_csv(CSV, index_col='time', parse_dates=True).loc[:"2024-12-31 23:00"]
    if 'WS10' not in df.columns:
        df['WS10'] = np.hypot(df.U10, df.V10)
    df.index = df.index + pd.Timedelta(hours=7)
    return df


def heri(df, Tn=5.5, beta=0.30, Rmin=0.30, Wh=0.70, Wd=0.30, Smax=2.5, theta=243.8):
    """Additive HERI (Eq. 1-4), identical to 12_param_sensitivity.heri."""
    R = Rmin + (1 - Rmin) * np.exp(-(((df.MWP - Tn) / (beta * Tn)) ** 2))
    fd = np.maximum(0, np.cos(np.radians(df.MWD - theta)))
    return np.clip(Wh * np.clip(df.SWH / Smax, 0, 1) * R + Wd * fd, 0, 1)


def override(df):
    return (df.SWH > SWH_LIMIT) | (df.WS10 > WS10_LIMIT)


def base_rate_eval(danger, incidents=INCIDENTS, offsets=(0, 0)):
    """Same logic as 10_base_rate.evaluate, with optional window widening.
    offsets=(a, b): window from start-a days to end+b days (used by r3_02 near-hits).
    Returns per-incident detected flag and base rate (share of same-month windows of equal
    length, outside all incident dates, with >=1 flagged hour)."""
    daily = danger.groupby(danger.index.normalize()).any()
    inc_days = set()
    for row in incidents:
        inc_days |= set(pd.date_range(row[1], row[2], freq='D'))
    a_off, b_off = offsets
    rows = []
    for row in incidents:
        no, a, b = row[0], row[1], row[2]
        s = row[3] if len(row) > 3 else ''
        a2 = pd.Timestamp(a) - pd.Timedelta(days=a_off)
        b2 = pd.Timestamp(b) + pd.Timedelta(days=b_off)
        L = len(pd.date_range(a2, b2, freq='D'))
        m = pd.Timestamp(a).month
        hits = []
        for d in daily.index[daily.index.month == m]:
            win = pd.date_range(d, periods=L, freq='D')
            if win[-1] > daily.index[-1] or any(x in inc_days for x in win):
                continue
            hits.append(daily.reindex(win).fillna(False).any())
        rows.append({'no': no, 'set': s, 'month': m, 'window_days': L,
                     'base_rate': float(np.mean(hits)), 'n_windows': len(hits),
                     'detected': bool(daily.reindex(pd.date_range(a2, b2, freq='D'))
                                      .fillna(False).any())})
    return pd.DataFrame(rows)


def min_run(flag, k):
    """True only for hours that belong to a run of >= k consecutive True hours (Costas 2023)."""
    if k <= 1:
        return flag
    f = flag.astype(int)
    grp = (f.diff().fillna(f.iloc[0]) != 0).cumsum()
    runlen = f.groupby(grp).transform('size')
    return flag & (runlen >= k)
