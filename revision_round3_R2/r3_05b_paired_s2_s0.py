r"""
r3_05b_paired_s2_s0.py  —  # R3-R2 point 5: paired test instead of "overlapping intervals"
=============================================================================================
FILE FOR: answering R2 ("overlapping confidence intervals alone are insufficient to establish
the absence of statistically significant differences"). The paper (Section 4.5) said S2 did not
differ from persistence HERI (S0) because their 95% block-bootstrap intervals overlapped.
This script tests the DIFFERENCE directly: paired moving-block bootstrap (168-h blocks, 2000
replicates, the SAME resampled hours for both scenarios) of
    delta recall = recall(S2) - recall(S0),  delta precision, delta F1   (DANGEROUS+, test 2024)
S2 = GRU-forecast SWH + MWP/MWD/WS10 persisted from the origin; S0 = all persisted
(definitions identical to 07_predictive_heri.py). GRU: metric averaged over the 5 seeds in
every bootstrap replicate.

USAGE (from the DL_SelatSunda folder):
    .\.venv\Scripts\python.exe revision_round3_R2\r3_05b_paired_s2_s0.py
OUTPUT: revision_round3_R2\r3_05b_paired_s2_s0.csv
HOW TO CHANGE: BLOCK, N_BOOT, SEEDS
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from r3_common import CSV, DL_BASE, OUT, BASE, CAT_BOUNDS, SWH_LIMIT, WS10_LIMIT, heri

RO = DL_BASE / "data/rolling_origin/fold_2024"
SEEDS = [42, 123, 2024, 7, 99]
HORIZONS = [6, 12, 24]
BLOCK, N_BOOT, RNG = 168, 2000, 0

era = pd.read_csv(CSV, index_col='time', parse_dates=True)
if 'WS10' not in era.columns:
    era['WS10'] = np.hypot(era.U10, era.V10)
era = era[['SWH', 'MWP', 'MWD', 'WS10']]


def danger(swh, mwp, mwd, ws):
    x = pd.DataFrame(dict(SWH=swh, MWP=mwp, MWD=mwd))
    return ((heri(x, **BASE).to_numpy() >= CAT_BOUNDS[1]) | (swh > SWH_LIMIT) | (ws > WS10_LIMIT))


def prf(ref, pred, idx):
    r, p = ref[idx], pred[idx]
    tp = (r & p).sum(); rec = tp / max(r.sum(), 1); prec = tp / max(p.sum(), 1)
    return rec, prec, 2 * rec * prec / max(rec + prec, 1e-12)


origin = pd.to_datetime(pd.read_csv(RO / 'GRU_seed_42' / 'test_timestamps.csv').iloc[:, 0])
o = era.loc[origin].to_numpy()
preds = [np.load(RO / f'GRU_seed_{s}' / 'y_pred.npy') for s in SEEDS]
rng = np.random.default_rng(RNG)
n = len(origin); starts = np.arange(0, n - BLOCK + 1); nb = int(np.ceil(n / BLOCK))
boot_idx = [np.concatenate([np.arange(s, s + BLOCK) for s in rng.choice(starts, nb)])[:n]
            for _ in range(N_BOOT)]
rows = []
for i, h in enumerate(HORIZONS):
    t = era.loc[origin + pd.Timedelta(hours=h)].to_numpy()
    ref = danger(*t.T)
    s0 = danger(o[:, 0], o[:, 1], o[:, 2], o[:, 3])
    s2 = [danger(p[:, i], o[:, 1], o[:, 2], o[:, 3]) for p in preds]
    allidx = np.arange(n)

    def delta(idx):
        a = np.mean([prf(ref, x, idx) for x in s2], axis=0)
        b = np.array(prf(ref, s0, idx))
        return a, b, a - b
    a, b, d = delta(allidx)
    D = np.array([delta(ix)[2] for ix in boot_idx])
    for k, name in enumerate(['recall', 'precision', 'F1']):
        lo, hi = np.percentile(D[:, k], [2.5, 97.5])
        rows.append(dict(horizon=f"t+{h}h", metric=name, S2_GRU=round(a[k], 3), S0_persistence=round(b[k], 3),
                         delta=round(d[k], 3), ci95_lo=round(lo, 3), ci95_hi=round(hi, 3),
                         p_two_sided=round(min(1, 2 * min((D[:, k] <= 0).mean(), (D[:, k] >= 0).mean())), 4)))
res = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
res.to_csv(OUT / 'r3_05b_paired_s2_s0.csv', index=False)
print(res.to_string(index=False))
