r"""
r3_05_tails_dm.py  —  # R3-R2 point 5: extreme-wave errors and pairwise DM tests
==================================================================================
FILE FOR: answering R2 ("underestimation of extreme wave heights deserves more attention;
overlapping confidence intervals alone do not establish no significant difference").
(A) Tail errors from the EXISTING rolling-origin predictions (no retraining): for observed
    SWH above P95 and P99 of the 2010-2024 record at P1, per model, horizon and test year:
    n, bias (pred - obs), RMSE, share of hours under-predicted, and mean pred/obs ratio.
    Each metric is computed per seed and then averaged over the 5 seeds. Persistence included.
(B) Pairwise DM tests (existing data/rolling_origin/dm_test.csv, modified Diebold-Mariano HLN):
    Holm-Bonferroni correction applied (i) within each test year x horizon family and
    (ii) over all comparisons together.

USAGE (from the DL_SelatSunda folder):
    .\.venv\Scripts\python.exe revision_round3_R2\r3_05_tails_dm.py
OUTPUT: revision_round3_R2\r3_05_tails.csv, r3_05_tails_summary.csv,
        r3_05_dm_holm.csv, r3_05_dm_holm_summary.csv
HOW TO CHANGE: TAIL_Q (quantiles), MODELS / SEEDS (folder names as in 05_rolling_origin.py)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from r3_common import CSV, DL_BASE, OUT

RO = DL_BASE / "data/rolling_origin"
TEST_YEARS = [2021, 2022, 2023, 2024]
HORIZONS = [6, 12, 24]
MODELS = ['GRU', 'LSTM', 'BiLSTM', 'XGBoost', 'CNN_LSTM']
SEEDS = [42, 123, 2024, 7, 99]
TAIL_Q = [0.95, 0.99]


def run_dir(ty, m, s):
    return RO / f"fold_{ty}" / (f"seed_{s}" if m == 'CNN_LSTM' else f"{m}_seed_{s}")


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    adj = np.empty(n); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (n - k) * p[i])); adj[i] = run
    return adj


era = pd.read_csv(CSV, index_col='time', parse_dates=True).loc[:"2024-12-31 23:00", 'SWH']
thr = {q: float(era.quantile(q)) for q in TAIL_Q}

rows = []
for ty in TEST_YEARS:
    ref_dir = run_dir(ty, 'GRU', 42)
    y_true = np.load(ref_dir / 'y_true.npy')
    origin = pd.to_datetime(pd.read_csv(ref_dir / 'test_timestamps.csv').iloc[:, 0])
    pers = era.reindex(origin).to_numpy()
    preds = {'Persistence': [np.repeat(pers[:, None], len(HORIZONS), axis=1)]}
    for m in MODELS:
        preds[m] = [np.load(run_dir(ty, m, s) / 'y_pred.npy').astype(float) for s in SEEDS]
    for i, h in enumerate(HORIZONS):
        obs = y_true[:, i]
        for q, t in thr.items():
            mask = obs > t
            for m, plist in preds.items():
                mets = []
                for p in plist:
                    e = p[mask, i] - obs[mask]
                    mets.append(dict(bias=e.mean(), RMSE=np.sqrt((e ** 2).mean()),
                                     frac_under=(e < 0).mean(),
                                     ratio=(p[mask, i] / obs[mask]).mean()))
                mm = pd.DataFrame(mets).mean()
                rows.append(dict(test_year=ty, horizon=f"t+{h}h", tail=f">P{int(q * 100)} ({t:.2f} m)",
                                 model=m, n_hours=int(mask.sum()), **mm.round(4).to_dict()))
tails = pd.DataFrame(rows)
summ = (tails.groupby(['tail', 'horizon', 'model'])[['n_hours', 'bias', 'RMSE', 'frac_under', 'ratio']]
        .mean().round(3).reset_index())

dm = pd.read_csv(RO / 'dm_test.csv')
dm['p_holm_family'] = dm.groupby(['test_year', 'horizon'])['p'].transform(lambda s: holm(s.values))
dm['p_holm_all'] = holm(dm.p.values)
dm['sig_raw'] = dm.p < 0.05
dm['sig_holm_family'] = dm.p_holm_family < 0.05
dm['sig_holm_all'] = dm.p_holm_all < 0.05
dsum = (dm.groupby('horizon')[['sig_raw', 'sig_holm_family', 'sig_holm_all']].sum()
        .assign(n_tests=dm.groupby('horizon').size()).reset_index())
gru = dm[(dm.A == 'GRU') | (dm.B == 'GRU')]
dsum_gru = pd.DataFrame([dict(horizon=hz, n_tests=len(g),
                              GRU_better_sig_holm_family=int(((g.lebih_akurat == 'GRU') & g.sig_holm_family).sum()),
                              GRU_worse_sig_holm_family=int(((g.lebih_akurat != 'GRU') & g.sig_holm_family).sum()))
                         for hz, g in gru.groupby('horizon')])

OUT.mkdir(parents=True, exist_ok=True)
tails.to_csv(OUT / 'r3_05_tails.csv', index=False)
summ.to_csv(OUT / 'r3_05_tails_summary.csv', index=False)
dm.to_csv(OUT / 'r3_05_dm_holm.csv', index=False)
pd.concat([dsum.assign(subset='all pairs'), dsum_gru.assign(subset='pairs with GRU')]).to_csv(
    OUT / 'r3_05_dm_holm_summary.csv', index=False)
pd.set_option('display.width', 220)
print({k: round(v, 3) for k, v in thr.items()})
print(summ.to_string(index=False)); print(dsum.to_string(index=False)); print(dsum_gru.to_string(index=False))
