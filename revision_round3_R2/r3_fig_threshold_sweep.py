r"""
r3_fig_threshold_sweep.py  —  # R3-R2 points 1, 3, 4: summary figure (new figure for the revision)
=====================================================================================================
FILE FOR: figure r3_fig_threshold_sweep.png (174 mm wide, for the response/manuscript).
 (a) Incident detection (13 Merak/route-wide incidents, reported dates) against the share of
     May-Oct days with a warning, while sweeping the threshold: HERI 0.40-0.70 (override always on)
     and the SWH rule P80-P99.5. Operating points marked: HERI 0.50 and SWH > P95.
 (b) F1 for DANGEROUS+ in test year 2024 at 6/12/24 h: persistence, climatology,
     logistic regression, XGBoost classifier (r3_04_classifier.csv) and GRU with all inputs
     forecast (S3; precision/recall from data/multioutput_gru mo_heri_summary.csv, mean of 3 seeds).

USAGE (from the DL_SelatSunda folder, after r3_04 has run):
    .\.venv\Scripts\python.exe revision_round3_R2\r3_fig_threshold_sweep.py
OUTPUT: revision_round3_R2\r3_fig_threshold_sweep.png
HOW TO CHANGE: HERI_THR / SWH_Q (sweep ranges), S3 (GRU-S3 values), figure size in plt.subplots
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from r3_common import load, heri, override, base_rate_eval, BASE, OUT

HERI_THR = np.round(np.arange(0.40, 0.701, 0.02), 2)
SWH_Q = [80, 85, 90, 92.5, 95, 97, 98, 99, 99.5]
# GRU S3 (all inputs forecast), test 2024: precision, recall (mo_heri_summary.csv, mean of seeds)
S3 = {'t+6h': (0.844, 0.761), 't+12h': (0.781, 0.640), 't+24h': (0.774, 0.392)}

df = load()
h, ov = heri(df, **BASE), override(df)
mayoct = np.isin(pd.DatetimeIndex(sorted(set(df.index.normalize()))).month, range(5, 11))


def point(flag):
    daily = flag.groupby(flag.index.normalize()).any()
    inc = base_rate_eval_detect(flag)
    return 100 * daily[np.isin(daily.index.month, range(5, 11))].mean(), inc


def base_rate_eval_detect(flag):
    from r3_common import INCIDENTS
    return sum(bool(flag.loc[f"{a} 00:00":f"{b} 23:00"].any()) for _, a, b, _ in INCIDENTS)


heri_pts = [point((h >= t) | ov) for t in HERI_THR]
swh_pts = [point(df.SWH > df.SWH.quantile(q / 100)) for q in SWH_Q]
op_heri = point((h >= 0.50) | ov)
op_swh = point(df.SWH > df.SWH.quantile(0.95))

clf = pd.read_csv(OUT / 'r3_04_classifier.csv')
c24 = clf[clf.test_year == 2024]
hz = ['t+6h', 't+12h', 't+24h']
models = ['Persistence', 'Climatology', 'Logistic', 'XGBoost-clf']
f1 = {m: [float(c24[(c24.model == m) & (c24.horizon == k)].F1.iloc[0]) for k in hz] for m in models}
f1['GRU (all inputs forecast)'] = [2 * p * r / (p + r) for p, r in (S3[k] for k in hz)]

plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.85, 3.2), gridspec_kw=dict(wspace=0.45))
x, y = zip(*heri_pts); a.plot(x, y, '-o', color='#C0392B', ms=3.5, lw=1.4, label='HERI (0.40–0.70)')
x, y = zip(*swh_pts); a.plot(x, y, '--s', color='#5D6D7E', ms=3.5, lw=1.2, label='SWH rule (P80–P99.5)')
a.plot(*op_heri, 'o', ms=8, mfc='none', mec='#C0392B', mew=1.4)
a.annotate('HERI 0.50', op_heri, xytext=(8, -12), textcoords='offset points', fontsize=7, color='#C0392B')
a.plot(*op_swh, 's', ms=8, mfc='none', mec='#5D6D7E', mew=1.4)
a.annotate('SWH > P95', op_swh, xytext=(6, -12), textcoords='offset points', fontsize=7, color='#5D6D7E')
a.set_xlabel('May–Oct days with a warning (%)'); a.set_ylabel('Incidents detected (of 13)')
a.set_title('Fewer May\u2013Oct warnings for HERI', loc='left')
a.legend(loc='lower right'); a.margins(0.04)
a.text(-0.2, 1.06, 'a', transform=a.transAxes, fontweight='bold', fontsize=10)

cols = {'Persistence': '#5D6D7E', 'Climatology': '#AAB7B8', 'Logistic': '#2471A3',
        'XGBoost-clf': '#17A589', 'GRU (all inputs forecast)': '#C0392B'}
hatch = {'Persistence': '', 'Climatology': '//', 'Logistic': '', 'XGBoost-clf': '..',
         'GRU (all inputs forecast)': 'xx'}
w = 0.16
for i, (m, v) in enumerate(f1.items()):
    b.bar(np.arange(3) + (i - 2) * w, v, w, color=cols[m], hatch=hatch[m], edgecolor='white', lw=0.3, label=m)
b.set_xticks(range(3), ['6 h', '12 h', '24 h']); b.set_xlabel('Lead time')
b.set_ylabel('F1, DANGEROUS+ (test 2024)'); b.set_ylim(0, 1)
b.set_title('Direct classifiers beat persistence at 24 h', loc='left')
b.legend(loc='upper center', bbox_to_anchor=(0.45, -0.22), fontsize=7, ncol=2)
b.text(-0.2, 1.06, 'b', transform=b.transAxes, fontweight='bold', fontsize=10)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / 'r3_fig_threshold_sweep.png')
print('HERI op', op_heri, 'SWH op', op_swh); print({k: np.round(v, 3) for k, v in f1.items()})
