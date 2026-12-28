r"""
r3_03_index_form.py  —  # R3-R2 point 3: form of the index (additive vs multiplicative/gated)
==============================================================================================
FILE FOR: answering R2 ("the selection of weights, the additive directional term, the
sensitivity to wave period, and the behaviour at the regulatory thresholds").
(A) Compare additive HERI (paper) with alternative forms, all + the same override:
      mult_a : Hn*R*(a + (1-a)*Fd)   direction scales the height-period term (a = share kept at Fd=0)
      gate   : Hn*R if Fd > 0 else 0  waves count only when within +-90 deg of the berth axis
               (direction as a gate, as in Wiegel et al. 2021)
    Each form is compared at MATCHED warning frequency (same % of DANGEROUS+ hours as the paper,
    8.0%), so the comparison is "same number of warnings, which ones are better placed".
(B) Behaviour at the thresholds: (i) the largest value the direction term alone can give,
    (ii) HERI just below/above SWH = 2.5 m and WS10 = 21 kn for several MWP and Fd values,
    (iii) how often the override is actually triggered at P1 (2010-2024).

USAGE (from the DL_SelatSunda folder):
    .\.venv\Scripts\python.exe revision_round3_R2\r3_03_index_form.py
OUTPUT: revision_round3_R2\r3_03_index_form.csv (A), r3_03_threshold_behaviour.csv (B)
HOW TO CHANGE: A_VALUES (values of a), the cases in the (B) table
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from r3_common import (load, heri, override, base_rate_eval, BASE, THR_D, INCIDENTS, OUT,
                       SWH_LIMIT, WS10_LIMIT, CAT_BOUNDS)

A_VALUES = [0.3, 0.5, 0.7]
P = BASE


def parts(df):
    R = P['Rmin'] + (1 - P['Rmin']) * np.exp(-(((df.MWP - P['Tn']) / (P['beta'] * P['Tn'])) ** 2))
    hn = np.clip(df.SWH / P['Smax'], 0, 1)
    fd = np.maximum(0, np.cos(np.radians(df.MWD - P['theta'])))
    return hn, R, fd


def solve_matched(h, ov, frac):          # copied from 12_param_sensitivity.py
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if ((h >= mid) | ov).mean() > frac:
            lo = mid
        else:
            hi = mid
    return hi


def evaluate(h, thr, ov, label):
    flag = (h >= thr) | ov
    r = base_rate_eval(flag)
    daily = flag.groupby(flag.index.normalize()).any()
    m = daily.index.month
    out = dict(form=label, threshold=round(thr, 3), pct_hours_flag=round(100 * flag.mean(), 1))
    for s in ('calibration', 'other'):
        g = r[r.set == s]
        out[f'{s}_det'] = f"{int(g.detected.sum())}/{len(g)}"
        out[f'{s}_p_chance'] = float(f"{g.base_rate.prod():.2g}")
        mar = [float(h.loc[f"{a} 00:00":f"{b} 23:00"].max() - thr)
               for no, a, b, ss in INCIDENTS if ss == s]
        out[f'{s}_min_margin'] = round(min(mar), 3)
    out['missed'] = ",".join(str(n) for n in r.no[~r.detected]) or "-"
    out['pct_days_DecJan'] = round(100 * daily[np.isin(m, [12, 1])].mean(), 1)
    out['pct_days_MayOct'] = round(100 * daily[np.isin(m, range(5, 11))].mean(), 1)
    return out


df = load()
ov = override(df)
hn, R, fd = parts(df)
h0 = heri(df, **BASE)
frac0 = ((h0 >= THR_D) | ov).mean()
forms = {'additive (paper)': h0}
for a in A_VALUES:
    forms[f'mult a={a}'] = hn * R * (a + (1 - a) * fd)
forms['gate (+-90 deg)'] = hn * R * (fd > 0)
rows = [evaluate(h0, THR_D, ov, 'additive (paper), fixed 0.50')]
for name, h in forms.items():
    rows.append(evaluate(h, solve_matched(h, ov, frac0), ov, f'{name}, matched'))
res = pd.DataFrame(rows)

# (B) threshold behaviour
cases = []
cases.append(dict(case='direction term alone (SWH=0, Fd=1)', HERI=round(P['Wd'], 3),
                  category='SAFE (< 0.382)'))
for mwp in (4.0, 5.5, 7.0, 8.0):
    for f_ in (0.0, 1.0):
        x = pd.DataFrame(dict(SWH=[2.49], MWP=[mwp], MWD=[P['theta'] if f_ == 1 else P['theta'] + 90]))
        v = float(heri(x, **BASE).iloc[0])
        cat = ['SAFE', 'CAUTION', 'DANGEROUS', 'VERY DANGEROUS'][int(np.digitize(v, CAT_BOUNDS))]
        cases.append(dict(case=f'SWH=2.49 m, MWP={mwp} s, Fd={f_:.0f}', HERI=round(v, 3),
                          category=f'{cat}; at SWH=2.51 m -> VERY DANGEROUS (override)'))
cases.append(dict(case='hours with SWH > 2.5 m at P1, 2010-2024', HERI=int((df.SWH > SWH_LIMIT).sum()),
                  category='override by SWH'))
cases.append(dict(case='hours with WS10 > 21 kn at P1, 2010-2024', HERI=int((df.WS10 > WS10_LIMIT).sum()),
                  category=f'override by wind ({100 * (df.WS10 > WS10_LIMIT).mean():.2f}% of hours)'))
cases.append(dict(case='hours VERY DANGEROUS only through override (HERI < 0.727)',
                  HERI=int((ov & (h0 < CAT_BOUNDS[2])).sum()), category='jump to VD'))
beh = pd.DataFrame(cases)

OUT.mkdir(parents=True, exist_ok=True)
res.to_csv(OUT / 'r3_03_index_form.csv', index=False)
beh.to_csv(OUT / 'r3_03_threshold_behaviour.csv', index=False)
pd.set_option('display.width', 250)
print(f"baseline DANGEROUS+ hours: {100 * frac0:.1f}%")
print(res.to_string(index=False)); print(beh.to_string(index=False))
