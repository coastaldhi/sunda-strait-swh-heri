r"""
r3_01_episodes.py  —  # R3-R2 point 1: per-episode detection and wave-dominated subset
=======================================================================================
FILE FOR: answering R2 ("some incidents are the same weather episode; some are due to
currents/tides; this affects the chance-detection analysis").
  (a) Incidents are grouped into EPISODES: an incident starting <= GAP_DAYS after the previous
      incident ends joins the same episode (3-day storm-independence rule, Malagon Santos et al.
      2017; consecutive problem hours = one event, Costas et al. 2023). Episode window = union
      of its incident dates. Result: #12 + #13 (7-9 Mar 2024) = 1 episode.
  (b) Detection and P(chance) recomputed per episode (logic as in 10_base_rate.py).
  (c) Wave-dominated subset: leave out #5 (current + low tide + buoy light failure).
      Extra sensitivity row: also leave out the #12/#13 episode (current 1.5-2 m/s reported).

USAGE (from the DL_SelatSunda folder):
    .\.venv\Scripts\python.exe revision_round3_R2\r3_01_episodes.py
OUTPUT: revision_round3_R2\r3_01_episodes.csv (summary) and r3_01_episodes_detail.csv (per episode)
HOW TO CHANGE: GAP_DAYS (episode separation), NON_WAVE (incidents left out of the subset)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from r3_common import load, heri, override, base_rate_eval, BASE, THR_D, INCIDENTS, OUT

GAP_DAYS = 3
NON_WAVE = {5}                  # main wave-dominated subset (author's decision)
NON_WAVE_STRICT = {5, 12, 13}   # sensitivity only


def episodes(incidents, gap):
    inc = sorted(incidents, key=lambda r: pd.Timestamp(r[1]))
    eps = []
    for no, a, b, s in inc:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        if eps and (a - eps[-1]['end']).days <= gap:
            e = eps[-1]
            e['nos'].append(no); e['end'] = max(e['end'], b); e['sets'].add(s)
        else:
            eps.append(dict(nos=[no], start=a, end=b, sets={s}))
    out = []
    for e in eps:
        s = 'calibration' if 'calibration' in e['sets'] else 'other'
        out.append(('+'.join(map(str, e['nos'])), e['start'].strftime('%Y-%m-%d'),
                    e['end'].strftime('%Y-%m-%d'), s))
    return out


def summarise(r, label):
    rows = []
    for s, g in list(r.groupby('set')) + [('all', r)]:
        rows.append(dict(analysis=label, set=s, detected=f"{int(g.detected.sum())}/{len(g)}",
                         mean_base_rate=round(g.base_rate.mean(), 3),
                         p_all_by_chance=float(f"{g.base_rate.prod():.2g}")))
    return rows


df = load()
h = heri(df, **BASE)
rules = {'HERI': (h >= THR_D) | override(df)}
p95 = df.SWH.quantile(0.95)
rules[f'SWH>P95 ({p95:.2f} m)'] = df.SWH > p95

EP = episodes(INCIDENTS, GAP_DAYS)
rows, detail = [], []
for rname, d in rules.items():
    r_inc = base_rate_eval(d, INCIDENTS)
    rows += [dict(rule=rname, **x) for x in summarise(r_inc, 'per incident (paper)')]
    r_ep = base_rate_eval(d, EP)
    rows += [dict(rule=rname, **x) for x in summarise(r_ep, f'per episode ({GAP_DAYS}-day rule)')]
    detail.append(r_ep.assign(rule=rname))
    keep = [e for e in EP if not set(map(int, e[0].split('+'))) & NON_WAVE]
    r_w = base_rate_eval(d, keep)
    rows += [dict(rule=rname, **x) for x in summarise(r_w, 'per episode, wave-dominated (without #5)')]
    keep2 = [e for e in EP if not set(map(int, e[0].split('+'))) & NON_WAVE_STRICT]
    r_w2 = base_rate_eval(d, keep2)
    rows += [dict(rule=rname, **x)
             for x in summarise(r_w2, 'per episode, strict (without #5 and #12+13) [sensitivity]')]

res = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
res.to_csv(OUT / 'r3_01_episodes.csv', index=False)
det = pd.concat(detail)
det['base_rate'] = det.base_rate.round(3)
det.to_csv(OUT / 'r3_01_episodes_detail.csv', index=False)
pd.set_option('display.width', 200)
print("Episodes:", [e[0] for e in EP])
print(res.to_string(index=False))
