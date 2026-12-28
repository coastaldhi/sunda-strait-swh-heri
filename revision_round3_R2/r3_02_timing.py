r"""
r3_02_timing.py  —  # R3-R2 point 2: temporal precision of detection
=====================================================================
FILE FOR: answering R2 ("a detection window of up to 96 h does not show the ability to
identify an incident; a more precise temporal assessment is needed").
Compares, for HERI and the SWH>P95 rule:
  W_orig : window = all reported dates (1-4 days, as in the paper)
  W_day1 : first reported day only (24 h, 00-23 WIB)
  W_pm1  : near-hit, reported dates +-1 day (Toffoli et al. 2005 used day-1..day+1;
           Sharpe 2015: report near-hits separately)
  and each with the persistence rule "flag must last >= 2 consecutive hours" (Costas et al. 2023).
Base rate / P(chance) is recomputed with the SAME window length (logic as in 10_base_rate.py).
Also per incident: hours from 00:00 WIB of the first reported day to the first DANGEROUS+ hour
(searched from day-1 to the end of the reported dates; negative = before the reported day).

USAGE (from the DL_SelatSunda folder):
    .\.venv\Scripts\python.exe revision_round3_R2\r3_02_timing.py
OUTPUT: revision_round3_R2\r3_02_timing.csv (summary) and r3_02_timing_detail.csv (per incident)
HOW TO CHANGE: MIN_RUN (persistence hours), the windows in WINDOWS
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from r3_common import load, heri, override, base_rate_eval, min_run, BASE, THR_D, INCIDENTS, OUT

MIN_RUN = 2
DAY1 = [(no, a, a, s) for no, a, b, s in INCIDENTS]           # first reported day only
WINDOWS = {'W_orig (reported dates)': (INCIDENTS, (0, 0)),
           'W_day1 (first reported day, 24 h)': (DAY1, (0, 0)),
           'W_pm1 (reported dates +-1 day, near-hit)': (INCIDENTS, (1, 1))}

df = load()
h = heri(df, **BASE)
p95 = df.SWH.quantile(0.95)
base_rules = {'HERI': (h >= THR_D) | override(df), f'SWH>P95 ({p95:.2f} m)': df.SWH > p95}

rows, detail = [], []
for rname, flag in base_rules.items():
    for pers, f in (('any hour', flag), (f'>= {MIN_RUN} consecutive h', min_run(flag, MIN_RUN))):
        for wname, (inc, off) in WINDOWS.items():
            r = base_rate_eval(f, inc, off)
            for s, g in list(r.groupby('set')) + [('all', r)]:
                rows.append(dict(rule=rname, persistence=pers, window=wname, set=s,
                                 detected=f"{int(g.detected.sum())}/{len(g)}",
                                 mean_window_days=round(g.window_days.mean(), 2),
                                 mean_base_rate=round(g.base_rate.mean(), 3),
                                 p_all_by_chance=float(f"{g.base_rate.prod():.2g}")))
    # lead/lag per incident (any-hour flag)
    for no, a, b, s in INCIDENTS:
        t0 = pd.Timestamp(f"{a} 00:00")
        seg = flag.loc[t0 - pd.Timedelta(days=1): pd.Timestamp(f"{b} 23:00")]
        first = seg.index[seg.values.argmax()] if seg.any() else None
        hw = h.loc[f"{a} 00:00":f"{b} 23:00"]
        detail.append(dict(rule=rname, no=no, set=s, reported=f"{a}..{b}",
                           first_flag_WIB=str(first) if first is not None else '',
                           lag_hours_vs_day1_0000=(first - t0) / pd.Timedelta(hours=1)
                           if first is not None else None,
                           flagged_on_day1=bool(flag.loc[f"{a} 00:00":f"{a} 23:00"].any()),
                           flag_hours_reported_dates=int(flag.loc[f"{a} 00:00":f"{b} 23:00"].sum()),
                           HERI_max_reported=round(float(hw.max()), 3),
                           time_HERI_max=str(hw.idxmax())))

res = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
res.to_csv(OUT / 'r3_02_timing.csv', index=False)
pd.DataFrame(detail).to_csv(OUT / 'r3_02_timing_detail.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 45)
print(res[res.set == 'all'].to_string(index=False))
print(pd.DataFrame(detail)[lambda x: x.rule == 'HERI'].to_string(index=False))
