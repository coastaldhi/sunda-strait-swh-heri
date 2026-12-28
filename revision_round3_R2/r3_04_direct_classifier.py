r"""
r3_04_direct_classifier.py  —  # R3-R2 point 4: direct prediction of DANGEROUS+ and simple baselines
=====================================================================================================
FILE FOR: answering R2 ("the added value of ML for hazard prediction is unclear; at 24 h the
fully predictive GRU has recall 0.39 vs 0.61 for persistence; investigate direct prediction of
hazard categories and include simpler statistical baselines").
Target  : reference DANGEROUS+ (HERI >= 0.50 or override) from ERA5 at target hour t+h, Merak
          theta, identical to 07_predictive_heri.py.
Origins : identical to 05_rolling_origin.py (lookback 72 h; same test origins per fold, UTC).
Folds   : test 2021-2024; train = 2010..(test-2), val = test-1 (as in 05_rolling_origin.py).
Models  : Persistence  (DANGEROUS+ at origin -> DANGEROUS+ at t+h)
          Climatology  (P(DANGEROUS+ | month, hour) from train)
          Logistic     (scikit-learn LogisticRegression on StandardScaler features)
          XGBoost-clf  (XGBClassifier, early stopping on val)
Features: values at the origin t of SWH, MWP, MWD sin/cos, WS10, U10, V10, MSLP, HERI and
          DANGEROUS+ flag; SWH at t-1, t-3, t-6, t-12, t-24; 6-h change of SWH, MWP, WS10;
          hour and month (sin/cos).
Cutoff  : probability cutoff chosen on the VALIDATION year by maximising F1 (threshold sweep,
          as in Costas et al. 2023); applied unchanged to the test year.
Metrics : hourly recall, precision, F1 for DANGEROUS+; event level: a reference event = run of
          consecutive DANGEROUS+ hours, detected if any predicted hour falls inside it;
          false events = predicted runs of >= 2 consecutive hours that touch no reference
          DANGEROUS+ hour (per test year).

USAGE (from the DL_SelatSunda folder):
    .\.venv\Scripts\python.exe revision_round3_R2\r3_04_direct_classifier.py
    (needs scikit-learn and xgboost, both already in the .venv used by 05_rolling_origin.py)
OUTPUT: revision_round3_R2\r3_04_classifier.csv (per fold), r3_04_classifier_summary.csv (mean of folds)
HOW TO CHANGE: XGB_PARAMS, FEATURES (in features()), TEST_YEARS, SEED
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from r3_common import CSV, BASE, THR_D, SWH_LIMIT, WS10_LIMIT, heri, OUT

TEST_YEARS = [2021, 2022, 2023, 2024]
HORIZONS = [6, 12, 24]
LOOKBACK, MAX_H = 72, 24
SEED = 42
XGB_PARAMS = dict(n_estimators=600, max_depth=4, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, eval_metric='logloss', early_stopping_rounds=30)
CUTS = np.round(np.arange(0.05, 0.951, 0.01), 2)


def load_utc():
    df = pd.read_csv(CSV, index_col='time', parse_dates=True).loc["2010-01-01":"2024-12-31 23:00"]
    if 'WS10' not in df.columns:
        df['WS10'] = np.hypot(df.U10, df.V10)
    df['MWD_sin'], df['MWD_cos'] = np.sin(np.radians(df.MWD)), np.cos(np.radians(df.MWD))
    cols = ['SWH', 'MWP', 'MWD', 'MWD_sin', 'MWD_cos', 'WS10', 'U10', 'V10', 'MSLP']
    df = df[cols].interpolate(limit=6).ffill().bfill()      # same as 05_rolling_origin.py
    df['HERI'] = heri(df, **BASE)
    df['DANGER'] = ((df.HERI >= THR_D) | (df.SWH > SWH_LIMIT) | (df.WS10 > WS10_LIMIT)).astype(int)
    return df


def features(df):
    X = df[['SWH', 'MWP', 'MWD_sin', 'MWD_cos', 'WS10', 'U10', 'V10', 'MSLP', 'HERI', 'DANGER']].copy()
    for L in (1, 3, 6, 12, 24):
        X[f'SWH_l{L}'] = df.SWH.shift(L)
    for c in ('SWH', 'MWP', 'WS10'):
        X[f'd6_{c}'] = df[c] - df[c].shift(6)
    hr, mo = df.index.hour, df.index.month
    X['hr_s'], X['hr_c'] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
    X['mo_s'], X['mo_c'] = np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)
    return X


def origins(df, a, b):
    part = df.loc[a:b]
    return part.index[LOOKBACK - 1: len(part) - MAX_H]      # identical to 05 test origins


def runs(flag):
    """list of (start, end) positions of consecutive True runs"""
    f = np.r_[False, flag, False].astype(int)
    d = np.diff(f)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def scores(ref, pred):
    tp = np.sum(ref & pred); P = pred.sum(); T = ref.sum()
    rec, prec = tp / max(T, 1), tp / max(P, 1)
    f1 = 2 * rec * prec / max(rec + prec, 1e-12)
    ev = runs(ref)
    det = sum(pred[s:e + 1].any() for s, e in ev)
    fe = sum((e - s + 1) >= 2 and not ref[s:e + 1].any() for s, e in runs(pred))
    return dict(recall=rec, precision=prec, F1=f1, n_ref_hours=int(T), n_pred_hours=int(P),
                ref_events=len(ev), events_detected=int(det), false_events=int(fe))


def best_cut(p, y):
    f1 = [scores(y, p >= c)['F1'] for c in CUTS]
    return float(CUTS[int(np.argmax(f1))])


df = load_utc()
X = features(df)
clim_key = lambda idx: idx.month * 100 + idx.hour
rows = []
for ty in TEST_YEARS:
    o_tr = origins(df, "2010-01-01", f"{ty - 2}-12-31 23:00")
    o_va = origins(df, f"{ty - 1}-01-01", f"{ty - 1}-12-31 23:00")
    o_te = origins(df, f"{ty}-01-01", f"{ty}-12-31 23:00")
    o_tr = o_tr[o_tr >= df.index[0] + pd.Timedelta(hours=24)]          # lags available
    for h in HORIZONS:
        y = lambda o: df.DANGER.reindex(o + pd.Timedelta(hours=h)).to_numpy().astype(bool)
        ytr, yva, yte = y(o_tr), y(o_va), y(o_te)
        Xtr, Xva, Xte = X.loc[o_tr].to_numpy(), X.loc[o_va].to_numpy(), X.loc[o_te].to_numpy()
        res = {}
        # persistence
        res['Persistence'] = (df.DANGER.loc[o_te].to_numpy().astype(bool), np.nan)
        # climatology
        tab = pd.Series(ytr.astype(float), index=clim_key(o_tr)).groupby(level=0).mean()
        pva = tab.reindex(clim_key(o_va)).fillna(0).to_numpy()
        pte = tab.reindex(clim_key(o_te)).fillna(0).to_numpy()
        c = best_cut(pva, yva); res['Climatology'] = (pte >= c, c)
        # logistic regression
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        lr.fit(Xtr, ytr)
        c = best_cut(lr.predict_proba(Xva)[:, 1], yva)
        res['Logistic'] = (lr.predict_proba(Xte)[:, 1] >= c, c)
        # xgboost classifier
        xg = XGBClassifier(random_state=SEED, n_jobs=-1, verbosity=0, **XGB_PARAMS)
        xg.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        c = best_cut(xg.predict_proba(Xva)[:, 1], yva)
        res['XGBoost-clf'] = (xg.predict_proba(Xte)[:, 1] >= c, c)
        for m, (pred, cut) in res.items():
            rows.append(dict(test_year=ty, horizon=f"t+{h}h", model=m, cutoff=cut,
                             n_test=len(o_te), **scores(yte, pred)))
        print(ty, h, {m: round(scores(yte, p)['recall'], 3) for m, (p, _) in res.items()}, flush=True)

res = pd.DataFrame(rows)
summ = (res.groupby(['model', 'horizon'])[['recall', 'precision', 'F1', 'events_detected',
                                            'ref_events', 'false_events']]
        .mean().round(3).reset_index())
OUT.mkdir(parents=True, exist_ok=True)
res.round(4).to_csv(OUT / 'r3_04_classifier.csv', index=False)
summ.to_csv(OUT / 'r3_04_classifier_summary.csv', index=False)
pd.set_option('display.width', 220)
print(res[res.test_year == 2024].round(3).to_string(index=False))
print(summ.to_string(index=False))
