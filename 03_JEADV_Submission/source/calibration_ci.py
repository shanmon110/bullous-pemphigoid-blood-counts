"""Writes numbers/Calibration_CI.csv: 95% CIs for the calibration intercept and slope of the held-out predictions.

M19 reported these two measures as point estimates. This script replays the M19 bootstrap exactly (same random generator, seed and
order of comparisons, 2000 resamples stratified by held-out cluster and diagnosis, conditional on the fitted models) and computes the
calibration intercept and slope in each resample, so the intervals use the same resamples as every other CI in the paper.
A check confirms the replay: the pooled-AUC CI of every model is recomputed and must equal the one M19 saved.
Reads local held-out predictions; writes aggregate results only.  Run:  ../../.venv/bin/bp-python calibration_ci.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
HERE = Path(__file__).resolve().parent; OUT = HERE.parent/'numbers'
M19 = HERE.parents[1]/'02_Experiment_Workspace'/'BP_M19_LOCO_SimpleLR_20261214'
sys.path.insert(0, str(M19/'source'))
import m19

d = m19.load(); cells = joblib.load(M19/'local_private/cells.joblib')
saved = pd.read_csv(M19/'tables/LOCO_pooled.csv')
rng = np.random.default_rng(42); out = []
for pop in ['closest', 'strict']:                       # same loop order as m19.main
    for adult in [False, True]:
        for pair in m19.ROUTES:
            A = m19.assemble(d, cells, pop, adult, pair); y = A['y']; n = len(y)
            groups = [g for g in (np.flatnonzero((A['ha'] == h) & (A['y'] == k)) for h in m19.CLUSTERS for k in [0, 1]) if len(g)]
            models = [m for m in A['models'] if m != 'Age']
            draws = {m: [] for m in models}; aucs = {m: [] for m in models}
            for _ in range(2000):
                idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
                for m in models:
                    draws[m].append(m19.calibration(y[idx], A[m + '_p'][idx])); aucs[m].append(m19.auc(y[idx], A[m + '_p'][idx]))
            for m in models:
                ref = saved[(saved.population == pop) & (saved.adults_only == adult) & (saved.pair == m19.PAIRS[pair]) & (saved.model == m)].iloc[0]
                v = np.array(aucs[m]); v = v[np.isfinite(v)]; lo, hi = np.quantile(v, [.025, .975])
                assert ref.AUC_pooled_CI == f'[{lo:.3f}, {hi:.3f}]', ('bootstrap replay differs from M19', pop, adult, pair, m)
                a, b = m19.calibration(y, A[m + '_p']); assert abs(a - ref.cal_intercept) < 1e-9 and abs(b - ref.cal_slope) < 1e-9
                v = np.array(draws[m]); v = v[np.isfinite(v).all(axis=1)]
                (ia, ib), (sa, sb) = np.quantile(v[:, 0], [.025, .975]), np.quantile(v[:, 1], [.025, .975])
                out.append(dict(population=pop, adults_only=adult, pair=m19.PAIRS[pair], model=m, n=n, cal_intercept=a, cal_intercept_CI_low=ia,
                                cal_intercept_CI_high=ib, cal_slope=b, cal_slope_CI_low=sa, cal_slope_CI_high=sb, draws=len(v)))
            print(pop, adult, m19.PAIRS[pair], 'done', flush=True)
pd.DataFrame(out).to_csv(OUT/'Calibration_CI.csv', index=False, encoding='utf-8-sig')
print('bootstrap replay matched M19 for every pooled-AUC CI; wrote', len(out), 'rows')
