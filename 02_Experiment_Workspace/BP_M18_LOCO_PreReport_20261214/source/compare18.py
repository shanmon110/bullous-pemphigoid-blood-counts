"""M18 comparison on the same pre-report held-out patients: M2 pre-report (retrained) vs age, M0-LR (retrained), and M4's closest-value M2 predictions restricted to these patients.
Bootstrap: 2000 resamples stratified by held-out HA x outcome, seed 42, conditional on fitted models."""
import m18
from m18 import *
from scipy.stats import rankdata

MODELS = ['M2_pre', 'M0LR', 'M2_closest']


def auc(y, s):
    y = np.asarray(y, bool); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def load_pair(pair, jobs, m4jobs):
    s, c = ROUTES[pair]; d = B.binary_data(load_strict())
    age = np.asarray(d['clinical'], float)[:, 0]; ha = np.asarray(d['ha'])
    m4 = {t['heldout_HA']: t for p, t in m4jobs if p == pair}
    parts = []; missing = []
    for p, t in jobs:
        if p != pair: continue
        h = t['heldout_HA']; te = np.asarray(t['test'], int)
        f_pre = ROOT/'local_private/predictions'/f'{B.name_for(p, t, s, c)}.joblib'
        f_lr = ROOT/'local_private/predictions'/f'{B.name_for(p, t, "M0LR", "LR")}.joblib'
        if not f_pre.exists() or not f_lr.exists(): missing.append(h); continue
        zp = joblib.load(f_pre); zl = joblib.load(f_lr)
        zc = joblib.load(M4/'local_private/predictions'/f'{B.name_for(p, m4[h], s, c)}.joblib')
        pos = {r: i for i, r in enumerate(zc['rows'])}; ic = np.array([pos[r] for r in te])
        assert np.array_equal(zp['rows'], te) and np.array_equal(zl['rows'], te) and np.array_equal(zc['y'][ic], zp['y'])
        parts.append(dict(ha=h, rows=te, y=zp['y'].astype(int),
                          M2_pre_p=zp['raw'][:, 1], M2_pre_pred=zp['raw'][:, 1] >= zp['threshold'], M2_pre_thr=zp['threshold'],
                          M0LR_p=zl['raw'][:, 1], M0LR_pred=zl['raw'][:, 1] >= zl['threshold'], M0LR_thr=zl['threshold'],
                          M2_closest_p=zc['raw'][ic, 1], M2_closest_pred=zc['raw'][ic, 1] >= zc['threshold'], M2_closest_thr=zc['threshold']))
    A = {k: np.concatenate([q[k] for q in parts]) for k in ['rows', 'y'] + [m + s_ for m in MODELS for s_ in ['_p', '_pred']]} if parts else {}
    if parts:
        A['ha'] = np.concatenate([np.repeat(q['ha'], len(q['y'])) for q in parts]); A['age'] = age[A['rows']]
        A['thr'] = {q['ha']: {m: q[m + '_thr'] for m in MODELS} for q in parts}
    return A, missing


def stats(A, ix, clusters):
    y = A['y'][ix]; ha = A['ha'][ix]; age = A['age'][ix]; res = {}
    for m in MODELS:
        p = A[m + '_p'][ix]; pr = A[m + '_pred'][ix]; sens = pr[y == 1].mean(); spec = (~pr[y == 0]).mean()
        res[m] = dict(AUC_cluster_mean=float(np.nanmean([auc(y[ha == h], p[ha == h]) for h in clusters])), AUC_pooled=auc(y, p),
                      sensitivity=sens, specificity=spec, balanced_accuracy=(sens + spec) / 2, Brier=float(np.mean((p - y) ** 2)),
                      AUC_age_lt65=auc(y[age < 65], p[age < 65]), AUC_age_ge65=auc(y[age >= 65], p[age >= 65]))
    pr = age >= 65; sens = pr[y == 1].mean(); spec = (~pr[y == 0]).mean()
    res['Age'] = dict(AUC_cluster_mean=float(np.nanmean([auc(y[ha == h], age[ha == h]) for h in clusters])), AUC_pooled=auc(y, age),
                      sensitivity=sens, specificity=spec, balanced_accuracy=(sens + spec) / 2)
    return res


def main():
    jobs = joblib.load(B.JOBS_SOURCE); m4jobs = joblib.load(M4/'local_private/jobs.joblib'); rng = np.random.default_rng(42)
    pooled = []; diffs = []; by_cluster = []; status = []
    for pair in ROUTES:
        name = PAIRS[pair]; A, missing = load_pair(pair, jobs, m4jobs)
        status.append(dict(pair=name, clusters_estimable=7 - len(missing), not_estimable=';'.join(missing)))
        if not A: continue
        clusters = [h for h in CLUSTERS if h not in missing]
        for h in clusters:
            m = A['ha'] == h; y = A['y'][m]
            for mm in MODELS:
                pr = A[mm + '_pred'][m]
                by_cluster.append(dict(pair=name, HA=h, model=mm, BP_n=int(y.sum()), other_n=int((y == 0).sum()), AUC=auc(y, A[mm + '_p'][m]), sensitivity=pr[y == 1].mean(), specificity=(~pr[y == 0]).mean(), threshold=A['thr'][h][mm]))
            pr = A['age'][m] >= 65
            by_cluster.append(dict(pair=name, HA=h, model='Age', BP_n=int(y.sum()), other_n=int((y == 0).sum()), AUC=auc(y, A['age'][m]), sensitivity=pr[y == 1].mean(), specificity=(~pr[y == 0]).mean(), threshold=65.0))
        if missing:
            log(f'{name}: not estimable in {missing}; pooled summary skipped as prespecified'); continue
        n = len(A['y']); point = stats(A, np.arange(n), clusters)
        groups = [np.flatnonzero((A['ha'] == h) & (A['y'] == k)) for h in clusters for k in [0, 1]]
        draws = [stats(A, np.concatenate([rng.choice(g, len(g), replace=True) for g in groups]), clusters) for _ in range(2000)]
        for m, s_ in point.items():
            row = dict(pair=name, model=m, n=n, BP_n=int(A['y'].sum()), other_n=int((A['y'] == 0).sum()), **s_)
            for k in s_:
                v = np.array([x[m][k] for x in draws]); v = v[np.isfinite(v)]; lo, hi = np.quantile(v, [.025, .975]); row[k + '_CI'] = f'[{lo:.3f}, {hi:.3f}]'
            pooled.append(row)
        for a, b in [('M2_pre', 'Age'), ('M2_pre', 'M0LR'), ('M2_pre', 'M2_closest'), ('M2_closest', 'Age')]:
            for k in point[a]:
                if k not in point[b]: continue
                v = np.array([x[a][k] - x[b][k] for x in draws]); v = v[np.isfinite(v)]; lo, hi = np.quantile(v, [.025, .975])
                diffs.append(dict(pair=name, contrast=f'{a}-{b}', metric=k, estimate=point[a][k] - point[b][k], CI_low=lo, CI_high=hi, draws=len(v)))
        log(f'{name} done')
    pd.DataFrame(status).to_csv(ROOT/'tables/Estimability.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(pooled).to_csv(ROOT/'tables/PreReport_pooled.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(by_cluster).to_csv(ROOT/'tables/PreReport_by_cluster.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(diffs).to_csv(ROOT/'tables/Paired_differences.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
