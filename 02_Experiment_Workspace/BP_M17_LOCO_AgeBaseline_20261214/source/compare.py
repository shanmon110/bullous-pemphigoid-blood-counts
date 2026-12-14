"""M17 comparison: M2 (saved M4 held-out predictions) vs M0, M0-LR, age rule on the same held-out patients.
Bootstrap: 2000 patient resamples stratified by held-out HA x outcome, seed 42, conditional on fitted models."""
import m17  # applies the same patches / paths as the run
from m17 import *
from scipy.stats import rankdata

VARIANTS = ['M2', 'M0', 'M0LR']
LABEL = {'M2': 'M2 (blood tests + age/sex/year, original route)', 'M0': 'M0 (age/sex/year, same classifier, tuned)', 'M0LR': 'M0-LR (age/sex/year, fixed L2 logistic)'}


def auc(y, s):
    y = np.asarray(y, bool); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def source_dir(variant):
    return M4 if variant == 'M2' else ROOT


def load_pair(pair, jobs):
    s, c = ROUTES[pair]; sel = {'M2': (s, c), 'M0': ('M0', c), 'M0LR': ('M0LR', 'LR')}
    d = B.binary_data(B.load_data()); age = np.asarray(d['clinical'], float)[:, 0]; ha = np.asarray(d['ha'])
    out = {}
    for v in VARIANTS + (['M2rep'] if pair == 4 else []):
        ss, cc = sel['M2' if v == 'M2rep' else v]; base = ROOT if v == 'M2rep' else source_dir(v)
        parts = []
        for p, t in jobs:
            if p != pair: continue
            z = joblib.load(base/'local_private/predictions'/f'{B.name_for(p, t, ss, cc)}.joblib')
            assert np.array_equal(z['rows'], np.asarray(t['test'], int))
            parts.append(dict(rows=z['rows'], y=z['y'], p=z['raw'][:, 1], pred=z['raw'][:, 1] >= z['threshold'], thr=z['threshold'], ha=t['heldout_HA']))
        out[v] = parts
    rows = np.concatenate([q['rows'] for q in out['M2']])
    for v in out: assert np.array_equal(np.concatenate([q['rows'] for q in out[v]]), rows)
    y = np.concatenate([q['y'] for q in out['M2']]).astype(int)
    assert np.array_equal(y, d['y'][rows])
    A = dict(rows=rows, y=y, ha=ha[rows], age=age[rows])
    for v, parts in out.items():
        A[v + '_p'] = np.concatenate([q['p'] for q in parts]); A[v + '_pred'] = np.concatenate([q['pred'] for q in parts])
        A[v + '_thr'] = {q['ha']: q['thr'] for q in parts}
    A['rule_pred'] = A['age'] >= 65
    return A


def stats(A, ix):
    y = A['y'][ix]; ha = A['ha'][ix]; age = A['age'][ix]; res = {}
    for v in VARIANTS:
        p = A[v + '_p'][ix]; pr = A[v + '_pred'][ix]
        sens = pr[y == 1].mean(); spec = (~pr[y == 0]).mean()
        res[v] = dict(AUC_pooled=auc(y, p), AUC_cluster_mean=float(np.mean([auc(y[ha == h], p[ha == h]) for h in CLUSTERS])),
                      sensitivity=sens, specificity=spec, balanced_accuracy=(sens + spec) / 2, Brier=float(np.mean((p - y) ** 2)),
                      AUC_age_lt65=auc(y[age < 65], p[age < 65]), AUC_age_ge65=auc(y[age >= 65], p[age >= 65]))
    pr = A['rule_pred'][ix]; sens = pr[y == 1].mean(); spec = (~pr[y == 0]).mean()
    res['AgeRule'] = dict(sensitivity=sens, specificity=spec, balanced_accuracy=(sens + spec) / 2,
                          AUC_pooled=auc(y, age), AUC_cluster_mean=float(np.mean([auc(y[ha == h], age[ha == h]) for h in CLUSTERS])))
    return res


def main():
    jobs = joblib.load(B.JOBS_SOURCE); rng = np.random.default_rng(42)
    pooled = []; by_cluster = []; diffs = []; rep = []; strata_rows = []
    for pair in ROUTES:
        A = load_pair(pair, jobs); name = PAIRS[pair]; n = len(A['y'])
        if 'M2rep_p' in A:
            for h in CLUSTERS:
                m = A['ha'] == h
                rep.append(dict(pair=name, HA=h, n=int(m.sum()), max_abs_prob_diff=float(np.max(np.abs(A['M2rep_p'][m] - A['M2_p'][m]))),
                                threshold_equal=bool(A['M2rep_thr'][h] == A['M2_thr'][h]), decisions_equal=bool(np.array_equal(A['M2rep_pred'][m], A['M2_pred'][m]))))
        point = stats(A, np.arange(n))
        for v, s in point.items(): pooled.append(dict(pair=name, model=v, n=n, BP_n=int(A['y'].sum()), other_n=int((A['y'] == 0).sum()), **s))
        for h in CLUSTERS:
            m = A['ha'] == h; y = A['y'][m]
            for v in VARIANTS:
                pr = A[v + '_pred'][m]
                by_cluster.append(dict(pair=name, HA=h, model=v, BP_n=int(y.sum()), other_n=int((y == 0).sum()), AUC=auc(y, A[v + '_p'][m]),
                                       sensitivity=pr[y == 1].mean(), specificity=(~pr[y == 0]).mean(), threshold=A[v + '_thr'][h]))
            pr = A['rule_pred'][m]
            by_cluster.append(dict(pair=name, HA=h, model='AgeRule', BP_n=int(y.sum()), other_n=int((y == 0).sum()), AUC=auc(y, A['age'][m]),
                                   sensitivity=pr[y == 1].mean(), specificity=(~pr[y == 0]).mean(), threshold=65.0))
        for k in [0, 1]:
            for lab, msk in [('<65', A['age'] < 65), ('>=65', A['age'] >= 65)]:
                strata_rows.append(dict(pair=name, age=lab, outcome='BP' if k else 'comparator', n=int(((A['y'] == k) & msk).sum())))
        groups = [np.flatnonzero((A['ha'] == h) & (A['y'] == k)) for h in CLUSTERS for k in [0, 1]]
        draws = []
        for _ in range(2000):
            ix = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups]); draws.append(stats(A, ix))
        contrasts = [('M2', 'M0'), ('M2', 'M0LR'), ('M2', 'AgeRule'), ('M0', 'AgeRule')]
        for a, b in contrasts:
            for metric in point[a]:
                if metric not in point[b]: continue
                dv = np.array([x[a][metric] - x[b][metric] for x in draws]); dv = dv[np.isfinite(dv)]
                lo, hi = np.quantile(dv, [.025, .975])
                diffs.append(dict(pair=name, contrast=f'{a}-{b}', metric=metric, estimate=point[a][metric] - point[b][metric], CI_low=lo, CI_high=hi, draws=len(dv)))
        for v in list(point):
            for metric in point[v]:
                vals = np.array([x[v][metric] for x in draws]); vals = vals[np.isfinite(vals)]; lo, hi = np.quantile(vals, [.025, .975])
                for r in pooled:
                    if r['pair'] == name and r['model'] == v: r[metric + '_CI'] = f'[{lo:.3f}, {hi:.3f}]'
        log(f'{name} done')
    (ROOT/'tables').mkdir(exist_ok=True)
    pd.DataFrame(pooled).to_csv(ROOT/'tables/LOCO_pooled.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(by_cluster).to_csv(ROOT/'tables/LOCO_by_cluster.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(diffs).to_csv(ROOT/'tables/Paired_differences.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(strata_rows).to_csv(ROOT/'tables/Age_strata_counts.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(rep).to_csv(ROOT/'tables/Replication_check.csv', index=False, encoding='utf-8-sig')
    dump(ROOT/'qa/compare_validation.json', dict(same_heldout_patients_all_models=True, bootstrap=2000, strata='heldout HA x outcome', seed=42, conditional_on_fitted_models=True))


if __name__ == '__main__':
    main()
