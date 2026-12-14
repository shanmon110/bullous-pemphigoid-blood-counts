"""M19: prespecified, untuned L2 logistic regressions under seven-HA leave-one-out.
Populations: closest values (all known-HA patients) and pre-report values (strict_eligible); all ages and adults only.
Models: A age spline + sex; B A + eosinophil; C A + five routine blood counts; D A + 64 availability indicators.
Comparison: paired patient bootstrap (2000, stratified by held-out HA x outcome, seed 42), conditional on fitted models."""
from benchmark import *
import warnings
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

M4 = PROJECT/'BP_Four_Pairwise_HA_LOCO_Supplement_20261205'
M17 = PROJECT/'BP_M17_LOCO_AgeBaseline_20261214'
M18 = PROJECT/'BP_M18_LOCO_PreReport_20261214'
DATA = PROJECT/'BP_Four_Pairwise_ValidationThresholds_20261202/local_private/data.joblib'
ROUTES = {1: ('RFECV', 'DART'), 2: ('TreeSHAP', 'CatBoost'), 3: ('RFECV', 'DART'), 4: ('L1', 'XGBoost')}
FITTED = ['A', 'B', 'C', 'D']
EOS = 'Eosinophil, absolute'


def load():
    d = dict(joblib.load(DATA))
    d['y5'] = np.asarray(d['y']); d['y'] = (d['y5'] == 0).astype(int); d['ha'] = np.asarray(d['ha'])
    d['clinical'] = np.asarray(d['clinical'], float); d['closest'] = np.asarray(d['X'], float); d['strict'] = np.asarray(d['strict_X'], float)
    d['strict_eligible'] = np.asarray(d['strict_eligible'], bool); d['age'] = d['clinical'][:, 0]
    d['eos'] = [d['features'].index(EOS)]; d['trad'] = [d['features'].index(f) for f in TRAD]
    return d


def subset(d, pop, adult, pair):
    m = np.isin(d['y5'], [0, pair]) & (d['ha'] != 'Unknown')
    if pop == 'strict': m &= d['strict_eligible']
    if adult: m &= d['age'] >= 18
    return m


class Design:
    def __init__(self, model, pop): self.model = model; self.pop = pop

    def fit(self, d, rows):
        n0 = np.empty((len(rows), 0))
        self.prep = Preparation([], 'median_standard').fit(d['clinical'][rows], n0)
        L = d[self.pop][rows]
        if self.model in 'BC':
            self.cols = d['eos'] if self.model == 'B' else d['trad']
            v = np.log1p(L[:, self.cols]); self.med = np.nanmedian(v, axis=0); assert np.isfinite(self.med).all()
            self.sc = StandardScaler().fit(np.where(np.isfinite(v), v, self.med))
        if self.model == 'D':
            m = np.isfinite(L).astype(float); self.keep = np.flatnonzero(m.std(axis=0) > 0); self.sc = StandardScaler().fit(m[:, self.keep])
        return self

    def transform(self, d, rows):
        c = self.prep.transform(d['clinical'][rows], np.empty((len(rows), 0)))[:, :6]  # drop report year
        L = d[self.pop][rows]
        if self.model in 'BC':
            v = np.log1p(L[:, self.cols]); c = np.c_[c, self.sc.transform(np.where(np.isfinite(v), v, self.med))]
        if self.model == 'D':
            c = np.c_[c, self.sc.transform(np.isfinite(L).astype(float)[:, self.keep])]
        assert np.isfinite(c).all(); return c


def fit(d, rows, model, pop):
    des = Design(model, pop).fit(d, rows)
    lr = LogisticRegression(C=1., penalty='l2', solver='lbfgs', max_iter=10000, tol=1e-4, random_state=42)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always'); lr.fit(des.transform(d, rows), d['y'][rows])
    if any(issubclass(w.category, ConvergenceWarning) for w in caught): raise RuntimeError('Classifier nonconvergence')
    return des, lr


def prob(bundle, d, rows):
    des, lr = bundle; return lr.predict_proba(des.transform(d, rows))[:, 1]


def run_cell(d, pop, adult, pair, h):
    s = subset(d, pop, adult, pair); tr = np.flatnonzero(s & (d['ha'] != h)); te = np.flatnonzero(s & (d['ha'] == h))
    y = d['y']; out = dict(rows=te, y=y[te], train_n=len(tr), train_BP=int(y[tr].sum()), train_other=int((y[tr] == 0).sum()))
    splits = [(tr[a], tr[b]) for a, b in StratifiedKFold(3, shuffle=True, random_state=42).split(tr, y[tr])]
    order = np.concatenate([b for a, b in splits])
    for m in FITTED:
        p = np.concatenate([prob(fit(d, a, m, pop), d, b) for a, b in splits]); t = threshold(y[order], p)['threshold']
        bundle = fit(d, tr, m, pop)
        out[m] = dict(p=prob(bundle, d, te), thr=t, n_inputs=int(bundle[1].coef_.shape[1]))
    return out


def auc(y, s):
    y = np.asarray(y, bool); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def calibration(y, p):
    lp = logit(p); a = 0.
    for _ in range(100):
        mu = 1 / (1 + np.exp(-(a + lp))); step = (y - mu).sum() / (mu * (1 - mu)).sum(); a += step
        if abs(step) < 1e-10: break
    X = np.c_[np.ones_like(lp), lp]; b = np.zeros(2)
    for _ in range(100):
        mu = 1 / (1 + np.exp(-X @ b)); step = np.linalg.solve(X.T @ (X * (mu * (1 - mu))[:, None]), X.T @ (y - mu)); b += step
        if np.abs(step).max() < 1e-10: break
    return a, b[1]


def reference(pop, pair, h, kind):
    """M0LR / M2 held-out predictions from earlier experiments (all ages only)."""
    tag = 'LOCO_' if pop == 'closest' else 'STRICT_LOCO_'
    if kind == 'M0LR':
        root = M17 if pop == 'closest' else M18; s, c = 'M0LR', 'LR'
    else:
        root = M4 if pop == 'closest' else M18; s, c = ROUTES[pair]
    f = root/'local_private/predictions'/f'BP_vs_{PAIRS[pair]}__{tag}{h}__{s}__{c}.joblib'
    if not f.exists(): return None
    z = joblib.load(f); return dict(rows=np.asarray(z['rows']), y=np.asarray(z['y']), p=z['raw'][:, 1], thr=z['threshold'])


def assemble(d, cells, pop, adult, pair):
    parts = [(h, cells[(pop, adult, pair, h)]) for h in CLUSTERS]
    A = dict(rows=np.concatenate([c['rows'] for h, c in parts]), y=np.concatenate([c['y'] for h, c in parts]),
             ha=np.concatenate([np.repeat(h, len(c['rows'])) for h, c in parts]))
    A['age'] = d['age'][A['rows']]; models = list(FITTED)
    for m in FITTED:
        A[m + '_p'] = np.concatenate([c[m]['p'] for h, c in parts]); A[m + '_pred'] = np.concatenate([c[m]['p'] >= c[m]['thr'] for h, c in parts])
    if not adult:
        for kind in ['M0LR', 'M2']:
            refs = [reference(pop, pair, h, kind) for h, c in parts]
            if any(r is None for r in refs): continue
            ps = []; preds = []
            for (h, c), r in zip(parts, refs):
                pos = {v: i for i, v in enumerate(r['rows'])}; ix = np.array([pos[v] for v in c['rows']])
                assert len(r['rows']) == len(c['rows']) and np.array_equal(r['y'][ix], c['y'])
                ps.append(r['p'][ix]); preds.append(r['p'][ix] >= r['thr'])
            A[kind + '_p'] = np.concatenate(ps); A[kind + '_pred'] = np.concatenate(preds); models.append(kind)
    A['models'] = models; return A


def stats(A, ix):
    y = A['y'][ix]; ha = A['ha'][ix]; age = A['age'][ix]; res = {}
    cl = [h for h in CLUSTERS if (ha == h).any()]
    for m in A['models']:
        p = A[m + '_p'][ix]; pr = A[m + '_pred'][ix]; sens = pr[y == 1].mean(); spec = (~pr[y == 0]).mean()
        res[m] = dict(AUC_cluster_mean=float(np.nanmean([auc(y[ha == h], p[ha == h]) for h in cl])), AUC_pooled=auc(y, p),
                      sensitivity=sens, specificity=spec, balanced_accuracy=(sens + spec) / 2, Brier=float(np.mean((p - y) ** 2)),
                      AUC_age_lt65=auc(y[age < 65], p[age < 65]), AUC_age_ge65=auc(y[age >= 65], p[age >= 65]))
    pr = age >= 65; sens = pr[y == 1].mean(); spec = (~pr[y == 0]).mean()
    res['Age'] = dict(AUC_cluster_mean=float(np.nanmean([auc(y[ha == h], age[ha == h]) for h in cl])), AUC_pooled=auc(y, age),
                      sensitivity=sens, specificity=spec, balanced_accuracy=(sens + spec) / 2)
    return res


CONTRASTS = [('C', 'A'), ('D', 'A'), ('B', 'A'), ('C', 'B'), ('C', 'Age'), ('C', 'M2'), ('A', 'M0LR')]


def compare(A, label, rng):
    n = len(A['y']); point = stats(A, np.arange(n)); pooled = []; diffs = []
    groups = [g for g in (np.flatnonzero((A['ha'] == h) & (A['y'] == k)) for h in CLUSTERS for k in [0, 1]) if len(g)]
    draws = [stats(A, np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])) for _ in range(2000)]
    for m, s in point.items():
        row = dict(**label, model=m, n=n, BP_n=int(A['y'].sum()), other_n=int((A['y'] == 0).sum()), **s)
        if m != 'Age':
            row['cal_intercept'], row['cal_slope'] = calibration(A['y'], A[m + '_p'])
        for k in s:
            v = np.array([x[m][k] for x in draws]); v = v[np.isfinite(v)]; lo, hi = np.quantile(v, [.025, .975]); row[k + '_CI'] = f'[{lo:.3f}, {hi:.3f}]'
        pooled.append(row)
    for a, b in CONTRASTS:
        if a not in point or b not in point: continue
        for k in point[a]:
            if k not in point[b]: continue
            v = np.array([x[a][k] - x[b][k] for x in draws]); v = v[np.isfinite(v)]; lo, hi = np.quantile(v, [.025, .975])
            diffs.append(dict(**label, contrast=f'{a}-{b}', metric=k, estimate=point[a][k] - point[b][k], CI_low=lo, CI_high=hi, draws=len(v)))
    return pooled, diffs


def coefficients(d):
    rows_out = []
    for pop in ['closest', 'strict']:
        for pair in ROUTES:
            rows = np.flatnonzero(subset(d, pop, False, pair))
            for m in ['B', 'C']:
                des, lr = fit(d, rows, m, pop)
                names = [d['features'][j] for j in des.cols]; beta = lr.coef_[0][6:]
                for nm, b, sd, med in zip(names, beta, des.sc.scale_, des.med):
                    rows_out.append(dict(population=pop, pair=PAIRS[pair], model=m, test=nm, n=len(rows), OR_per_SD_log1p=float(np.exp(b)),
                                         SD_log1p=float(sd), median_value=float(np.expm1(med)), direction='higher favours BP' if b > 0 else 'higher favours comparator'))
    return pd.DataFrame(rows_out)


def main():
    for sub in ['tables', 'qa', 'local_private']: (ROOT/sub).mkdir(parents=True, exist_ok=True)
    assert sha_file(DATA) == read(M4/'config.json')['data_sha256'], 'data changed'
    d = load(); cells = {}; counts = []; started = time.strftime('%Y-%m-%d %H:%M:%S')
    with threadpool_limits(limits=1):
        for pop in ['closest', 'strict']:
            for adult in [False, True]:
                for pair in ROUTES:
                    for h in CLUSTERS:
                        c = run_cell(d, pop, adult, pair, h); cells[(pop, adult, pair, h)] = c
                        counts.append(dict(population=pop, adults_only=adult, pair=PAIRS[pair], heldout_HA=h, train_BP=c['train_BP'], train_other=c['train_other'],
                                           test_BP=int(c['y'].sum()), test_other=int((c['y'] == 0).sum()), **{f'{m}_inputs': c[m]['n_inputs'] for m in FITTED}, **{f'{m}_threshold': c[m]['thr'] for m in FITTED}))
                    log(f'fitted {pop} adults_only={adult} {PAIRS[pair]}')
        save_private(ROOT/'local_private/cells.joblib', cells)
        pd.DataFrame(counts).to_csv(ROOT/'tables/Split_counts_thresholds.csv', index=False, encoding='utf-8-sig')
        coefficients(d).to_csv(ROOT/'tables/Coefficients_full_cohort.csv', index=False, encoding='utf-8-sig')
        rng = np.random.default_rng(42); pooled = []; diffs = []
        for pop in ['closest', 'strict']:
            for adult in [False, True]:
                for pair in ROUTES:
                    A = assemble(d, cells, pop, adult, pair)
                    p, df = compare(A, dict(population=pop, adults_only=adult, pair=PAIRS[pair]), rng); pooled += p; diffs += df
                    log(f'compared {pop} adults_only={adult} {PAIRS[pair]} models={A["models"]}')
    pd.DataFrame(pooled).to_csv(ROOT/'tables/LOCO_pooled.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(diffs).to_csv(ROOT/'tables/Paired_differences.csv', index=False, encoding='utf-8-sig')
    dump(ROOT/'config.json', dict(experiment=ROOT.name, data_sha256=sha_file(DATA), started=started, finished=time.strftime('%Y-%m-%d %H:%M:%S'),
                                  models=dict(A='age spline + sex', B='A + log1p eosinophil', C='A + log1p five routine counts', D='A + 64 availability indicators'),
                                  lr=dict(C=1., penalty='l2', solver='lbfgs', max_iter=10000, class_weight=None), bootstrap=dict(draws=2000, seed=42, strata='heldout HA x outcome'),
                                  source_sha256={q.name: sha_file(q) for q in (ROOT/'source').glob('*.py')}))
    log('finished')


if __name__ == '__main__':
    main()
