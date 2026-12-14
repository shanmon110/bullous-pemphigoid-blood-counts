"""Aggregate numbers for the JEADV manuscript (no patient-level output).
Reads the frozen analysis data and the M17/M18/M19 outputs; writes CSV/JSON summaries to ../numbers."""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE.parent/'numbers'
WS = HERE.parents[1]/'02_Experiment_Workspace'; M19 = WS/'BP_M19_LOCO_SimpleLR_20261214'
sys.path.insert(0, str(M19/'source'))
import m19
from m19 import *
from sklearn.preprocessing import SplineTransformer

d = m19.load(); y5 = d['y5']; ha = d['ha']; c = d['clinical']; X = d['closest']; feats = d['features']
G = ['BP', 'Pemphigus', 'Eczema', 'Urticaria', 'Prurigo']; known = ha != 'Unknown'


# ---- models fitted to all patients for publication (odds ratios and the Model C specification).
# Same as m19.fit except for the age knots: the boundary knots are fixed at 0 and 110 years and the interior knots are the
# tertiles rounded to 0.1 year, so that the published knot vector does not reveal the age of the youngest or oldest patient.
def published_knots(age):
    assert age.min() >= 0 and age.max() < 110
    t = np.round(np.quantile(age, [1 / 3, 2 / 3]), 1)
    return np.array([[0.], [t[0]], [t[1]], [110.]])


def fit_published(d, rows, mod):
    des = m19.Design(mod, 'closest').fit(d, rows); age = d['clinical'][rows][:, [0]]
    des.prep.age = SplineTransformer(knots=published_knots(age[:, 0]), degree=3, include_bias=False, extrapolation='linear').fit(age)
    des.prep.age_scale = StandardScaler().fit(des.prep.age.transform(age))
    lr = LogisticRegression(C=1., penalty='l2', solver='lbfgs', max_iter=10000, tol=1e-4, random_state=42)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always'); lr.fit(des.transform(d, rows), d['y'][rows])
    if any(issubclass(w.category, ConvergenceWarning) for w in caught): raise RuntimeError('Classifier nonconvergence')
    return des, lr

# ---- Table 1 (known-cluster analysis cohort) and flow counts
def mq(v, nd=2): return f'{np.median(v):.{nd}f} ({np.quantile(v, .25):.{nd}f}–{np.quantile(v, .75):.{nd}f})'
rows = []
for k, g in enumerate(G):
    m = (y5 == k) & known; a = c[m, 0]; n = int(m.sum()); r = dict(group=g, n=n)
    r['age'] = mq(a, 1); r['age_ge65'] = f'{int((a >= 65).sum())} ({(a >= 65).mean()*100:.1f})'; r['age_lt18'] = f'{int((a < 18).sum())} ({(a < 18).mean()*100:.1f})'
    r['male'] = f'{int((c[m, 1] == 1).sum())} ({(c[m, 1] == 1).mean()*100:.1f})'; r['year'] = f'{int(np.median(c[m, 2]))} ({int(np.quantile(c[m, 2], .25))}–{int(np.quantile(c[m, 2], .75))})'
    for t in TRAD:
        v = X[m, feats.index(t)]; ok = np.isfinite(v); r[t] = mq(v[ok], 0 if t == 'Platelet' else 2); r[t + ' n'] = f'{int(ok.sum())} ({ok.mean()*100:.1f})'
    e = X[m, feats.index('Eosinophil, absolute')]; e = e[np.isfinite(e)]; r['eos_ge0.5'] = f'{int((e >= .5).sum())} ({(e >= .5).mean()*100:.1f})'
    r['pre_report'] = f'{int((m & d["strict_eligible"]).sum())} ({(m & d["strict_eligible"]).sum()/n*100:.1f})'
    rows.append(r)
t1 = pd.DataFrame(rows); t1.to_csv(OUT/'Table1_known_cluster.csv', index=False, encoding='utf-8-sig')
flow = dict(mother=dict(BP=2550, Pemphigus=298, Eczema=623, Urticaria=331, Prurigo=564),
            included={g: int((y5 == k).sum()) for k, g in enumerate(G)}, unknown_cluster={g: int(((y5 == k) & ~known).sum()) for k, g in enumerate(G)},
            analysed={g: int(((y5 == k) & known).sum()) for k, g in enumerate(G)}, pre_report_analysed={g: int(((y5 == k) & known & d['strict_eligible']).sum()) for k, g in enumerate(G)},
            adults_analysed={g: int(((y5 == k) & known & (c[:, 0] >= 18)).sum()) for k, g in enumerate(G)})
json.dump(flow, open(OUT/'flow.json', 'w'), indent=1)

# ---- per-cluster counts and AUCs (main analysis, all ages)
cells = joblib.load(M19/'local_private/cells.joblib'); pc = []; cal = []
# pipeline AUCs in held-out clusters from M18; m19.assemble drops the pipeline for a comparison when any cluster is not estimable
m18c = pd.read_csv(WS/'BP_M18_LOCO_PreReport_20261214/tables/PreReport_by_cluster.csv').query("model == 'M2_pre'").set_index(['pair', 'HA']).AUC
for pop in ['closest', 'strict']:
    for pair in ROUTES:
        A = m19.assemble(d, cells, pop, False, pair)
        for h in CLUSTERS:
            mm = A['ha'] == h; yy = A['y'][mm]; r = dict(population=pop, pair=PAIRS[pair], HA=h, BP=int(yy.sum()), comparator=int((yy == 0).sum()))
            for mod in A['models']: r[mod] = m19.auc(yy, A[mod + '_p'][mm])
            if pop == 'strict' and 'M2' in A['models']: assert abs(r['M2'] - m18c[(PAIRS[pair], h)]) < 1e-12
            if pop == 'strict' and 'M2' not in A['models']: r['M2'] = float(m18c.get((PAIRS[pair], h), np.nan))
            r['Age'] = m19.auc(yy, A['age'][mm]); pc.append(r)
        if pop == 'closest':
            for mod in ['C', 'M2']:
                p = A[mod + '_p']; yy = A['y']; edges = np.quantile(p, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, 9)
                for i in range(10):
                    s = b == i
                    if s.any(): cal.append(dict(pair=PAIRS[pair], model=mod, bin=i + 1, n=int(s.sum()), mean_pred=float(p[s].mean()), observed=float(yy[s].mean())))
pd.DataFrame(pc).to_csv(OUT/'Cluster_AUCs.csv', index=False, encoding='utf-8-sig')
pd.DataFrame(cal).to_csv(OUT/'Calibration_bins.csv', index=False, encoding='utf-8-sig')

# ---- full specification of model C fitted to all analysed patients (closest values, all ages)
spec = []
for pair in ROUTES:
    rows_ = np.flatnonzero(m19.subset(d, 'closest', False, pair)); des, lr = fit_published(d, rows_, 'C')
    sp = des.prep.age; knots = sp.bsplines_[0].t; base = published_knots(d['clinical'][rows_, 0])[:, 0]
    assert np.allclose(knots[3:7], base) and base[0] == 0 and base[-1] == 110 and np.allclose(base[1:3], np.round(base[1:3], 1))
    names = [f'age_spline_{i+1}' for i in range(5)] + ['male_sex'] + [f'log1p_{feats[j]}' for j in des.cols]
    spec.append(dict(pair=PAIRS[pair], n=len(rows_), intercept=float(lr.intercept_[0]), coefficients=dict(zip(names, map(float, lr.coef_[0]))),
                     age_spline=dict(degree=3, knot_vector=[round(float(k), 6) for k in knots], extrapolation='linear',
                                     knots='boundary knots fixed at 0 and 110 years; interior knots at the tertiles of age rounded to 0.1 year',
                                     basis_mean=list(map(float, des.prep.age_scale.mean_)), basis_sd=list(map(float, des.prep.age_scale.scale_))),
                     counts=dict(transform='log(1 + x), x in 10^9/L', impute_median_log1p=dict(zip([feats[j] for j in des.cols], map(float, des.med))),
                                 mean_log1p=dict(zip([feats[j] for j in des.cols], map(float, des.sc.mean_))), sd_log1p=dict(zip([feats[j] for j in des.cols], map(float, des.sc.scale_)))),
                     note='linear predictor = intercept + sum(coef * standardised input); probability of BP = 1/(1+exp(-lp))'))
json.dump(spec, open(OUT/'ModelC_specification.json', 'w'), indent=1)

# ---- M17 contrast for ML pipeline vs age (main analysis)
m17 = pd.read_csv(WS/'BP_M17_LOCO_AgeBaseline_20261214/tables/Paired_differences.csv')
m17[m17.metric.isin(['AUC_cluster_mean', 'AUC_pooled'])].to_csv(OUT/'M17_paired_differences_AUC.csv', index=False, encoding='utf-8-sig')
print(t1.T.to_string()); print(json.dumps(flow, indent=1))
print(pd.DataFrame(pc).query("population=='closest'").groupby('pair')[['comparator']].agg(['min', 'max']))
print(pd.DataFrame(pc).query("population=='strict'").groupby('pair')[['comparator']].agg(['min', 'max']))

# ---- odds ratios per SD (log1p scale) for models B and C in each full comparison cohort, 2000 stratified bootstrap CIs
rng = np.random.default_rng(42); orr = []
with threadpool_limits(limits=1):
    for pair in ROUTES:
        rows_ = np.flatnonzero(m19.subset(d, 'closest', False, pair)); yy = d['y'][rows_]
        strata = [rows_[yy == 0], rows_[yy == 1]]
        for mod in ['B', 'C']:
            des, lr = fit_published(d, rows_, mod); names = [feats[j] for j in des.cols]; est = np.exp(lr.coef_[0][6:])
            boot = np.array([np.exp(fit_published(d, np.concatenate([rng.choice(s, len(s), replace=True) for s in strata]), mod)[1].coef_[0][6:]) for _ in range(2000)])
            for i, nm in enumerate(names):
                lo, hi = np.quantile(boot[:, i], [.025, .975])
                orr.append(dict(pair=PAIRS[pair], model=mod, test=nm, n=len(rows_), OR=float(est[i]), CI_low=float(lo), CI_high=float(hi), SD_log1p=float(des.sc.scale_[i])))
pd.DataFrame(orr).to_csv(OUT/'OR_per_SD_bootstrap.csv', index=False, encoding='utf-8-sig')
print(pd.DataFrame(orr).query("model=='C'").round(2).to_string(index=False))
