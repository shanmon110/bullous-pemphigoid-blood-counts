"""M20: sensitivity analysis for the lab-selection difference between cases and comparators.

In the main analysis (M19), comparator counts were selected from all results within 14 days and a test whose results on the nearest
day conflicted was set to missing (D0/D1 prepare.py, select_events); BP and pemphigus values came pre-selected from the case
extraction, so this missingness exists only in comparators. Here, conflicting nearest-day results of comparators are replaced by
their mean (for every laboratory test, not only the five counts), so tests are missing for the same reason in all groups. Comparators
who were excluded because their only counts conflicted re-enter the cohort. Everything else repeats M19: the same data rules
(Five_Disease_ML_Comparison prepare.py), models A-D, leave-one-cluster-out, thresholds and the paired cluster x outcome stratified
bootstrap (2000 draws, seed 42), conditional on the fitted models. The ML pipeline and Model A + report year are not refitted.

Checks: the rebuild reproduces M19's input data exactly when conflicts are left missing. Outputs are aggregate only; patient-level
objects stay in local_private. Run from this folder with the project Python:  ../../../.venv/bin/bp-python m20.py
"""
import sys, json, pickle, hashlib, collections, time
from pathlib import Path
import numpy as np, pandas as pd, joblib

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; WS = ROOT.parent
sys.path.insert(0, str(WS/'BP_M19_LOCO_SimpleLR_20261214/source'))
import m19
from threadpoolctl import threadpool_limits

D01 = WS/'ccfa-workfiles/checks/five-disease-d0-d1'
CMP = ('Eczema', 'Urticaria', 'Prurigo')
FITTED = m19.FITTED; CLUSTERS = m19.CLUSTERS; PAIRS = m19.PAIRS; TRAD = m19.TRAD; GROUPS = m19.GROUPS
CONTRASTS = [('C', 'A'), ('D', 'A'), ('B', 'A'), ('C', 'B'), ('C', 'Age'), ('D', 'C')]


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def conflicts(x, keys, features):
    """Nearest-day conflicts of comparator results, with the mean of the nearest-day values (same rule as select_events)."""
    by = collections.defaultdict(list)
    for r in x['new_events']:
        if r['key'] in keys and r['feature'] in features and r['value'] is not None and r['day_delta'] is not None and abs(r['day_delta']) <= 14:
            by[r['key'], r['feature']].append(r)
    out = {}; unit_conflicts = 0
    for (k, f), rows in by.items():
        rank = min((abs(r['day_delta']), r['day_delta']) for r in rows)
        near = [r for r in rows if (abs(r['day_delta']), r['day_delta']) == rank]
        if len({(r['value'], r['unit']) for r in near}) == 1: continue
        if len({r['unit'] for r in near}) > 1: unit_conflicts += 1; continue  # different units cannot be averaged: left missing
        out[k, f] = (float(np.mean([float(r['value']) for r in near])), rank[1] < 0)
    return out, unit_conflicts


def build(fill):
    """Rebuilds M19's data dict (Five_Disease_ML_Comparison prepare.py), optionally filling comparator conflicts with the mean."""
    cols = ['key', 'study_id', 'group', 'age', 'sex', 'year', 'ha_primary']
    p = pd.read_csv(D01/'local_private/Cohort_Patients_PRIVATE.csv', usecols=cols, dtype={'key': str}).set_index('study_id')
    a = pd.read_csv(D01/'local_private/Closest_Matrix_PRIVATE.csv', index_col='Study_ID')
    b = pd.read_csv(D01/'local_private/Strict_Matrix_PRIVATE.csv', index_col='Study_ID')
    assert p.index.is_unique and a.index.is_unique and set(p.index) == set(a.index) == set(b.index)
    p = p.loc[a.index]; info = {}
    if fill:
        x = pickle.load(open(D01/'local_private/extracted.pkl', 'rb'))
        sid = {k: s for s, k, g in zip(p.index, p.key, p.group) if g in CMP}
        conf, info['unit_conflicts_left_missing'] = conflicts(x, set(sid), set(a.columns))
        for (k, f), (v, before) in conf.items():
            s = sid[k]; assert np.isnan(a.at[s, f]) and np.isnan(b.at[s, f])  # conflicts were missing in the main analysis
            a.at[s, f] = v
            if before: b.at[s, f] = v
        assert (b.isna() | b.eq(a)).all().all()
        info['conflicts_filled'] = len(conf); assert len(conf) > 0, 'no conflicts matched: check the patient key type'
        info['conflicts_filled_five_counts'] = sum(f in TRAD for k, f in conf)
    good = p[['age', 'sex', 'year']].notna().all(axis=1) & p.sex.isin(['F', 'M']) & a[TRAD].notna().any(axis=1)
    p = p.loc[good]; a = a.loc[good]; b = b.loc[p.index]
    dic = pd.read_csv(D01/'tables/Laboratory_Dictionary_Units.csv')
    cand = dic.loc[dic.original_candidate64, 'feature'].tolist(); assert len(cand) == 64
    X = a[cand].to_numpy(float); S = b[cand].to_numpy(float); X[X < 0] = np.nan; S[S < 0] = np.nan
    d = dict(X=X, strict_X=S, clinical=np.c_[p.age.to_numpy(float), p.sex.eq('M').to_numpy(float), p.year.to_numpy(float)],
             y=np.array([GROUPS.index(g) for g in p.group], int), ha=p.ha_primary.fillna('Unknown').to_numpy(str), features=cand,
             strict_eligible=b[TRAD].notna().any(axis=1).to_numpy(bool))
    return d, info


def prepared(raw):
    """Same as m19.load(), from a data dict instead of the saved file."""
    d = dict(raw); d['y5'] = np.asarray(d['y']); d['y'] = (d['y5'] == 0).astype(int); d['ha'] = np.asarray(d['ha'])
    d['clinical'] = np.asarray(d['clinical'], float); d['closest'] = np.asarray(d['X'], float); d['strict'] = np.asarray(d['strict_X'], float)
    d['strict_eligible'] = np.asarray(d['strict_eligible'], bool); d['age'] = d['clinical'][:, 0]
    d['eos'] = [d['features'].index(m19.EOS)]; d['trad'] = [d['features'].index(f) for f in TRAD]
    return d


def assemble(d, cells, pop, adult, pair):
    parts = [(h, cells[(pop, adult, pair, h)]) for h in CLUSTERS]
    A = dict(rows=np.concatenate([c['rows'] for h, c in parts]), y=np.concatenate([c['y'] for h, c in parts]),
             ha=np.concatenate([np.repeat(h, len(c['rows'])) for h, c in parts]))
    A['age'] = d['age'][A['rows']]
    for m in FITTED:
        A[m + '_p'] = np.concatenate([c[m]['p'] for h, c in parts]); A[m + '_pred'] = np.concatenate([c[m]['p'] >= c[m]['thr'] for h, c in parts])
    A['models'] = list(FITTED); return A


def main():
    for sub in ['tables', 'local_private']: (ROOT/sub).mkdir(parents=True, exist_ok=True)
    started = time.strftime('%Y-%m-%d %H:%M:%S')
    ref = joblib.load(m19.DATA); same, _ = build(fill=False)
    for k in ['X', 'strict_X', 'clinical']: assert np.array_equal(np.asarray(ref[k], float), same[k], equal_nan=True), k
    for k in ['y', 'ha', 'strict_eligible']: assert np.array_equal(np.asarray(ref[k]), same[k]), k
    assert list(ref['features']) == same['features']
    m19.log('rebuild without filling reproduces the M19 input data exactly')
    raw, info = build(fill=True); d = prepared(raw)
    known = d['ha'] != 'Unknown'; base_known = np.asarray(ref['ha']) != 'Unknown'
    counts = dict(**info, analysed_main={g: int(((np.asarray(ref['y']) == i) & base_known).sum()) for i, g in enumerate(GROUPS)},
                  analysed_sensitivity={g: int(((d['y5'] == i) & known).sum()) for i, g in enumerate(GROUPS)})
    m19.log(f'filled {info["conflicts_filled"]} conflicting results; analysed {sum(counts["analysed_sensitivity"].values())} patients')
    m19.CONTRASTS = CONTRASTS; cells = {}; pooled = []; diffs = []
    with threadpool_limits(limits=1):
        for pop in ['closest', 'strict']:
            for adult in [False, True]:
                for pair in m19.ROUTES:
                    for h in CLUSTERS: cells[(pop, adult, pair, h)] = m19.run_cell(d, pop, adult, pair, h)
                    m19.log(f'fitted {pop} adults_only={adult} {PAIRS[pair]}')
        m19.save_private(ROOT/'local_private/cells.joblib', cells)
        rng = np.random.default_rng(42)
        for pop in ['closest', 'strict']:
            for adult in [False, True]:
                for pair in m19.ROUTES:
                    A = assemble(d, cells, pop, adult, pair)
                    p, df = m19.compare(A, dict(population=pop, adults_only=adult, pair=PAIRS[pair]), rng); pooled += p; diffs += df
                    m19.log(f'compared {pop} adults_only={adult} {PAIRS[pair]}')
    pd.DataFrame(pooled).to_csv(ROOT/'tables/LOCO_pooled.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(diffs).to_csv(ROOT/'tables/Paired_differences.csv', index=False, encoding='utf-8-sig')
    (ROOT/'tables/Cohort_counts.json').write_text(json.dumps(counts, indent=1))
    (ROOT/'config.json').write_text(json.dumps(dict(
        experiment=ROOT.name, started=started, finished=time.strftime('%Y-%m-%d %H:%M:%S'),
        rule='comparator results conflicting on the nearest day replaced by their mean (all tests); different units left missing',
        reference_data_sha256=m19.sha_file(m19.DATA), models='M19 models A-D, unchanged', contrasts=[f'{a}-{b}' for a, b in CONTRASTS],
        bootstrap=dict(draws=2000, seed=42, strata='heldout HA x outcome'), source_sha256={q.name: sha(q) for q in HERE.glob('*.py')}), indent=1))
    m19.log('finished')


if __name__ == '__main__':
    main()
