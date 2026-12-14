"""M18: M4 fixed routes + M0-LR under seven-HA leave-one-out, using pre-report (strict) laboratory values only.
Patches the copied M4 benchmark module globals, so spawned workers behave identically on import."""
import benchmark as B
from benchmark import *
import fcntl, traceback, multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

M4 = PROJECT/'BP_Four_Pairwise_HA_LOCO_Supplement_20261205'
DATA = PROJECT/'BP_Four_Pairwise_ValidationThresholds_20261202/local_private/data.joblib'
ROUTES = {1:('RFECV','DART'),2:('TreeSHAP','CatBoost'),3:('RFECV','DART'),4:('L1','XGBoost')}
B.JOBS_SOURCE = ROOT/'local_private/jobs.joblib'

def load_strict():
    d = joblib.load(DATA); d = dict(d)
    d['closest_X'] = d['X']; d['X'] = np.asarray(d['strict_X'], float)
    return d

B.load_data = load_strict

_selector_frame = B.selector_frame; _candidate_configs = B.candidate_configs; _fit_pipeline = B.fit_pipeline

def selector_frame(data, rows, selector):
    if selector == 'M0LR': return dict(features=[], names=[], audit=[], train_sha=ihash(rows), selector=selector)
    return _selector_frame(data, rows, selector)

def candidate_configs(classifier, selector, min_n):
    if selector == 'M0LR':
        return [dict(classifier='LR', selector='M0LR', params=dict(C=1., penalty='l2', class_weight=None), preprocessor='median_standard', K='full', selector_C=1., trial=0, reference=True, input_variant='M0LR')]
    return _candidate_configs(classifier, selector, min_n)

def fit_features(data, rows, cfg):
    prep = Preparation([], cfg['preprocessor']).fit(data['clinical'][rows], data['X'][rows][:, []])
    X = prep.transform(data['clinical'][rows], data['X'][rows][:, []]); m, _ = construct(cfg['classifier'], cfg['params'])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always'); m.fit(X, data['y'][rows])
    if any(issubclass(w.category, ConvergenceWarning) for w in caught): raise RuntimeError('Classifier nonconvergence')
    return dict(prep=prep, model=m, features=[], config=cfg, train_sha=ihash(rows), training_n=len(rows), warnings=[])

def fit_pipeline(data, rows, cfg, frame=None, with_model=True):
    if cfg.get('input_variant') == 'M0LR': return fit_features(data, rows, cfg)
    return _fit_pipeline(data, rows, cfg, frame, with_model)

B.selector_frame = selector_frame; B.candidate_configs = candidate_configs; B.fit_pipeline = fit_pipeline

def prepare():
    d = B.binary_data(load_strict()); ha = np.asarray(d['ha']); se = np.asarray(d['strict_eligible'], bool); known = ha != 'Unknown'
    jobs = []; counts = []; support = []
    for pair in ROUTES:
        for h in CLUSTERS:
            subset = np.isin(d['original_y'], [0, pair]) & se & known
            tr = np.flatnonzero(subset & (ha != h)); te = np.flatnonzero(subset & (ha == h))
            assert set(ha[tr]).isdisjoint(ha[te]) and 'Unknown' not in ha[tr]
            jobs.append((pair, dict(name='STRICT_LOCO_' + h, train=tr, test=te, heldout_HA=h)))
            counts.append(dict(pair=PAIRS[pair], heldout_HA=h, train_BP=int(d['y'][tr].sum()), train_other=int((d['y'][tr] == 0).sum()), test_BP=int(d['y'][te].sum()), test_other=int((d['y'][te] == 0).sum())))
            for i, (a, b) in enumerate(StratifiedKFold(3, shuffle=True, random_state=42).split(tr, d['y'][tr]), 1):
                a = tr[a]
                try: fs, _ = qualify(d, a); status = 'qualified'; reason = ''
                except ValueError as e: fs = []; status = 'insufficient_blood_support'; reason = str(e)
                support.append(dict(pair=PAIRS[pair], heldout_HA=h, inner_fold=i, n_train=len(a), training_BP=int(d['y'][a].sum()), training_other=int((d['y'][a] == 0).sum()), qualified_count=len(fs), qualified=[d['features'][j] for j in fs], status=status, reason=reason))
    save_private(B.JOBS_SOURCE, jobs)
    (ROOT/'tables').mkdir(exist_ok=True)
    pd.DataFrame(counts).to_csv(ROOT/'tables/Split_counts.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(support).to_csv(ROOT/'tables/Inner_blood_support.csv', index=False, encoding='utf-8-sig')
    return jobs, pd.DataFrame(counts), pd.DataFrame(support)

def run_one(args): return B.run_job(*args)

def main(workers=4):
    lock = open(ROOT/'run.lock', 'w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for sub in ['qa/results', 'qa/failures', 'tables', 'local_private']: (ROOT/sub).mkdir(parents=True, exist_ok=True)
    assert sha_file(DATA) == read(M4/'config.json')['data_sha256'], 'data changed'
    jobs, counts, support = prepare()
    log('split counts\n' + counts.to_string(index=False))
    log('inner folds with <5 qualified blood tests: ' + str(int((support.status != 'qualified').sum())))
    dump(ROOT/'config.json', dict(experiment=ROOT.name, data_sha256=sha_file(DATA), jobs_sha256=sha_file(B.JOBS_SOURCE), routes=ROUTES, population='strict_eligible & known HA', laboratory='strict_X (pre-report subset of closest values)', baseline='M0LR', workers=workers, source_sha256={p.name: sha_file(p) for p in (ROOT/'source').glob('*.py')}, started=time.strftime('%Y-%m-%d %H:%M:%S')))
    q = []
    for pair, task in jobs:
        s, c = ROUTES[pair]; q += [(pair, task, s, c), (pair, task, 'M0LR', 'LR')]
    q = [x for x in q if not (ROOT/'qa/results'/f'{B.name_for(*x)}.json').exists()]
    # longest (DART) first so the tail is short
    q.sort(key=lambda x: (x[3] != 'DART', x[3] == 'LR'))
    log(f'{len(q)} jobs to run'); failed = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as ex:
        fs = {ex.submit(run_one, x): B.name_for(*x) for x in q}
        for f in as_completed(fs):
            name = fs[f]
            try: log(f.result())
            except Exception as e:
                failed.append(name); dump(ROOT/'qa/failures'/f'{name}.json', dict(error=str(e), traceback=traceback.format_exc())); log(name + ' NOT ESTIMABLE/FAILED: ' + str(e))
    log(f'finished; failed or not estimable={len(failed)}')

if __name__ == '__main__':
    import sys; main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
