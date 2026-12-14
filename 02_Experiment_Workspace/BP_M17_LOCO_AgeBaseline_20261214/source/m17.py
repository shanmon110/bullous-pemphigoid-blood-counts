"""M17: age/sex/year-only baselines under the M4 seven-HA leave-one-out splits. Patches the copied M4 benchmark in place (module globals), so worker processes get the same behaviour on import."""
import benchmark as B
from benchmark import *
import fcntl, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

M4 = PROJECT/'BP_Four_Pairwise_HA_LOCO_Supplement_20261205'
B.JOBS_SOURCE = M4/'local_private/jobs.joblib'
ROUTES = {1:('RFECV','DART'),2:('TreeSHAP','CatBoost'),3:('RFECV','DART'),4:('L1','XGBoost')}
BASELINES = ('M0', 'M0LR')

_selector_frame = B.selector_frame
_candidate_configs = B.candidate_configs
_fit_pipeline = B.fit_pipeline

def selector_frame(data, rows, selector):
    if selector in BASELINES:
        return dict(features=[], names=[], audit=[], train_sha=ihash(rows), selector=selector)
    return _selector_frame(data, rows, selector)

def candidate_configs(classifier, selector, min_n):
    if selector == 'M0LR':
        return [dict(classifier='LR', selector='M0LR', params=dict(C=1., penalty='l2', class_weight=None), preprocessor='median_standard', K='full', selector_C=1., trial=0, reference=True, input_variant='M0LR')]
    if selector != 'M0':
        return _candidate_configs(classifier, selector, min_n)
    # identical generator to BP_Four_Pairwise_InputAblation_20261204/source/engine.py (M0 branch)
    cs = []; seen = set(); rng = np.random.default_rng(42); space = parameter_spaces()[classifier]
    def add(p):
        if classifier == 'LR' and p['penalty'] != 'elasticnet': p.pop('l1_ratio', None)
        key = config_hash(p)
        if key not in seen:
            seen.add(key); cs.append(dict(classifier=classifier, selector='Full', params=p, preprocessor='median_standard', K='full', selector_C=1., trial=len(cs), reference=len(cs) == 0, input_variant='M0'))
    add(defaults(classifier).copy())
    for i in range(10000):
        if len(cs) >= 90: break
        add({k: vs[int(rng.integers(len(vs)))] for k, vs in space.items()})
    return cs

def fit_features(data, rows, cfg, features):
    prep = Preparation(features, cfg['preprocessor']).fit(data['clinical'][rows], data['X'][rows][:, features])
    X = prep.transform(data['clinical'][rows], data['X'][rows][:, features]); m, balanced = construct(cfg['classifier'], cfg['params'])
    kw = {'sample_weight': compute_sample_weight('balanced', data['y'][rows])} if balanced else {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always'); tel.call('classifier_fit', lambda: m.fit(X, data['y'][rows], **kw), n_train=len(rows), input_columns=X.shape[1], classifier=cfg['classifier'])
    if any(issubclass(w.category, ConvergenceWarning) for w in caught): raise RuntimeError('Classifier nonconvergence')
    assert X.shape[1] == 7 + len(features)
    return dict(prep=prep, model=m, features=features, config=cfg, train_sha=ihash(rows), training_n=len(rows), warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in caught])

def fit_pipeline(data, rows, cfg, frame=None, with_model=True):
    if cfg.get('input_variant') in BASELINES: return fit_features(data, rows, cfg, [])
    return _fit_pipeline(data, rows, cfg, frame, with_model)

B.selector_frame = selector_frame; B.candidate_configs = candidate_configs; B.fit_pipeline = fit_pipeline

def queue():
    q = []
    for pair, task in joblib.load(B.JOBS_SOURCE):
        s, c = ROUTES[pair]
        q.append((pair, task, 'M0', c)); q.append((pair, task, 'M0LR', 'LR'))
        if pair == 4: q.append((pair, task, s, c))   # environment replication of the M4 prurigo route
    return q

def run_one(args):
    return B.run_job(*args)

def main(workers=4):
    lock = open(ROOT/'run.lock', 'w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for sub in ['qa/results', 'qa/failures', 'tables', 'local_private']: (ROOT/sub).mkdir(parents=True, exist_ok=True)
    data_path = PROJECT/'BP_Four_Pairwise_ValidationThresholds_20261202/local_private/data.joblib'
    m4cfg = read(M4/'config.json'); assert sha_file(data_path) == m4cfg['data_sha256'], 'data changed'
    dump(ROOT/'config.json', dict(experiment=ROOT.name, jobs_source=str(B.JOBS_SOURCE.relative_to(PROJECT)), jobs_sha256=sha_file(B.JOBS_SOURCE), data_sha256=sha_file(data_path), routes=ROUTES, baselines=BASELINES, workers=workers, source_sha256={p.name: sha_file(p) for p in (ROOT/'source').glob('*.py')}, started=time.strftime('%Y-%m-%d %H:%M:%S')))
    q = [x for x in queue() if not (ROOT/'qa/results'/f'{B.name_for(*x)}.json').exists()]
    log(f'{len(q)} jobs to run'); failed = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as ex:
        fs = {ex.submit(run_one, x): B.name_for(*x) for x in q}
        for f in as_completed(fs):
            name = fs[f]
            try: log(f.result())
            except Exception as e:
                failed.append(name); dump(ROOT/'qa/failures'/f'{name}.json', dict(error=str(e), traceback=traceback.format_exc())); log(name + ' FAILED ' + str(e))
    log(f'finished; failed={len(failed)}')
    if failed: raise SystemExit(1)

if __name__ == '__main__':
    import sys; main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
