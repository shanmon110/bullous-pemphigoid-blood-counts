from benchmark import *
def main():
    for p in (ROOT/'source').glob('*.py'):compile(p.read_text(),str(p),'exec')
    source=load_data();d=binary_data(source);jobs=joblib.load(JOBS_SOURCE);checks=[]
    p,t=jobs[0];tr=np.asarray(t['train']);a,b=next(StratifiedKFold(3,shuffle=True,random_state=42).split(tr,d['y'][tr]));a=tr[a];b=tr[b]
    with threadpool_limits(limits=1):
        frames={s:selector_frame(d,a,s) for s in SELECTORS}
        for c in CLASSIFIERS:
            cfg=candidate_configs(c,'Full',len(frames['Full']['features']))[0];bundle=fit_pipeline(d,a,cfg,frames['Full']);prob=pipeline_predict(bundle,d,b)
            assert bundle['model'].n_features_in_==7+len(bundle['features'])
            checks.append(dict(classifier=c,n_features=bundle['model'].n_features_in_,probability_shape=prob.shape))
        for s,f in frames.items():
            configs=candidate_configs('XGBoost',s,len(f['features']));cfg=next(c for c in configs if s!='L1' or f['supports'][str(float(c['selector_C']))]);features=support_from_frame(f,cfg);assert features and set(features)<=set(f['features'])
        for pair in PAIRS:
            outer=[tt for pp,tt in jobs if pp==pair and tt['name']!='FinalTraining'];tests=np.concatenate([tt['test'] for tt in outer]);expected=np.flatnonzero(np.isin(source['y'],[0,pair]))
            assert np.array_equal(np.sort(tests),expected)
            for tt in outer:
                assert set(tt['train']).isdisjoint(tt['test'])
                for aa,bb in StratifiedKFold(3,shuffle=True,random_state=42).split(tt['train'],d['y'][tt['train']]):
                    assert set(np.asarray(tt['train'])[aa]).isdisjoint(tt['test']) and set(np.asarray(tt['train'])[bb]).isdisjoint(tt['test'])
                    qualify(d,np.asarray(tt['train'])[aa])
    dump(ROOT/'qa/preflight.json',dict(passed=True,checks=checks,all_six_training_selectors_checked=True,all_four_pairs_all_inner_training_have_qualified_blood_features=True,outer_partitions_identical=True,explicit_missing_flags=False))
    dump(ROOT/'config.json',dict(experiment=ROOT.name,task='four_separate_binary_tasks',classifiers=CLASSIFIERS,selectors=SELECTORS,outer_folds=5,inner_folds=3,valid_configuration_budget=30,max_attempts=90,finite_spaces_exhausted=True,workers=2,threads_per_fit=1,selection='validation maximum balanced accuracy then AUROC then fewer blood features',threshold='validation maxYoudenJ; exact ties minimum recall gap then closest0.5 then lower threshold',missing_flags=False,missing_values='training fitted median or iterative imputation; native NaN candidate for compatible tree classifiers',no_resampling=True,HA_test=False,temperature_calibration=False,clinical='age spline5 plus sex plus year mandatory',qualification='within actual training subset, total coverage>=10%, each binary class>=20 observations, >=5 total distinct and >=2 per class',parameter_spaces=parameter_spaces(),preprocessors=PREPROCESSORS,selector_guide=GUIDE,data_sha256=sha_file(PROJECT/'BP_Four_Pairwise_ValidationThresholds_20261202/local_private/data.joblib'),jobs_sha256=sha_file(JOBS_SOURCE),source_sha256={p.name:sha_file(p) for p in (ROOT/'source').glob('*.py')}))
    print('preflight passed',checks,flush=True)
if __name__=='__main__':main()
