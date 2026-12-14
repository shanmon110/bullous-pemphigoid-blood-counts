from engine import *
import traceback
JOBS_SOURCE=PROJECT/'BP_Four_Pairwise_ValidationThresholds_20261202/local_private/jobs.joblib'
def name_for(pair,task,selector,clf):return f'BP_vs_{PAIRS[pair]}__{task["name"]}__{selector}__{clf}'
def tune(d,tr,selector,clf,name):
    splits=[(tr[a],tr[b]) for a,b in StratifiedKFold(3,shuffle=True,random_state=42).split(tr,d['y'][tr])]
    tel.scope(task=name,phase='inner_selector_preparation');frames=[selector_frame(d,a,selector) for a,b in splits];configs=candidate_configs(clf,selector,min(len(f['features']) for f in frames))
    dump(ROOT/'qa/configurations'/f'{name}.json',dict(train_sha=ihash(tr),candidates=configs,inner_splits=[dict(train_sha=ihash(a),validation_sha=ihash(b),train_n=len(a),validation_n=len(b)) for a,b in splits]));order=np.concatenate([b for a,b in splits]);assert len(np.unique(order))==len(tr) and set(order)==set(tr)
    path=ROOT/'cache'/f'tune_{name}.joblib';z=dict(train_sha=ihash(tr),config_sha=config_hash(configs),trials=[],best=None,probability=None)
    if path.exists():z=joblib.load(path);assert z['train_sha']==ihash(tr) and z['config_sha']==config_hash(configs)
    valid=sum(r['status']=='complete' for r in z['trials']);attempted={r['trial'] for r in z['trials']}
    for cfg in configs:
        if valid>=30:break
        if cfg['trial'] in attempted:continue
        started=time.monotonic();started_epoch=time.time();tel.scope(task=name,phase='tuning',trial=cfg['trial']);tel.emit('trial_start',config=cfg)
        try:
            pp=[];counts=[]
            for inner_fold,((a,b),f) in enumerate(zip(splits,frames),1):
                tel.scope(task=name,phase='tuning',trial=cfg['trial'],inner_fold=inner_fold)
                assert set(a).isdisjoint(b)
                bundle=fit_pipeline(d,a,cfg,f);pp.append(pipeline_predict(bundle,d,b));counts.append(len(bundle['features']))
            p=np.concatenate(pp);work=threshold(d['y'][order],p[:,1]);auc=float(roc_auc_score(d['y'][order],p[:,1]))
            row=dict(trial=cfg['trial'],config=cfg,status='complete',validation=work,AUROC=auc,mean_labs=float(np.mean(counts)),seconds=time.monotonic()-started)
            key=lambda r:(-r['validation']['balanced_accuracy'],-r['AUROC'],r['mean_labs'],r['trial'])
            if z['best'] is None or key(row)<key(z['best']):z['best']=row;z['probability']=p
            valid+=1
        except Exception as e:row=dict(trial=cfg['trial'],config=cfg,status='failed',error=str(e),traceback=traceback.format_exc())
        row.update(started_epoch=started_epoch,ended_epoch=time.time(),seconds=time.monotonic()-started,timing_coverage='trial_total_and_stage_events');tel.scope(task=name,phase='tuning',trial=cfg['trial']);tel.emit('trial_end',status=row['status'],seconds=row['seconds'],error=row.get('error'));z['trials'].append(row);save_private(path,z)
        dump(ROOT/'qa/progress'/f'{name}.json',dict(name=name,valid=valid,attempts=len(z['trials']),budget=30,last_status=row['status'],updated=time.time()))
    if valid<30 and len(configs)>=90:raise RuntimeError(f'Incomplete fair search {valid}/30: {name}')
    return z,order

def run_job(pair,task,selector,clf):
    name=name_for(pair,task,selector,clf);done=ROOT/'qa/results'/f'{name}.json'
    if done.exists():return name+' cached'
    job_started=time.time();tel.scope(task=name,phase='task');tel.emit('task_start',pair=PAIRS[pair],selector=selector,classifier=clf);d=binary_data(load_data());tr=np.asarray(task['train'],int);te=np.asarray(task['test'],int)
    assert set(d['original_y'][tr])=={0,pair} and set(tr).isdisjoint(te)
    with threadpool_limits(limits=1):
        z,order=tune(d,tr,selector,clf,name);best=z['best'];cfg=best['config'];t=best['validation']['threshold']
        tel.scope(task=name,phase='outer_refit');bundle=fit_pipeline(d,tr,cfg);bundle['threshold']=t;save_private(ROOT/'models'/f'{name}.joblib',bundle)
        save_private(ROOT/'local_private/oof'/f'{name}.joblib',dict(rows=order,y=d['y'][order],raw=z['probability']))
        result=dict(name=name,pair=PAIRS[pair],task=task['name'],selector=selector,classifier=clf,best=best,valid_configurations=sum(r['status']=='complete' for r in z['trials']),attempts=len(z['trials']),train_sha=ihash(tr),test_sha=ihash(te),train_n=len(tr),test_n=len(te),features=[d['features'][j] for j in bundle['features']],model_sha256=sha_file(ROOT/'models'/f'{name}.joblib'))
        if len(te):
            tel.scope(task=name,phase='outer_test');p=pipeline_predict(bundle,d,te);save_private(ROOT/'local_private/predictions'/f'{name}.joblib',dict(rows=te,y=d['y'][te],raw=p,threshold=t))
            result['test']=metric(d['y'][te],p,t);result['test_05']=metric(d['y'][te],p,.5)
        result['timing']=dict(segment_started_epoch=job_started,segment_ended_epoch=time.time(),segment_wall_seconds=time.time()-job_started,trial_seconds_available=sum(x.get('seconds',0) for x in z['trials']),failed_configurations=sum(x['status']=='failed' for x in z['trials']),scope='current execution segment; earlier checkpoint work recorded separately');dump(done,result);tel.scope(task=name,phase='task');tel.emit('task_end',timing=result['timing'],threshold=t,features=result['features'])
    return name+' completed'

def aggregate():
    records=[read(p) for p in (ROOT/'qa/results').glob('*.json')];folds=[];routes=[];selections=[]
    for r in records:
        if 'test' in r:folds.append(dict(pair=r['pair'],selector=r['selector'],classifier=r['classifier'],fold=r['task'],threshold=r['best']['validation']['threshold'],validation_BA=r['best']['validation']['balanced_accuracy'],labs=len(r['features']),**r['test']))
    for pair,label in PAIRS.items():
        tasks=[t for p,t in joblib.load(JOBS_SOURCE) if p==pair and t['name']!='FinalTraining']
        if all(all((ROOT/'qa/results'/f'{name_for(pair,t,s,c)}.json').exists() for s in SELECTORS for c in CLASSIFIERS) for t in tasks):
            selected=[]
            for t in tasks:
                rr=[read(ROOT/'qa/results'/f'{name_for(pair,t,s,c)}.json') for s in SELECTORS for c in CLASSIFIERS]
                win=min(rr,key=lambda r:(-r['best']['validation']['balanced_accuracy'],-r['best']['AUROC'],r['best']['mean_labs'],SELECTORS.index(r['selector']),CLASSIFIERS.index(r['classifier'])))
                selected.append(win);selections.append(dict(pair=label,fold=t['name'],selector=win['selector'],classifier=win['classifier'],validation_BA=win['best']['validation']['balanced_accuracy'],**win['test']))
            routes.append(pool_route(label,'INNER_SELECTED','INNER_SELECTED',selected))
        for s in SELECTORS:
            for c in CLASSIFIERS:
                rr=[r for r in records if r['pair']==label and r['selector']==s and r['classifier']==c and 'test' in r]
                if len(rr)==5:routes.append(pool_route(label,s,c,rr))
    pd.DataFrame(folds).to_csv(ROOT/'tables/completed_folds.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(routes).to_csv(ROOT/'tables/route_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(selections).to_csv(ROOT/'tables/inner_selected_routes.csv',index=False,encoding='utf-8-sig')
    return len(records),routes

def pool_route(label,s,c,rr):
    ps=[joblib.load(ROOT/'local_private/predictions'/f'{r["name"]}.joblib') for r in rr];rows=np.concatenate([p['rows'] for p in ps]);assert len(np.unique(rows))==len(rows)
    y=np.concatenate([p['y'] for p in ps]);p=np.concatenate([p['raw'] for p in ps]);pred=np.concatenate([z['raw'][:,1]>=z['threshold'] for z in ps]);tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    return dict(pair=label,selector=s,classifier=c,n=len(y),AUROC=float(roc_auc_score(y,p[:,1])),BP_recall=tp/(tp+fn),other_recall=tn/(tn+fp),balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,mean_labs=float(np.mean([len(r['features']) for r in rr])))
