from benchmark import *
import csv,sys,platform,psutil,importlib.metadata
from datetime import datetime
from zoneinfo import ZoneInfo

def atomic_csv(path,rows,columns):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)
    tmp.replace(path)

def refresh():
    trials=[];tasks=[]
    for path in (ROOT/'cache').glob('tune_*.joblib'):
        z=joblib.load(path);name=path.stem[5:];parts=name.split('__');rr=ROOT/'qa/results'/f'{name}.json';r=read(rr) if rr.exists() else {}
        valid=[v for v in z['trials'] if v['status']=='complete'];failed=[v for v in z['trials'] if v['status']!='complete'];best=z['best'] or {}
        tasks.append(dict(task=name,pair=parts[0].replace('BP_vs_',''),fold=parts[1],selector=parts[2],classifier=parts[3],status='complete' if r else 'in_progress_or_checkpoint',attempts=len(z['trials']),valid=len(valid),failed=len(failed),target_valid=30,recorded_trial_seconds=sum(v.get('seconds',0) for v in z['trials']),trials_missing_total_time=sum('seconds' not in v for v in z['trials']),historical_trials_without_stage_timing=sum('timing_coverage' not in v for v in z['trials']),best_parameters_json=json.dumps(best.get('config'),ensure_ascii=False),threshold=best.get('validation',{}).get('threshold'),selected_features_json=json.dumps(r.get('features'),ensure_ascii=False),current_execution_segment_seconds=r.get('timing',{}).get('segment_wall_seconds'),train_n=r.get('train_n'),test_n=r.get('test_n'),train_sha=r.get('train_sha'),test_sha=r.get('test_sha')))
        for v in z['trials']:
            trials.append(dict(task=name,trial=v['trial'],status=v['status'],configuration_json=json.dumps(v['config'],ensure_ascii=False),seconds=v.get('seconds'),timing_coverage=v.get('timing_coverage','historical_trial_total_only' if 'seconds' in v else 'not_recorded'),started_epoch=v.get('started_epoch'),ended_epoch=v.get('ended_epoch'),validation_balanced_accuracy=v.get('validation',{}).get('balanced_accuracy'),validation_BP_recall=v.get('validation',{}).get('BP_recall'),validation_other_recall=v.get('validation',{}).get('other_recall'),threshold=v.get('validation',{}).get('threshold'),validation_AUROC=v.get('AUROC'),mean_labs=v.get('mean_labs'),error=v.get('error')))
    tc=['task','pair','fold','selector','classifier','status','attempts','valid','failed','target_valid','recorded_trial_seconds','trials_missing_total_time','historical_trials_without_stage_timing','best_parameters_json','threshold','selected_features_json','current_execution_segment_seconds','train_n','test_n','train_sha','test_sha']
    vc=['task','trial','status','configuration_json','seconds','timing_coverage','started_epoch','ended_epoch','validation_balanced_accuracy','validation_BP_recall','validation_other_recall','threshold','validation_AUROC','mean_labs','error']
    atomic_csv(ROOT/'tables/run_task_records.csv',tasks,tc);atomic_csv(ROOT/'tables/run_configuration_records.csv',trials,vc)
    events=[];starts={};ends=set()
    for path in (ROOT/'qa/events').glob('*.jsonl'):
        for line in path.read_text().splitlines():
            try:e=json.loads(line)
            except json.JSONDecodeError:continue
            if e['event']=='stage_start':starts[e['token']]=e
            if e['event']=='stage_end':events.append(e);ends.add(e['token'])
    for token,e in starts.items():
        if token not in ends:events.append({**e,'status':'no_end_record_yet','wall_seconds':None,'cpu_seconds':None})
    ec=['task','trial','inner_fold','phase','stage','status','epoch','pid','token','wall_seconds','cpu_seconds','peak_rss_bytes','n_train','n_predict','input_columns','blood_count','classifier','selector','cache_present_at_request','error']
    atomic_csv(ROOT/'tables/run_stage_timings.csv',events,ec)
    dump(ROOT/'qa/record_export_status.json',dict(updated_epoch=time.time(),tasks=len(tasks),attempts=len(trials),valid=sum(v['status']=='complete' for v in trials),failed=sum(v['status']!='complete' for v in trials),stage_records=len(events),note='Concurrent and nested stage durations must not be summed as elapsed wall time; raw event JSONL preserved'))
if __name__=='__main__':
    while True:
        try:refresh()
        except Exception:print(traceback.format_exc(),flush=True)
        if '--once' in sys.argv:break
        time.sleep(60)
