from prepare import *
from concurrent.futures import ProcessPoolExecutor,as_completed
import threading,fcntl,html,json,os,multiprocessing

def summarize():
 folds=[];pooled=[]
 for pair,(selector,clf) in ROUTES.items():
  predictions=[]
  for p,t in joblib.load(JOBS_SOURCE):
   if p!=pair:continue
   n=name_for(p,t,selector,clf);path=ROOT/'qa/results'/f'{n}.json'
   if not path.exists():continue
   r=json.loads(path.read_text());folds.append(dict(pair=PAIRS[p],HA=t['heldout_HA'],train_n=r['train_n'],test_n=r['test_n'],blood_count=len(r['features']),threshold=r['best']['validation']['threshold'],**r['test']))
   predictions.append(joblib.load(ROOT/'local_private/predictions'/f'{n}.joblib'))
  if len(predictions)==7:
   rows=np.concatenate([x['rows'] for x in predictions]);assert len(rows)==len(np.unique(rows))
   y=np.concatenate([x['y'] for x in predictions]);raw=np.concatenate([x['raw'] for x in predictions]);pred=np.concatenate([(x['raw'][:,1]>=x['threshold']).astype(int) for x in predictions]);cm=confusion_matrix(y,pred,labels=[0,1]);other=cm[0,0]/cm[0].sum();bp=cm[1,1]/cm[1].sum()
   pooled.append(dict(pair=PAIRS[pair],n=len(y),BP_n=int(y.sum()),other_n=int((y==0).sum()),BP_recall=bp,other_recall=other,balanced_accuracy=(bp+other)/2,AUROC=roc_auc_score(y,raw[:,1]),scope='all seven heldout HAs; fold-specific training-selected thresholds'))
 if folds:pd.DataFrame(folds).to_csv(ROOT/'tables/HA_by_cluster.csv',index=False,encoding='utf-8-sig')
 if pooled:pd.DataFrame(pooled).to_csv(ROOT/'tables/HA_summary.csv',index=False,encoding='utf-8-sig')
 return folds,pooled

def dashboard(state,active):
 results=list((ROOT/'qa/results').glob('*.json'));errors=list((ROOT/'qa/failures').glob('*.json'));done=len(results);failed=len(errors)
 lines=[]
 for pair,task in joblib.load(JOBS_SOURCE):
  s,c=ROUTES[pair];name=name_for(pair,task,s,c);rpath=ROOT/'qa/results'/f'{name}.json';pp=ROOT/'qa/progress'/f'{name}.json'
  info='等待';metrics=''
  if rpath.exists():
   r=json.loads(rpath.read_text());m=r['test'];info='完成';cm=m['confusion'];metrics=f"BP召回 {m['BP_recall']:.1%}（{cm[1][1]}/{sum(cm[1])}）；另一病种召回 {m['other_recall']:.1%}（{cm[0][0]}/{sum(cm[0])}）；AUC {m['AUROC']:.3f}"
  elif (ROOT/'qa/failures'/f'{name}.json').exists():info='未能估计（详见失败记录）'
  elif name in active:
   info='正在进行特征筛选／训练'
   if pp.exists():p=json.loads(pp.read_text());info=f"调参：{p['valid']}/30 个有效配置（已尝试{p['attempts']}个）"
  lines.append(f'<tr><td>BP＋{PAIRS[pair]}</td><td>{task["heldout_HA"]}</td><td>{s}＋{c}</td><td>{info}</td><td>{metrics}</td></tr>')
 page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="refresh" content="10"><title>HA补充验证进度</title><style>body{{font:16px system-ui;margin:35px;color:#243448}}table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ddd;padding:12px;text-align:left}}progress{{width:100%;height:25px}}h1{{font-size:27px}}</style><h1>四个疾病对：七轮HA留出补充验证</h1><h2>已完成 {done}/28，未能完成 {failed}，剩余 {28-done-failed}</h2><progress value="{done+failed}" max="28"></progress><p>状态：{state}。页面每10秒刷新。更新时间：{time.strftime('%Y-%m-%d %H:%M:%S')}</p><p>每轮仅用其他六个HA进行三折内部调参、特征选择及阈值选择；Unknown排除。痒疹单HA样本较少，结果仅作探索性补充。此为同一医疗系统内HA验证，并非新的独立外部队列。</p><table><tr><th>疾病对</th><th>留出HA</th><th>固定路线</th><th>进度</th><th>留出结果</th></tr>{''.join(lines)}</table><p>完整配置、划分、候选参数和耗时记录保存在本实验目录；原实验保持不变。</p></html>'''
 tmp=ROOT/'Dashboard.tmp.html';tmp.write_text(page);tmp.replace(ROOT/'Dashboard.html')
 dump(ROOT/'status.json',dict(state=state,completed=done,failed=failed,total=28,active=list(active),updated=time.time(),pid=os.getpid()))

def main():
 lock=open(ROOT/'run.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 (ROOT/'qa/failures').mkdir(exist_ok=True);active=set();guard=threading.Lock();stop=threading.Event()
 def pulse():
  while not stop.is_set():
   with guard:dashboard('后台运行中',active)
   stop.wait(10)
 threading.Thread(target=pulse,daemon=True).start()
 try:
  with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context("spawn")) as ex:
   futures={}
   for pair,task in joblib.load(JOBS_SOURCE):
    s,c=ROUTES[pair];name=name_for(pair,task,s,c)
    if (ROOT/'qa/results'/f'{name}.json').exists():continue
    futures[ex.submit(run_job,pair,task,s,c)]=name
   # Only the first two outstanding submissions are executing; queued tasks stay pending.
   while futures:
    with guard:
     active.clear();active.update(list(futures.values())[:2])
    f=next(as_completed(futures));name=futures.pop(f)
    try:print(f.result(),flush=True)
    except Exception as e:dump(ROOT/'qa/failures'/f'{name}.json',dict(error=str(e),traceback=traceback.format_exc(),time=time.time()));print(name+' FAILED '+str(e),flush=True)
    summarize()
    from export_run_records import refresh
    refresh()
 finally:
  stop.set()
  with guard:dashboard('已结束；请查看完成和失败数',set())
  summarize()
  from intervals import main as intervals_main
  intervals_main()
  from export_run_records import refresh
  refresh()
if __name__=='__main__':main()
