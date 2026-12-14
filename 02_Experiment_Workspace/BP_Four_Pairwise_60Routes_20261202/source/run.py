from benchmark import *
import psutil,threading,html
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
STOP=threading.Event();ACTIVE=[];STATUS_LOCK=threading.RLock()
def status(state='running',error=None):
    with STATUS_LOCK:return _status(state,error)
def _status(state='running',error=None):
    records=list((ROOT/'qa/results').glob('*.json'));progress=[]
    for name in ACTIVE:
        p=ROOT/'qa/progress'/f'{name}.json'
        if p.exists():progress.append(read(p))
    z=dict(state=state,pid=os.getpid(),created_at=psutil.Process().create_time(),updated=time.time(),completed=len(records),total=1440,outer_total=1200,final_training_total=240,active=ACTIVE,progress=progress,error=error)
    dump(ROOT/'qa/status.json',z)
    body='<h1>四组疾病对：6种特征策略 × 10种分类器</h1><p>四组分别训练；沿用原患者外层五折、内层三折。无显式缺失标记；训练中位数填补。内部验证最大化两病平均召回率选择配置和阈值，测试不参与选择。</p><p>每路线每折目标30个有效配置；有限空间不足30时穷尽并记录。单模型单线程，2个任务并发。全矩阵1200个外层拟合任务，另240个全开发训练任务。旧实验不修改。</p><pre>'+html.escape(json.dumps(z,ensure_ascii=False,indent=2))+'</pre><p><a href="tables/route_summary.csv">已完成五折路线的成绩CSV</a> · <a href="tables/completed_folds.csv">已完成单折成绩</a> · <a href="Protocol.md">实验方案</a></p><p>各路线测试成绩用于比较；最终路线按内部验证选定，INNER_SELECTED为完整60路线选择流程的外层成绩，避免从测试最高分直接宣称最佳。</p>'
    page='<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="10"><title>四组60路线实时进度</title><style>body{font:15px/1.7 system-ui;max-width:1100px;margin:30px auto;padding:20px}pre{white-space:pre-wrap;background:#edf3f8;padding:20px}</style>'+body
    tmp=ROOT/f'Progress.{threading.get_ident()}.tmp';tmp.write_text(page,encoding='utf-8');tmp.replace(ROOT/'Progress.html')
def heartbeat():
    while not STOP.wait(10):status()
def main():
    global ACTIVE
    guard=open(ROOT/'qa/run.lock','a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg=read(ROOT/'config.json');assert read(ROOT/'qa/preflight.json')['passed']
    for f,h in cfg['source_sha256'].items():assert sha_file(ROOT/'source'/f)==h
    assert sha_file(JOBS_SOURCE)==cfg['jobs_sha256']
    assert sha_file(PROJECT/'BP_Four_Pairwise_ValidationThresholds_20261202/local_private/data.joblib')==cfg['data_sha256']
    jobs=joblib.load(JOBS_SOURCE)
    # Finish all five test folds of a route before moving across routes; final fits last.
    queue=[(p,t,s,c) for final in [False,True] for s in SELECTORS for c in CLASSIFIERS for p in PAIRS for pp,t in jobs if pp==p and (t['name']=='FinalTraining')==final]
    assert len(queue)==1440
    threading.Thread(target=heartbeat,daemon=True).start();failed=[]
    try:
        with ProcessPoolExecutor(max_workers=2) as pool:
            it=iter(queue);fs={}
            def fill():
                while len(fs)<2:
                    try:p,t,s,c=next(it)
                    except StopIteration:return
                    fs[pool.submit(run_job,p,t,s,c)]=name_for(p,t,s,c)
            fill()
            while fs:
                ACTIVE=list(fs.values());status();done,_=wait(fs,timeout=10,return_when=FIRST_COMPLETED)
                for f in done:
                    name=fs.pop(f)
                    try:print(f.result(),flush=True)
                    except Exception as e:
                        failed.append(name);dump(ROOT/'qa/failures'/f'{name}.json',dict(error=str(e),traceback=traceback.format_exc()));print(name+' FAILED '+str(e),flush=True)
                    aggregate()
                fill()
        ACTIVE=[]
        if failed:raise RuntimeError(f'{len(failed)} tasks failed; checkpoints preserved')
        for pair,label in PAIRS.items():
            rr=[read(ROOT/'qa/results'/f'{name_for(pair,t,s,c)}.json') for pp,t in jobs if pp==pair and t['name']=='FinalTraining' for s in SELECTORS for c in CLASSIFIERS]
            win=min(rr,key=lambda r:(-r['best']['validation']['balanced_accuracy'],-r['best']['AUROC'],r['best']['mean_labs'],SELECTORS.index(r['selector']),CLASSIFIERS.index(r['classifier'])))
            dump(ROOT/'final'/f'BP_vs_{label}_selected_route.json',win)
        STOP.set();status('complete')
    except BaseException as e:STOP.set();status('failed',str(e));raise
if __name__=='__main__':main()
