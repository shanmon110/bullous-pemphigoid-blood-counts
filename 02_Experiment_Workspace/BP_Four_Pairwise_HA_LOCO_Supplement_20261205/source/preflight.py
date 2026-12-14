from run import *
def main():
 d=binary_data(load_data());jobs=joblib.load(JOBS_SOURCE);checks=[]
 for pair in [1,2,4]:
  p,t=next((p,t) for p,t in jobs if p==pair);s,c=ROUTES[p];tr=t['train'];a,b=next(StratifiedKFold(3,shuffle=True,random_state=42).split(tr,d['y'][tr]));a=tr[a];b=tr[b]
  with threadpool_limits(limits=1):
   frame=selector_frame(d,a,s)
   for cfg in candidate_configs(c,s,len(frame['features'])):
    try:bundle=fit_pipeline(d,a,cfg,frame);prob=pipeline_predict(bundle,d,b);break
    except ValueError as e:
     if 'selector returned no blood features' not in str(e):raise
   else:raise RuntimeError('No estimable candidate in preflight')
  assert prob.shape==(len(b),2) and np.isfinite(prob).all() and np.allclose(prob.sum(axis=1),1)
  checks.append(dict(pair=PAIRS[p],classifier=c,selector=s,n_qualified=len(frame['features']),selected=len(bundle['features']),prediction_n=len(b)))
 dump(ROOT/'qa/preflight.json',dict(status='passed',checks=checks));print(checks,flush=True)
 dashboard('预检查通过，准备启动',set())
if __name__=='__main__':main()
