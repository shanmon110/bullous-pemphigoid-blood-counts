from prepare import *
def main():
 out=[];rng=np.random.default_rng(42)
 for pair,(s,c) in ROUTES.items():
  zz=[]
  for p,t in joblib.load(JOBS_SOURCE):
   if p!=pair:continue
   path=ROOT/'local_private/predictions'/f'{name_for(p,t,s,c)}.joblib'
   if path.exists():zz.append(joblib.load(path))
  if len(zz)!=7:continue
  y=np.concatenate([z['y'] for z in zz]);p=np.concatenate([z['raw'][:,1] for z in zz]);pred=np.concatenate([z['raw'][:,1]>=z['threshold'] for z in zz]);groups=[];offset=0
  for z in zz:
   for k in [0,1]:groups.append(offset+np.flatnonzero(z['y']==k))
   offset+=len(z['y'])
  samples=[]
  for _ in range(2000):
   idx=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]);yy=y[idx];dd=pred[idx];bp=dd[yy==1].mean();other=(~dd[yy==0]).mean();samples.append([roc_auc_score(yy,p[idx]),bp,other,(bp+other)/2])
  a=np.asarray(samples)
  for j,key in enumerate(['AUROC','BP_recall','other_recall','balanced_accuracy']):
   lo,hi=np.quantile(a[:,j],[.025,.975]);out.append(dict(pair=PAIRS[pair],metric=key,lower=lo,upper=hi,method='2000 patient bootstrap stratified by heldout HA and outcome; conditional on fitted models; not new-HA uncertainty'))
 if out:pd.DataFrame(out).to_csv(ROOT/'tables/HA_pooled_intervals.csv',index=False,encoding='utf-8-sig')
original_main=main
def main():
 original_main()
 from comparison import main as comparison_main
 comparison_main()
if __name__=='__main__':main()
