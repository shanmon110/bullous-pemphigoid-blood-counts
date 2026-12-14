from pathlib import Path
import json,joblib,numpy as np,pandas as pd,hashlib
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1];P=ROOT.parent
ROUTES={'Pemphigus':('RFECV','DART'),'Eczema':('TreeSHAP','CatBoost'),'Urticaria':('RFECV','DART'),'Prurigo':('L1','XGBoost')}
def metric(z,keep):
 rows=np.concatenate([a['rows'] for a in z]);y=np.concatenate([a['y'] for a in z]);p=np.concatenate([a['raw'][:,1] for a in z]);pred=np.concatenate([a['raw'][:,1]>=a['threshold'] for a in z]);m=np.isin(rows,list(keep));rows,y,p,pred=rows[m],y[m],p[m],pred[m];assert len(rows)==len(set(rows)) and set(rows)==keep
 bp=pred[y==1].mean();other=(~pred[y==0]).mean();return dict(n=len(rows),BP_n=int(y.sum()),other_n=int((y==0).sum()),BP_recall=float(bp),other_recall=float(other),balanced_accuracy=float((bp+other)/2),AUROC=float(roc_auc_score(y,p)))
def main():
 data=joblib.load(P/'BP_Four_Pairwise_ValidationThresholds_20261202/local_private/data.joblib');results=[];checks=[]
 for i,(pair,(s,c)) in enumerate(ROUTES.items(),1):
  keep=set(np.flatnonzero(np.isin(data['y'],[0,i])&(data['ha']!='Unknown')).tolist());old=[joblib.load(P/'BP_Four_Pairwise_60Routes_20261202/local_private/predictions'/f'BP_vs_{pair}__CV5_ALL_{k}__{s}__{c}.joblib') for k in range(1,6)];new=[]
  for h in ['HKE','HKW','KCC','KEC','KWC','NTE','NTW']:
   name=f'BP_vs_{pair}__LOCO_{h}__{s}__{c}';z=joblib.load(ROOT/'local_private/predictions'/f'{name}.joblib');r=json.loads((ROOT/'qa/results'/f'{name}.json').read_text());assert r['valid_configurations']==30
   sha=hashlib.sha256((ROOT/'models'/f'{name}.joblib').read_bytes()).hexdigest();assert sha==r['model_sha256'];assert set(data['ha'][z['rows']])=={h};new.append(z);checks.append(dict(task=name,model_sha_verified=True,valid_configurations=r['valid_configurations'],attempts=r['attempts']))
  a=metric(old,keep);b=metric(new,keep);results.append(dict(pair=pair,selector=s,classifier=c,**{'M2_known_'+k:v for k,v in a.items()},**{'M4_'+k:v for k,v in b.items()},**{'delta_'+k:b[k]-a[k] for k in ['BP_recall','other_recall','balanced_accuracy','AUROC']}))
 pd.DataFrame(results).to_csv(ROOT/'tables/HA_vs_fivefold_known_patients.csv',index=False,encoding='utf-8-sig');(ROOT/'qa/completion_verification.json').write_text(json.dumps(dict(completed=28,failed=0,all_HA_test_patients_once=True,known_patient_sets_equal=True,checks=checks,note='M2 predictions restricted to known-HA test patients; M2 models still trained with original training populations including Unknown. No refit.'),indent=2));print(pd.DataFrame(results).to_string(index=False))
if __name__=='__main__':main()
