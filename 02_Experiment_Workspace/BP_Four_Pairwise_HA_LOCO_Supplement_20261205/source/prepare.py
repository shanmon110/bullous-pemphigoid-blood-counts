from benchmark import *
ROUTES={1:('RFECV','DART'),2:('TreeSHAP','CatBoost'),3:('RFECV','DART'),4:('L1','XGBoost')}
def main():
 data=load_data();d=binary_data(data);ha=np.asarray(data['ha']);known=ha!='Unknown';jobs=[];counts=[];support=[]
 for pair,(selector,clf) in ROUTES.items():
  for h in CLUSTERS:
   subset=np.isin(data['y'],[0,pair]);tr=np.flatnonzero(subset&known&(ha!=h));te=np.flatnonzero(subset&(ha==h));task=dict(name='LOCO_'+h,train=tr,test=te,heldout_HA=h)
   assert set(ha[tr]).isdisjoint(ha[te]) and not np.intersect1d(tr,te).size and 'Unknown' not in ha[tr]
   jobs.append((pair,task));counts.append(dict(pair=PAIRS[pair],heldout_HA=h,train_BP=int(d['y'][tr].sum()),train_other=int((d['y'][tr]==0).sum()),test_BP=int(d['y'][te].sum()),test_other=int((d['y'][te]==0).sum())))
   for i,(a,b) in enumerate(StratifiedKFold(3,shuffle=True,random_state=42).split(tr,d['y'][tr]),1):
    a=tr[a];b=tr[b];assert set(a).isdisjoint(b) and not set(ha[a])&{h,'Unknown'}
    try:fs,audit=qualify(d,a);status='qualified';reason=''
    except ValueError as e:fs=[];status='insufficient_blood_support';reason=str(e)
    support.append(dict(pair=PAIRS[pair],heldout_HA=h,inner_fold=i,n_train=len(a),training_BP=int(d['y'][a].sum()),training_other=int((d['y'][a]==0).sum()),qualified_count=len(fs),status=status,reason=reason))
 save_private(ROOT/'local_private/jobs.joblib',jobs);pd.DataFrame(counts).to_csv(ROOT/'tables/HA_split_counts.csv',index=False,encoding='utf-8-sig');pd.DataFrame(support).to_csv(ROOT/'tables/inner_blood_support.csv',index=False,encoding='utf-8-sig')
 dump(ROOT/'config.json',dict(experiment=ROOT.name,routes=ROUTES,outer='leave one HA out, seven folds',inner='patient stratified threefold seed42 within six training HAs',Unknown_excluded=True,budget=30,max_attempts=90,no_resampling=True,missing_flags=False,workers=2,threshold='training internal YoudenJ, same tie-break rule',qualification='training actual each class >=20 measured and totalcoverage>=10%; >=5 qualified blood tests',clinical='age spline5 + sex + year mandatory',interpretation='Exploratory same-system HA holdout of previously chosen M2 routes; not new untouched external validation',parameter_spaces=parameter_spaces(),source_sha256={p.name:sha_file(p) for p in (ROOT/'source').glob('*.py')},data_sha256=sha_file(PROJECT/'BP_Four_Pairwise_ValidationThresholds_20261202/local_private/data.joblib')))
 print(pd.DataFrame(counts).to_string(index=False));print('inner support failures',sum(x['status']!='qualified' for x in support))
if __name__=='__main__':main()
