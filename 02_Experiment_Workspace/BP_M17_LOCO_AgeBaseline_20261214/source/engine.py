import telemetry as tel
from common import *

import warnings

from functools import lru_cache

from sklearn.preprocessing import SplineTransformer,StandardScaler,RobustScaler

from sklearn.impute import SimpleImputer

from sklearn.experimental import enable_iterative_imputer

from sklearn.impute import IterativeImputer

from sklearn.linear_model import LogisticRegression

from sklearn.multiclass import OneVsRestClassifier

from sklearn.ensemble import RandomForestClassifier,AdaBoostClassifier

from sklearn.tree import DecisionTreeClassifier

from sklearn.svm import SVC

from sklearn.neighbors import KNeighborsClassifier

from sklearn.naive_bayes import GaussianNB

from sklearn.utils.class_weight import compute_sample_weight

from sklearn.exceptions import ConvergenceWarning

from sklearn.metrics import average_precision_score,roc_auc_score,log_loss,confusion_matrix,mutual_info_score

from xgboost import XGBClassifier,DMatrix

from lightgbm import LGBMClassifier

from catboost import CatBoostClassifier

from scipy.special import softmax

from scipy.optimize import minimize_scalar

from preparation import Preparation

def deletion_order(names,importance,rejected=None):
    order=sorted(range(len(names)),key=lambda j:(float(importance[j]),names[j]))
    if rejected is None:return order
    low=set(order[:len(order)//2]);a=[j for j in order if j in low and rejected[j]]
    return a+[j for j in order if j not in set(a)]

def mrmr(X,y,names):
    bins=[]
    for j in range(len(names)):
        cuts=np.unique(np.quantile(X[:,j],[.2,.4,.6,.8]));bins.append(np.searchsorted(cuts,X[:,j],side='right'))
    relevance=np.array([mutual_info_score(v,y) for v in bins]);n=len(names);redundancy=np.zeros((n,n))
    for i in range(n):
        for j in range(i):redundancy[i,j]=redundancy[j,i]=mutual_info_score(bins[i],bins[j])
    selected=[]
    while len(selected)<n:
        red=redundancy[:,selected].mean(axis=1) if selected else np.zeros(n)
        remaining=[j for j in range(n) if j not in selected]
        selected.append(min(remaining,key=lambda j:(-(relevance[j]-red[j]),names[j])))
    return selected

def support_from_frame(frame,cfg):
    n=len(frame['features'])
    if frame['selector']=='Full':s=list(range(n))
    elif frame['selector']=='L1':s=frame['supports'][str(float(cfg['selector_C']))]
    else:
        k=n if cfg['K']=='full' else min(n,int(cfg['K']))
        s=frame['rank'][:k]
    if not s:raise ValueError('not_estimable: selector returned no blood features')
    return sorted(frame['features'][j] for j in s)

def construct(name,params):
    p=params.copy();balanced=p.pop('balanced',False)
    if name=='LR':
        if p['penalty']!='elasticnet':p.pop('l1_ratio',None)
        p['solver']='saga' if p['penalty'] in ['l1','elasticnet'] else 'lbfgs'
        m=LogisticRegression(**p,random_state=42,max_iter=10000,tol=1e-4)
    elif name=='RF':m=RandomForestClassifier(**p,random_state=42,n_jobs=1)
    elif name=='SVM':m=SVC(**p,probability=True,random_state=42,cache_size=256)
    elif name=='KNN':m=KNeighborsClassifier(**p,n_jobs=1)
    elif name=='GNB':m=GaussianNB(**p)
    elif name in ['XGBoost','DART']:
        m=XGBClassifier(**{**GUIDE,**p,'booster':'dart' if name=='DART' else 'gbtree'})
    elif name=='LightGBM':
        m=LGBMClassifier(**p,objective='binary',random_state=42,n_jobs=1,
                        deterministic=True,force_col_wise=True,verbosity=-1)
    elif name=='CatBoost':
        if p.get('auto_class_weights') is None:p.pop('auto_class_weights',None)
        m=CatBoostClassifier(**p,loss_function='Logloss',random_seed=42,thread_count=1,
                             verbose=False,allow_writing_files=False,task_type='CPU')
    elif name=='AdaBoost':
        depth=p.pop('max_depth');m=AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=depth,random_state=42),random_state=42,**p)
    else:raise ValueError(name)
    return m,balanced

def fit_pipeline(data,rows,cfg,frame=None,with_model=True):
    frame=frame or selector_frame(data,rows,cfg['selector'])
    assert frame['train_sha']==ihash(rows)
    features=support_from_frame(frame,cfg)
    prep=tel.call('preprocessing_fit',lambda:Preparation(features,cfg['preprocessor']).fit(data['clinical'][rows],data['X'][rows][:,features]),n_train=len(rows),blood_count=len(features),preprocessor=cfg['preprocessor'])
    X=prep.transform(data['clinical'][rows],data['X'][rows][:,features]);model,balanced=construct(cfg['classifier'],cfg['params'])
    kwargs={'sample_weight':compute_sample_weight('balanced',data['y'][rows])} if balanced else {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');tel.call('classifier_fit',lambda:model.fit(X,data['y'][rows],**kwargs),n_train=len(rows),input_columns=X.shape[1],classifier=cfg['classifier'])
    convergence=[str(w.message) for w in caught if issubclass(w.category,ConvergenceWarning)]
    if convergence:raise RuntimeError('Classifier nonconvergence: '+convergence[0])
    if isinstance(model,SVC) and model.fit_status_!=0:raise RuntimeError('SVM nonconvergence')
    return dict(prep=prep,model=model,features=features,config=cfg,train_sha=ihash(rows),training_n=len(rows),
                selector_frame=frame,warnings=[dict(category=w.category.__name__,message=str(w.message)) for w in caught])

def pipeline_predict(bundle,data,rows):
    f=bundle['features'];X=bundle['prep'].transform(data['clinical'][rows],data['X'][rows][:,f])
    return predict(bundle['model'],X)

def candidate_configs(classifier,selector,min_n):
    """30 unique full configurations, including controlled fixed-guide K/C sweeps."""
    kgrid=['full']+list(range(5,min_n+1,5));kgrid=list(dict.fromkeys(kgrid))
    configs=[];seen=set();d=defaults(classifier)
    def add(params,prep,k='full',C=1.,reference=False):
        cfg=dict(classifier=classifier,selector=selector,params=params,preprocessor=prep,K=k,selector_C=float(C))
        h=config_hash(cfg)
        if h not in seen:
            seen.add(h);configs.append({**cfg,'reference':reference,'trial':len(configs)})
    controls=[.01,.1,1.] if selector=='L1' else ([None] if selector=='Full' else kgrid)
    for v in controls:
        add(d.copy(),'median_standard',k='full' if selector=='L1' else ('full' if v is None else v),C=v if selector=='L1' else 1.,reference=True)
    seed=int(hashlib.sha256((classifier+'|'+selector+'|42').encode()).hexdigest()[:8],16)
    rng=np.random.default_rng(seed);space=parameter_spaces()[classifier]
    preps=PREPROCESSORS if classifier in ['XGBoost','DART','LightGBM','CatBoost'] else PREPROCESSORS[:-1]
    for iteration in range(10000):
        if len(configs)>=90:break
        p={k:values[int(rng.integers(len(values)))] for k,values in space.items()}
        if classifier=='LR' and p['penalty']!='elasticnet':p.pop('l1_ratio',None)
        prep=preps[iteration%len(preps)]
        k=kgrid[int(rng.integers(len(kgrid)))] if selector not in ['Full','L1'] else 'full'
        add(p,prep,k,C=[.01,.1,1.][iteration%3] if selector=='L1' else 1.)
    assert len(configs)<=90 and configs
    return configs

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve,balanced_accuracy_score
from threadpoolctl import threadpool_limits
PAIRS={1:'Pemphigus',2:'Eczema',3:'Urticaria',4:'Prurigo'}
def binary_data(data):
    z=data.copy();z['original_y']=data['y'];z['y']=(data['y']==0).astype(int);return z

def qualify(data,rows):
    x=data['X'][rows];y=data['y'][rows];out=[];audit=[]
    for j,f in enumerate(data['features']):
        v=x[:,j];a=v[np.isfinite(v)];ns=[int(np.isfinite(v[y==k]).sum()) for k in range(2)]
        ok=len(a)>=.1*len(rows) and min(ns)>=20 and len(np.unique(a))>=5
        ok=bool(ok and all(len(np.unique(v[(y==k)&np.isfinite(v)]))>=2 for k in range(2)) and np.std(a)>0)
        if ok:out.append(j)
        audit.append(dict(feature=f,eligible=ok,training_by_class=ns))
    if len(out)<5:raise ValueError('Fewer than five qualified blood features')
    return out,audit

def l1_model(X,y,C=1.):
    m=LogisticRegression(C=C,penalty='l1',solver='liblinear',random_state=42,max_iter=5000,tol=1e-4).fit(X,y)
    if m.n_iter_[0]>=m.max_iter:raise RuntimeError('L1 nonconvergence')
    return m,m.coef_

def group_columns(support,n):return list(range(7))+[7+j for j in sorted(support)]

def recursive_path(X,y,names,fusion=False):
    support=list(range(len(names)));removed=[];states=[]
    while len(support)>5:
        xx=X[:,group_columns(support,len(names))];m=XGBClassifier(**GUIDE).fit(xx,y);imp=m.feature_importances_[7:]**2
        reject=None
        if fusion:
            _,coef=l1_model(xx,y);reject=np.all(coef[:,7:]==0,axis=0)
        order=deletion_order([names[j] for j in support],imp,reject);delete=order[:min(5,len(support)-5)]
        states.append(dict(n=len(support),removed=[names[support[j]] for j in delete]))
        removed.extend(support[j] for j in delete);ds=set(delete);support=[g for j,g in enumerate(support) if j not in ds]
    return sorted(support,key=lambda j:names[j])+list(reversed(removed)),states

def selector_frame(data,rows,selector):
    key=config_hash(dict(rows=ihash(rows),selector=selector,rule='binary-values-only-v1'))
    path=ROOT/'cache'/f'selector_{key}.joblib'
    with lock(path.with_suffix('.lock')):
        if path.exists():return joblib.load(path)
        features,audit=qualify(data,rows);names=[data['features'][j] for j in features];prep=Preparation(features).fit(data['clinical'][rows],data['X'][rows][:,features])
        X=prep.transform(data['clinical'][rows],data['X'][rows][:,features]);y=data['y'][rows]
        assert X.shape[1]==7+len(features)
        f=dict(features=features,names=names,audit=audit,train_sha=ihash(rows),selector=selector)
        if selector=='L1':
            f['supports']={}
            for C in [.01,.1,1.]:
                _,coef=l1_model(X,y,C);f['supports'][str(C)]=np.flatnonzero(np.any(coef[:,7:]!=0,axis=0)).tolist()
        elif selector=='mRMR':f['rank']=mrmr(X[:,7:],y,names)
        elif selector in ['RFECV','L1GRFECV']:f['rank'],f['states']=recursive_path(X,y,names,selector=='L1GRFECV')
        elif selector=='TreeSHAP':
            m=XGBClassifier(**GUIDE).fit(X,y);z=m.get_booster().predict(DMatrix(X),pred_contribs=True,iteration_range=(0,300))
            assert z.shape==(len(rows),X.shape[1]+1)
            imp=np.abs(z[:,:-1].astype(float)).mean(axis=0)[7:];f['rank']=sorted(range(len(features)),key=lambda j:(-imp[j],names[j]))
        else:f['rank']=list(range(len(features)))
        save_private(path,f);return f

def predict(model,X):
    if isinstance(model,XGBClassifier):p=model.predict_proba(X,iteration_range=(0,model.get_booster().num_boosted_rounds()))
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='X does not have valid feature names');p=model.predict_proba(X)
    p=np.asarray(p,float);assert np.array_equal(model.classes_,[0,1]) and p.shape==(len(X),2) and np.isfinite(p).all()
    return p/p.sum(axis=1,keepdims=True)

def threshold(y,score):
    fp,tp,t=roc_curve(y,score,drop_intermediate=False);t=np.where(np.isfinite(t),t,np.nextafter(score.max(),np.inf));sp=1-fp
    bp=(score[y==1]>=.5).mean();other=(score[y==0]<.5).mean();t=np.r_[t,.5];tp=np.r_[tp,bp];sp=np.r_[sp,other];ba=(tp+sp)/2
    ix=min(np.flatnonzero(np.isclose(ba,ba.max(),rtol=0,atol=1e-12)),key=lambda i:(abs(tp[i]-sp[i]),abs(t[i]-.5),t[i]))
    return dict(threshold=float(t[ix]),balanced_accuracy=float(ba[ix]),BP_recall=float(tp[ix]),other_recall=float(sp[ix]))

def metric(y,p,t=.5):
    pred=p[:,1]>=t;cm=confusion_matrix(y,pred,labels=[0,1]);tn,fp,fn,tp=map(int,cm.ravel())
    return dict(AUROC=float(roc_auc_score(y,p[:,1])),BP_AP=float(average_precision_score(y,p[:,1])),other_AP=float(average_precision_score(y==0,p[:,0])),BP_recall=tp/(tp+fn),other_recall=tn/(tn+fp),balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,accuracy=float((pred==y).mean()),confusion=cm.tolist())

# Timed wrappers preserve the original computation and cache keys.
_original_selector_frame=selector_frame
def selector_frame(data,rows,selector):
    key=config_hash(dict(rows=ihash(rows),selector=selector,rule='binary-values-only-v1'))
    cache_path=ROOT/'cache'/f'selector_{key}.joblib';hit=cache_path.exists()
    f=tel.call('selector_frame',lambda:_original_selector_frame(data,rows,selector),selector=selector,train_sha=ihash(rows),n_train=len(rows),cache_present_at_request=hit)
    tel.emit('selector_details',selector=selector,train_sha=ihash(rows),qualified_count=len(f['features']),qualified_features=f['names'],audit=f['audit'],cache_present_at_request=hit)
    return f
_original_recursive_path=recursive_path
def recursive_path(X,y,names,fusion=False):
    result=tel.call('recursive_selection_path',lambda:_original_recursive_path(X,y,names,fusion),fusion=fusion,input_blood_count=len(names))
    tel.emit('recursive_selection_states',fusion=fusion,states=result[1]);return result
_original_pipeline_predict=pipeline_predict
def pipeline_predict(bundle,data,rows):
    return tel.call('prediction',lambda:_original_pipeline_predict(bundle,data,rows),n_predict=len(rows),classifier=bundle['config']['classifier'])
_original_fit_pipeline=fit_pipeline
def fit_pipeline(data,rows,cfg,frame=None,with_model=True):
    bundle=tel.call('pipeline_fit',lambda:_original_fit_pipeline(data,rows,cfg,frame,with_model),config=cfg,train_sha=ihash(rows),n_train=len(rows))
    tel.emit('fitted_pipeline_details',features=[data['features'][j] for j in bundle['features']],input_columns=bundle['model'].n_features_in_,class_counts={'other':int((data['y'][rows]==0).sum()),'BP':int((data['y'][rows]==1).sum())},warnings=bundle['warnings'])
    return bundle
