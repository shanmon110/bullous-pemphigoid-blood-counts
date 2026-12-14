"""Predeclared five-class local comparison; no patient identifiers in public outputs."""
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
for var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var] = '1'
os.environ['MPLCONFIGDIR'] = str(ROOT/'cache/matplotlib')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['WANDB_MODE'] = 'disabled'
os.umask(0o077)
GROUPS = ['BP','Pemphigus','Eczema','Urticaria','Prurigo']
CLUSTERS = ['HKE','HKW','KCC','KEC','KWC','NTE','NTW']
TRAD = ['Eosinophil, absolute','WBC','Neutrophil, absolute','Lymphocyte, absolute','Platelet']
CLASSIFIERS = ['LR','RF','SVM','KNN','GNB','XGBoost','LightGBM','CatBoost','AdaBoost','DART']
SELECTORS = ['Full','L1','mRMR','RFECV','TreeSHAP','L1GRFECV']
PREPROCESSORS = ['median_standard','median_robust','iterative_standard','iterative_robust','native']
N_CLASSES = 5
SEED = 42
TRIALS = 30
WORKERS = 2
GUIDE = dict(n_estimators=300,max_depth=3,learning_rate=.05,min_child_weight=5,
             subsample=.8,colsample_bytree=.8,reg_lambda=1.,reg_alpha=0.,
             objective='multi:softprob',num_class=5,eval_metric='mlogloss',
             random_state=42,n_jobs=1,tree_method='hist',device='cpu',base_score=.5,
             verbosity=0)

def parameter_spaces():
    return {
      'LR': {'C':[.001,.01,.1,1.,10.,100.], 'penalty':['l1','l2','elasticnet'],
             'l1_ratio':[.25,.5,.75], 'class_weight':[None,'balanced']},
      'RF': {'n_estimators':[300,500], 'max_depth':[None,3,5,8,12],
             'min_samples_leaf':[1,3,5,10], 'max_features':['sqrt',.5,1.],
             'class_weight':[None,'balanced']},
      'SVM': {'C':[.01,.1,1.,10.,100.], 'gamma':['scale',.001,.01,.1],
              'class_weight':[None,'balanced']},
      'KNN': {'n_neighbors':[5,10,15,25,40,60], 'weights':['uniform','distance'], 'p':[1,2]},
      'GNB': {'var_smoothing':[1e-12,1e-11,1e-10,1e-9,1e-8,1e-7,1e-6]},
      'XGBoost': {'n_estimators':[150,300,600], 'max_depth':[2,3,5],
                   'learning_rate':[.02,.05,.1], 'min_child_weight':[1,5,10],
                   'subsample':[.7,.8,1.], 'colsample_bytree':[.7,.8,1.],
                   'reg_lambda':[1.,5.,10.], 'reg_alpha':[0.,.1,1.], 'balanced':[False,True]},
      'DART': {'n_estimators':[150,300,600], 'max_depth':[2,3,5],
                'learning_rate':[.02,.05,.1], 'min_child_weight':[1,5,10],
                'subsample':[.7,.8,1.], 'colsample_bytree':[.7,.8,1.],
                'reg_lambda':[1.,5.,10.], 'reg_alpha':[0.,.1,1.],
                'rate_drop':[.05,.1,.2], 'skip_drop':[0.,.25,.5], 'balanced':[False,True]},
      'LightGBM': {'n_estimators':[150,300,600], 'num_leaves':[7,15,31],
                    'learning_rate':[.02,.05,.1], 'min_child_samples':[10,20,40],
                    'colsample_bytree':[.7,.8,1.], 'reg_lambda':[0.,1.,5.],
                    'class_weight':[None,'balanced']},
      'CatBoost': {'iterations':[150,300,600], 'depth':[3,5,7],
                    'learning_rate':[.02,.05,.1], 'l2_leaf_reg':[1.,3.,10.],
                    'auto_class_weights':[None,'Balanced']},
      'AdaBoost': {'n_estimators':[100,300,500], 'learning_rate':[.02,.05,.1,.5,1.],
                    'max_depth':[1,2,3], 'balanced':[False,True]},
    }

def defaults(name):
    return {
      'LR':dict(C=1.,penalty='l2',class_weight=None),
      'RF':dict(n_estimators=500,max_depth=None,min_samples_leaf=1,max_features='sqrt',class_weight=None),
      'SVM':dict(C=1.,gamma='scale',class_weight=None),
      'KNN':dict(n_neighbors=15,weights='uniform',p=2),
      'GNB':dict(var_smoothing=1e-9),
      'XGBoost':{k:GUIDE[k] for k in ['n_estimators','max_depth','learning_rate','min_child_weight','subsample','colsample_bytree','reg_lambda','reg_alpha']},
      'DART':{**{k:GUIDE[k] for k in ['n_estimators','max_depth','learning_rate','min_child_weight','subsample','colsample_bytree','reg_lambda','reg_alpha']},'rate_drop':.1,'skip_drop':0.},
      'LightGBM':dict(n_estimators=300,num_leaves=15,learning_rate=.05,min_child_samples=20,colsample_bytree=1.,reg_lambda=0.,class_weight=None),
      'CatBoost':dict(iterations=300,depth=5,learning_rate=.05,l2_leaf_reg=3.,auto_class_weights=None),
      'AdaBoost':dict(n_estimators=300,learning_rate=.1,max_depth=1),
    }[name]

GUIDE.pop('num_class',None)
GUIDE.update(objective='binary:logistic',eval_metric='logloss')
WORKERS=2
