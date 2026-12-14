import numpy as np
import warnings
from sklearn.preprocessing import SplineTransformer,StandardScaler,RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
class Preparation:
    def __init__(self,features,mode='median_standard'):
        self.features=list(features);self.mode=mode

    def fit(self,clinical,lab):
        self.age=SplineTransformer(n_knots=4,degree=3,knots='quantile',include_bias=False,extrapolation='linear')
        ages=self.age.fit_transform(clinical[:,[0]])
        self.age_scale=StandardScaler().fit(ages)
        self.year=StandardScaler().fit(clinical[:,[2]])
        if lab.shape[1]:
            if self.mode.startswith('iterative'):
                self.imputer=IterativeImputer(initial_strategy='median',max_iter=10,tol=1e-3,
                  n_nearest_features=min(10,max(1,lab.shape[1]-1)),min_value=0.,random_state=42,skip_complete=True)
            else:self.imputer=SimpleImputer(strategy='median',keep_empty_features=True)
            if self.mode!='native':
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always');z=self.imputer.fit_transform(lab)
                self.imputation_warnings=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
                self.imputation_iterations=getattr(self.imputer,'n_iter_',None)
                self.scaler=(RobustScaler() if self.mode.endswith('robust') else StandardScaler()).fit(z)
            else:
                self.imputer=None;self.scaler=None
        return self

    def transform(self,clinical,lab):
        c=np.c_[self.age_scale.transform(self.age.transform(clinical[:,[0]])),clinical[:,1],self.year.transform(clinical[:,[2]])]
        assert c.shape[1]==7
        if lab.shape[1]:
            z=lab.copy() if self.mode=='native' else self.scaler.transform(self.imputer.transform(lab))
            z=np.c_[c,z]
        else:z=c
        if self.mode=='native':assert not np.isinf(z).any()
        else:assert np.isfinite(z).all()
        return np.asarray(z,dtype=np.float64,order='C')
