from settings import *
import json,hashlib,time,pickle,fcntl,contextlib
import numpy as np
import pandas as pd
import joblib

def sha_file(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def json_default(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    raise TypeError(type(v).__name__)

def dump(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=json_default,allow_nan=False),encoding='utf-8')
    tmp.replace(p)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def ihash(rows):return hashlib.sha256(np.asarray(rows,dtype=np.int64).tobytes()).hexdigest()
def config_hash(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,default=json_default).encode()).hexdigest()

@contextlib.contextmanager
def lock(path):
    with Path(path).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def save_private(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    joblib.dump(obj,tmp,compress=3);tmp.chmod(0o600);tmp.replace(p)

def load_data():return joblib.load(PROJECT/'BP_Four_Pairwise_ValidationThresholds_20261202/local_private/data.joblib')

def data_fingerprint(data):
    h=hashlib.sha256()
    for key in ['X','clinical','y']:
        h.update(np.ascontiguousarray(data[key]).tobytes())
    h.update('|'.join(data['features']).encode())
    return h.hexdigest()

def assert_sources():
    for p,h in read(ROOT/'qa/source_hashes.json').items():
        if sha_file(PROJECT/p)!=h:raise RuntimeError('A preserved source changed: '+p)

def log(message):print(time.strftime('%Y-%m-%d %H:%M:%S'),message,flush=True)
