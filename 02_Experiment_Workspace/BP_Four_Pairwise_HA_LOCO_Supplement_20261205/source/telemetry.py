"""Append-only process events. No patient identifiers or raw lab values."""
from pathlib import Path
import os,json,time,traceback,resource
from contextlib import contextmanager
ROOT=Path(__file__).resolve().parents[1]
SCOPE={}
def scope(**fields):
    SCOPE.clear();SCOPE.update(fields)
def emit(event,**fields):
    z=dict(epoch=time.time(),pid=os.getpid(),event=event,**SCOPE,**fields)
    path=ROOT/'qa/events'/f'{os.getpid()}.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps(z,ensure_ascii=False,default=str,allow_nan=False)+'\n');f.flush()
@contextmanager
def stage(name,**fields):
    wall=time.perf_counter();cpu=time.process_time();token=f'{os.getpid()}-{time.time_ns()}'
    emit('stage_start',stage=name,token=token,**fields)
    try:yield
    except BaseException as e:
        emit('stage_end',stage=name,token=token,status='failed',wall_seconds=time.perf_counter()-wall,cpu_seconds=time.process_time()-cpu,error_type=type(e).__name__,error=str(e),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**fields);raise
    else:emit('stage_end',stage=name,token=token,status='complete',wall_seconds=time.perf_counter()-wall,cpu_seconds=time.process_time()-cpu,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**fields)
def call(name,fn,**fields):
    with stage(name,**fields):return fn()
