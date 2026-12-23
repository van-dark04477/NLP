"""Bootstrap on independent outer clusters. Re-use a common resample across columns and paired conditions."""
from stats_core import *
def batched(x,seed=0,B=5000,family=1,retain=False):
    x=np.asarray(x,dtype='float64')
    if x.ndim==1:x=x[:,None]
    assert x.ndim==2 and np.isfinite(x).all()
    n,k=x.shape
    rng=np.random.default_rng(uid('resample',n,seed))
    ys=[]
    # Equivalent to resampling cluster indices with replacement.
    block=min(192,max(4,1000000//n))
    for start in range(0,B,block):
        size=min(block,B-start)
        ix=rng.integers(0,n,size=(size,n))
        ix+=n*np.arange(size)[:,None]
        w=np.bincount(ix.ravel(),minlength=n*size).reshape(size,n)
        ys.append(w@x/n)
    yy=np.concatenate(ys)
    p=.025/family
    if retain:return yy
    return np.concatenate((x.mean(0)[:,None],np.quantile(yy,[p,1-p],axis=0).T),axis=1).tolist()
def summarise(d,seed=0,family=1):
    return dict(zip(d,batched(np.column_stack(list(d.values())),seed=seed,family=family)))
def atomic_npz(path,**kwargs):
    p=Path(path)
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.partial.npz')
    np.savez_compressed(t,**kwargs)
    os.replace(t,p)
def boot_ratio(num,den,seed=0):
    xx=np.column_stack((num,den))
    b=batched(xx,seed=seed,retain=True)
    return [float(np.mean(num)/np.mean(den))]+interval(b[:,0]/b[:,1])
def time_sum(label):
    r=[json.loads(x) for x in Path('logs/device_time.jsonl').read_text(encoding='utf8').splitlines()]
    return sum(q['seconds'] for q in r if label in q['label'])
def compile_table(path,records):
    import csv
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix('.partial')
    with temp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    os.replace(temp,path)
