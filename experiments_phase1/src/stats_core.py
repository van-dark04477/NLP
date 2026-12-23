"""Host-side reports and paired inference. Work from the experiments_phase1 directory."""
import os, json, hashlib, time
from pathlib import Path
import numpy as np
def uid(*args):
    return int.from_bytes(hashlib.sha256(repr(args).encode()).digest()[:4],'little')
def save(path,obj):
    p=Path(path)
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_name(p.name+'.pending')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.tolist()),encoding='utf8')
    os.replace(t,p)
def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))
def report(name,s):
    p=Path('reports')/(name+'.md')
    t=p.with_suffix('.pending')
    t.write_text(s.strip()+'\n',encoding='utf8')
    os.replace(t,p)
    print('REPORT',str(p),flush=True)
def plotter():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'figure.dpi':130,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.22,'axes.prop_cycle':matplotlib.cycler(color=['#205986','#ca602c','#00826d','#9a5689','#627089','#9f7620','#417d14'])})
    return plt
def figsave(plt,name):
    plt.tight_layout()
    plt.savefig('figures/'+name+'.png',bbox_inches='tight')
    plt.close()
def interval(values):
    return [float(v) for v in np.quantile(values,[.025,.975],axis=0)]
def fmt(a,n=4):
    return f'{a[0]:.{n}f} [{a[1]:.{n}f}, {a[2]:.{n}f}]'
def boot(a,ratio=False,B=5000):
    """Input one row per independent outer cluster. Last axis contains paired statistics."""
    x=np.asarray(a,dtype=float)
    if x.ndim==1:x=x[:,None]
    n=len(x)
    rng=np.random.default_rng(uid('cluster',n))
    samples=np.concatenate([x[rng.integers(0,n,(min(64,B-start),n))].mean(1) for start in range(0,B,64)])
    if ratio:
        samples=samples[:,0]/samples[:,1]
        return [float(x[:,0].mean()/x[:,1].mean())]+interval(samples)
    return np.vstack([x.mean(0),np.quantile(samples,[.025,.975],axis=0)]).T.tolist()
