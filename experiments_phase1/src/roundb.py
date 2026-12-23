"""Round B. Uses the same base model and online generator but a separate optimizer and checkpoint namespace."""
from engine import *
from task import *
from stats_core import *
CFG=read('configs/roundB.json')
SEEDS=CFG['seeds']
def directory(env,seed):
    return Path(f'artifacts/{env}-{seed}-B')
def schedule(env,total=None,peak=None):
    n=total or CFG['steps'][env]
    peak=peak or CFG['peak'][env]
    t=np.arange(1,n+1,dtype=float)
    w=CFG['warmup']
    a=int(CFG['plateau']*n)
    assert w<a<n
    u=CFG['min_fraction']
    rates=peak*np.minimum(1,t/w)*(u+(1-u)*.5*(1+np.cos(np.pi*np.maximum(0,t-a)/(n-a))))
    assert np.allclose(rates[w-1:a],peak) and abs(rates[-1]-peak*u)<1e-12
    return rates
def make(env,seed):
    model=new(env,seed,'shift' if env=='mt' else 'single')
    if env!='mt':
        with torch.no_grad():
            model.input.weight.mul_(3.)
    return model
class BRunner(Runner):
    def __init__(self,model,micro,batch=256,graphs=True,clip=None):
        self.m=model.train()
        self.n=batch//micro
        self.micro=micro
        self.graphs=graphs
        self.pool={}
        self.clip=clip or CFG['clip']
        assert self.n*micro==batch
        self.lr=to(.0)
        group=[[],[]]
        self.names=[[],[]]
        for key,p in self.m.named_parameters():
            if not p.requires_grad:continue
            i=int(key=='pos' or key.endswith('.bias') or p.ndim<2)
            group[i].append(p)
            self.names[i].append(key)
        assert set(self.names[0]).isdisjoint(self.names[1])
        for layer in self.m.modules():
            if isinstance(layer,nn.LayerNorm):
                assert {id(p) for p in layer.parameters()}.issubset({id(p) for p in group[1]})
        assert all(n!='pos' and n.endswith('.weight') for n in self.names[0])
        self.opt=torch.optim.AdamW([dict(params=group[0],weight_decay=CFG['decay']),dict(params=group[1],weight_decay=0.)],lr=self.lr,fused=True,capturable=True,betas=tuple(CFG['betas']))
    def restore(self,s):
        self.m.load_state_dict(s['net'])
        self.opt.load_state_dict(s['optimizer'])
        for g in self.opt.param_groups:g['lr']=self.lr
        self.lr.fill_(s['lr_now'])
        torch.cuda.set_rng_state(s['cuda'])
        torch.set_rng_state(s['cpu'])
    def update(self,j,pad=None):
        self.opt.zero_grad(set_to_none=True)
        tot=0.
        for _ in range(self.n):
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                v=self.m.trainloss(self.micro,j,pad)/self.n
            v.backward()
            tot=tot+v.detach()
        norm=torch.nn.utils.clip_grad_norm_(self.m.parameters(),self.clip,foreach=True)
        self.opt.step()
        return torch.stack((tot,norm))
def get_state(r):
    return dict(net=r.m.state_dict(),optimizer=r.opt.state_dict(),lr_now=r.lr.item(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
def jseq(env,seed,n):
    js=[0,1,2,4,4]+[8]*9+[16,16] if env=='two' else [0,1,4,4,4]+[8]*9+[16,16]
    return np.random.default_rng(uid('lengths',seed)).choice(js,n)
def stats_grad(arr):
    g=arr[:,1]
    return dict(grad=float(g.mean()),p50=float(np.median(g)),p95=float(np.quantile(g,.95)),clip_frac=float((g>CFG['clip']).mean()),would_clip_1=float((g>1.).mean()),loss=float(arr[:,0].mean()))
def monitor_time():
    return time.monotonic()
def logbook(label,secs,note=''):
    with open('logs/device_time.jsonl','a',encoding='utf8') as f:
        print(json.dumps(dict(label=label,seconds=float(secs),end=time.time(),note=note),ensure_ascii=False),file=f)
def budget():
    rows=[json.loads(line) for line in Path('logs/device_time.jsonl').read_text(encoding='utf8').splitlines()] if Path('logs/device_time.jsonl').exists() else []
    return (.10+sum(r['seconds'] for r in rows)/3600,.08+sum(r['seconds'] for r in rows if 'two' in r['label'] or 'exp1' in r['label'])/3600)
def check_budget(label,elapsed=0):
    total,e1=budget()
    if total+elapsed/3600>199.75 or (('two' in label or 'exp1' in label) and e1+elapsed/3600>11.95):raise RuntimeError('budget guard')
def check_resume():
    # Replay an entire update after a fresh optimizer and a new graph. No holdout tasks are used.
    r=BRunner(make('two',853),128)
    r.init()
    for j in [1,8,4,8]:
        r.lr.fill_(.0002)
        r.step(j)
    save_at='cache/restartB.pt'
    atomicpt(save_at,get_state(r))
    r.lr.fill_(.00018)
    a=r.step(8).clone()
    after={k:v.clone() for k,v in r.m.state_dict().items()}
    rr=BRunner(make('two',853),128)
    rr.init()
    rr.restore(torch.load(save_at,map_location='cpu',weights_only=False))
    rr.lr.fill_(.00018)
    b=rr.step(8).clone()
    err=max(float((v-after[k]).abs().max()) for k,v in rr.m.state_dict().items())
    diff=float(torch.max(torch.abs(a-b)))
    print('resume max parameter difference',err,'loss/grad diff',diff,flush=True)
    save('analysis/restartB.json',dict(param_max=err,trace_max=diff,first=a.tolist(),resumed=b.tolist()))
    assert err<2e-5 and diff<2e-3
def bench(env,mb,steps=1000):
    clean()
    t=monitor_time()
    mon=Monitor()
    try:
        r=BRunner(make(env,2351),mb)
        r.init()
        r.lr.fill_(.00035)
        stats=torch.empty((steps,2),device='cuda')
        for i in range(100):r.step(8)
        sync()
        mon.guard()
        ts=[]
        for a in range(10):
            start=sync()
            for i in range(a*steps//10,(a+1)*steps//10):stats[i].copy_(r.step(8))
            ts.append((sync()-start)/(steps//10))
            mon.guard()
        arr=stats.cpu().numpy()
        assert np.isfinite(arr).all()
        o=dict(env=env,seconds=monitor_time()-t,micro=mb,steps=steps,batch=256,mean=np.mean(ts),p90=np.quantile(ts,.90),throughput=256/np.mean(ts),times=ts,wd_groups=r.names,**stats_grad(arr))
    finally:
        z=mon.done()
        logbook('benchB_'+env,monitor_time()-t)
    o.update(z)
    save(f'analysis/benchB_{env}_{mb}.json',o)
    print(env,mb,{a:round(float(o[a]),5) for a in ('mean','throughput','peak_GB','p50','p95','would_clip_1','clip_frac')},flush=True)
def calibrate(env):
    if env=='two':
        check_resume()
    for mb in ([256,128] if env=='two' else [128,256] if env=='cont' else [128]):
        try:
            p=Path(f'analysis/benchB_{env}_{mb}.json')
            if not p.exists():bench(env,mb,1000 if mb==CFG['micro'][env] else 200)
        except (torch.cuda.OutOfMemoryError,MemoryError) as e:
            print('bench downturn',mb,str(e),flush=True)
            clean()
    a=[read(p) for p in Path('analysis').glob(f'benchB_{env}_*.json')]
    assert a and min(r['peak_GB'] for r in a)<6.5
    chosen=next((r for r in a if r['micro']==CFG['micro'][env] and r['peak_GB']<5),min(a,key=lambda z:z['peak_GB']))
    proj=chosen['p90']*CFG['steps'][env]*3*1.4/3600
    assert proj< (11.4 if env=='two' else 30)
    save(f'analysis/capB_{env}.json',dict(env=env,micro=chosen['micro'],predicted_three_seeds_h=proj))
if __name__=='__main__':
    stream=start_stream()
    calibrate(sys.argv[1])
