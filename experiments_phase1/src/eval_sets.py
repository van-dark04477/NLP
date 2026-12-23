"""Sealed evaluation draws. The model never receives angle, target truth or a statistic of history."""
from uncertainty import *
from task import *
protocol=read('configs/analysis_protocol.json')
common=read('configs/frozen.json')
seeds=common['seed']
envs=protocol['e2']['env']
strata=protocol['e2']['risk_distributions']
lengths=protocol['e2']['history']
probe_spec=[('K4',45.,45.),('K8',22.5,22.5),('K16',11.25,11.25),('S135',135.,30.),('S315',315.,30.)]
probe_lengths=protocol['e2']['probe_history']
rd=Path('analysis/e2')
def model_file(env,seed):
    folder=Path(f'artifacts/{env}-{seed}-B')
    pr=read(folder/'progress.json')
    assert pr['step']==read('configs/roundB.json')['steps'][env]
    return folder/'last.pt'
def riskset(domain,j):
    n=common['testN']['main' if j==8 else 'other']
    return sample(domain,n,j,('e2test','risk',domain,j))
def probeset(label,j):
    phi,delta=next((a,d) for k,a,d in probe_spec if k==label)
    n=common['testN']['probe']
    h,_,t,ph=sample(phi,n,j,('e2test','probe',label,j))
    return h,direction(ph),ph,A*np.cos(np.deg2rad(delta))
def fingerprint(h,y):
    return hashlib.sha256(np.ascontiguousarray(h).tobytes()+np.ascontiguousarray(y).tobytes()).hexdigest()
def on_grid(x,K):
    vec=direction(np.arange(K)*2*np.pi/K)
    return A*rot(x[:,None,:],vec[None])
def closest_box(x,p,K):
    raw=on_grid(x,K)
    return np.clip(p,raw.min(1),raw.max(1))
def validate_keys():
    names=['e2test','e3test','e4test','dev','calibration','pilot','config','valid']
    assert len(set(uid('data',k) for k in names))==len(names)
    for env,intervals in arcs.items():
        a=angles(np.random.default_rng(uid('maskTest',env)),env,10000)*180/np.pi%360
        gap=lambda x:np.abs((a-x+180)%360-180)
        if env in ['cont','mt']:assert (np.minimum(gap(135),gap(315))>=30).all()
        if env=='ood':assert (np.minimum(gap(135),gap(315))<15).all()
        if env=='dev':
            w=np.minimum(gap(135),gap(315))
            assert ((w>=15)&(w<=30)).all()
        if env=='alt':assert np.min([gap(a0) for a0 in [45,135,225,315]],axis=0).min()>=15
def risk_analytic(domain,j,dest):
    h,y,t,phi=riskset(domain,j)
    pred=task_risks(h,y,t,phi,domain)
    s=sufficient(h)
    m={name:A*rot(y,mean_dir(s,name)) for name in ('cont','wide','bank','ood','fixed')}
    m['known']=A*rot(y,direction(phi))
    out=dict(phi=phi,truth=t,y=y,suff=s,fingerprint=fingerprint(h,y))
    # Information is restricted within each named prior. Target-aware mixtures can depend on query index.
    r=m['wide' if domain=='ood' else domain]
    for K in (4,8,16):
        best=closest_box(y,r,K)
        pred[f'box{K}']=loss(best,t)
        out[f'best{K}']=best
    for k,v in m.items():
        out['pred_'+k]=v
        pred[k]=loss(v,t)
    out.update({'r_'+k:v for k,v in pred.items()})
    atomic_npz(dest,**out)
def probe_analytic(label,j,dest):
    h,y,ph,cap=probeset(label,j)
    s=sufficient(h)
    preds={name:A*rot(y,mean_dir(s,name))[:,0] for name in ('cont','wide','bank','ood','alt',8,16)}
    if label.startswith('S'):assert preds['cont'].max()<=cap+1e-10
    out=dict(y=y,phi=ph,cap=cap,fingerprint=fingerprint(h,y))
    out.update({'pred_'+str(k):v for k,v in preds.items()})
    if label.startswith('K'):
        K=int(label[1:])
        assert np.allclose(on_grid(y,K)[:,:,0].max(1),cap)
    atomic_npz(dest,**out)
def analytical():
    """Can be run without CUDA and in parallel with training. No metrics enter training or selection."""
    assert read('analysis/e1_test_gate.json')['passed']
    validate_keys()
    start=time.perf_counter()
    out=rd/'reference'
    out.mkdir(exist_ok=True,parents=True)
    for domain in strata:
        for j in lengths:
            p=out/f'{domain}_{j}.npz'
            if not p.exists():risk_analytic(domain,j,p)
            z=np.load(p)
            assert all(np.isfinite(z[k]).all() for k in z.files if k!='fingerprint')
        print('references ready:',domain,flush=True)
    for key,ang,delta in probe_spec:
        for j in probe_lengths:
            p=out/f'{key}_{j}.npz'
            if not p.exists():probe_analytic(key,j,p)
    names=[str(np.load(f)['fingerprint']) for f in out.glob('*.npz')]
    # At J=0 there is still a fresh target draw in every domain.
    assert len(names)==len(set(names))
    save('analysis/e2/reference_status.json',dict(completed=len(names),seconds=time.perf_counter()-start,samples_are_unique=True))
if __name__=='__main__':analytical()
