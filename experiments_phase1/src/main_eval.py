"""Frozen risk, secant-operator and predeclared facet predictions. No tuning and no test-dependent checkpoint choice."""
from eval_sets import *
from many import *
from roundb import logbook,check_budget
from engine import Monitor
import argparse,sys
def frozen(env,seed):
    lock=read('analysis/freeze4.json')
    item=lock['models'][f'{env}-{seed}']
    p=Path(item['path'])
    assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']
    return p
def direct(m,h,y,batch=192):
    return net.predict(m,h,y,bs=batch)
def run_models(env,seed,full=True):
    d=rd/f'{env}-{seed}'
    d.mkdir(parents=True,exist_ok=True)
    model=frozen(env,seed)
    m=net.loadnet(model)
    is_main=env in ('cont','bank')
    errs={}
    for domain in strata:
        for j in lengths:
            z=d/f'{domain}_{j}.npz'
            if z.exists():continue
            h,y,t,a=riskset(domain,j)
            obj=np.load(rd/'reference'/z.name)
            assert str(obj['fingerprint'])==fingerprint(h,y)
            pred=direct(m,h,y)
            assert np.isfinite(pred).all()
            extra={}
            if j in (8,16) and is_main and domain in ('cont','ood','bank'):
                # Both columns reconstructed from fixed-label central secants, no claim of linearity.
                n=1024
                v=np.array([[0.,0.],[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
                yi=np.concatenate((np.broadcast_to(v,(n,5,2)),y[:n,None,:],-y[:n,None,:]),axis=1)
                f=grid(m,h[:n],yi,batch=64)
                errs[f'{domain}_{j}']=float(np.max(np.abs(f[:,5]-pred[:n])))
                assert errs[f'{domain}_{j}']<.00015
                mat=np.stack(((f[:,1]-f[:,2])/2,(f[:,3]-f[:,4])/2),axis=1)
                extra=dict(matrix=mat,origin=f[:,0],odd_residual=(f[:,5]+f[:,6])/2-f[:,0],
                    secant_residual=f[:,5]-f[:,0]-np.einsum('ni,nio->no',y[:n],mat))
            atomic_npz(z,pred=pred,**extra)
            protect()
    for label,ang,delta in probe_spec:
        for j in probe_lengths:
            z=d/f'{label}_{j}.npz'
            if z.exists():continue
            h,y,phi,bound=probeset(label,j)
            obj=np.load(rd/'reference'/z.name)
            assert str(obj['fingerprint'])==fingerprint(h,y)
            # Signed fixed-query contrast also includes y=0 and -y to identify output offsets.
            if not m.mt:
                vals=grid(m,h,np.stack([y,np.zeros_like(y),-y],1),batch=64)[:,:,0]
            else:
                vals=np.stack([direct(m,h,a)[:,0] for a in (y,np.zeros_like(y),-y)],1)
            atomic_npz(z,pred=vals[:,0],origin=vals[:,1],negative=vals[:,2])
            protect()
    save(d/'evaluation.json',dict(model=str(model),fingerprint=hashlib.sha256(model.read_bytes()).hexdigest(),
        files=len(list(d.glob('*.npz'))),shared_prefix_checks=errs))
    print('evaluated',env,seed,flush=True)
def protect():
    if monitor is not None:
        monitor.guard()
        check_budget('eval4',time.perf_counter()-start)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--envs',nargs='+',default=envs)
    parser.add_argument('--seeds',nargs='+',type=int,default=seeds)
    arg=parser.parse_args()
    assert Path('analysis/branch.json').exists() and Path('analysis/locations.json').exists()
    compute(arg.device)
    monitor=Monitor() if net.device=='cuda' else None
    start=time.perf_counter()
    try:
        for model in arg.envs:
            for seed in arg.seeds:run_models(model,seed)
    finally:
        secs=time.perf_counter()-start
        if monitor is not None:
            save(rd/f'meter_{int(time.time())}.json',dict(seconds=secs,**monitor.done()))
            logbook('e2_inference',secs)
