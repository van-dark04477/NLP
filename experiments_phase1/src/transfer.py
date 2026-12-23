"""Intervene only on pre-target KV. No target information is accepted by history(), fit_basis() or transplant()."""
from many import *
from task import direction,rot,angles,mean_dir,sufficient,A
from uncertainty import *
from eval_sets import seeds,common
import argparse,contextlib
ROOT=Path('analysis/e3')
J=8
def history(phi,key,j=J):
    rng=np.random.default_rng(uid('prefix',key))
    u,z,e1,e2=rng.normal(size=(4,len(phi),j,2))
    return np.concatenate((u+.5*e1,.8*rot(u,direction(phi))+.6*z+.5*e2),axis=-1)
def prefixes(n,key,donor='cont'):
    r=np.random.default_rng(uid('environments',key))
    pa,pb=angles(r,donor,n),angles(r,'cont',n)
    a=history(pa,(key,'donor'))
    b=history(pb,(key,'receiver'))
    return pa,pb,a,b
def future(pa,pb,key,m=8):
    # New coefficients, measurement noise and residual. phi changes the hidden truth only.
    rng=np.random.default_rng(uid('future',key))
    u,e,z=rng.normal(size=(3,len(pa),m,2))
    y=u+.5*e
    truth_a=.8*rot(u,direction(pa))+.6*z
    truth_b=.8*rot(u,direction(pb))+.6*z
    return y,truth_a,truth_b
def win(k):return max(k,key=lambda l:k[l])
def mask_shape(net):
    return net.depth,net.layers[0].heads,J*net.group+1
def masks(net):
    L,H,P=mask_shape(net)
    raw={}
    def put(name,layer=slice(None),head=slice(None),pos=slice(None)):
        x=np.zeros((L,H,P),bool)
        x[layer,head,pos]=True
        assert x.any() and not x.all()
        raw[name]=x
    for i in range(L):
        put(f'layer{i}',i)
        for k in range(H):put(f'head{i}.{k}',i,k)
    for w in [2,3]:
        for i in range(L-w+1):put(f'block{i}+{w}',slice(i,i+w))
    for pos in range(P):put('pos'+str(pos),pos=pos)
    for j in range(5):put(['separators','u1','u2','v1','v2'][j],pos=slice(j,P-1,5))
    put('end',pos=P-1)
    put('tail_task',pos=slice(P-6,P))
    put('every_v',pos=[i for i in range(P-1) if i%5 in [3,4]])
    put('every_u',pos=[i for i in range(P-1) if i%5 in [1,2]])
    return raw
def projected(x,basis):
    return (x@basis)@basis.T
def mask_apply(kv,mask):
    # Dynamic form per pair. All key and value channels of selected heads and positions travel together.
    b=len(kv)
    if mask.ndim==3:mask=mask[None]
    count=len(mask)
    _,l,h,p=mask.shape
    return (kv.view(b,l,2,h,p,-1)*mask.reshape(count,l,1,h,p,1)).reshape(b,-1)
def matching(mask,n,rng):
    # Preserve membership counts and joint shapes, including multi-head and multi-location interventions.
    l,h,p=mask.shape
    x=mask.cpu().numpy()
    out=np.stack([x[rng.permutation(l)][:,rng.permutation(h)][:,:,rng.permutation(p)] for _ in range(n)])
    return torch.as_tensor(out,device=mask.device)
def selector(name,diff,patterns,basis,random=None,mode='direct',key=None):
    if name=='full':return diff
    if name=='none':return torch.zeros_like(diff)
    if name in ['rank2','rank4']:
        rank=int(name[-1])
        return projected(diff,(basis if mode=='direct' else random)[:,:rank])
    mask=patterns[name]
    if mode=='random':
        mask=matching(mask,len(diff),np.random.default_rng(uid('random-structure',key)))
    return mask_apply(diff,mask)
def matched_noise(amount,mask,key):
    g=torch.Generator(device=amount.device)
    g.manual_seed(uid('Gaussian-noise',key))
    z=torch.randn(amount.shape,dtype=amount.dtype,device=amount.device,generator=g)
    if mask is not None:z=mask_apply(z,mask)
    return z*(amount.norm(dim=1,keepdim=True)/z.norm(dim=1,keepdim=True).clamp_min(1e-10))
def transplant(b,delta):
    return expanded(b[1]+delta,b[0])
def rel(pred):
    return pred[:,1:]-pred[:,:1]
def mse(x):
    return x.square().mean(tuple(range(1,x.ndim)))
def wrap(yy):
    return np.concatenate([np.zeros_like(yy[:,:1]),yy],1)
def orth(a):
    q=np.linalg.qr(a.astype(np.float64),mode='reduced')[0].astype(np.float32)
    assert np.max(abs(q.T@q-np.eye(q.shape[1])))<5.e-5
    return q
@torch.no_grad()
def fit_basis(m,folder,fit=1024):
    p=folder/'basis.npz'
    if p.exists():return np.load(p)
    # Fit using only histories and environment directions. No predictions or target coefficients.
    phi=angles(np.random.default_rng(uid('angle','calfit')), 'cont',fit)
    x=np.concatenate((direction(phi),direction(2*phi)),axis=1)
    x-=x.mean(0)
    x=x/x.std(0)
    h=history(phi,('calfit','basis'))
    v=0
    for start in range(0,fit,32):
        sl=slice(start,start+32)
        c=flatten(cache(m,h[sl]))
        v=v+(tensor(x[sl].T,m)@c).cpu().numpy().astype(float)
    v=v.T/fit
    g=np.random.default_rng(uid('random-basis'))
    sub=orth(v)
    random=orth(g.normal(size=sub.shape))
    atomic_npz(p,sub=sub,random=random,singular=np.linalg.svd(v,compute_uv=False),n=fit)
    return np.load(p)
def as_masks(net,raw):return {k:torch.as_tensor(v,device=net.input.weight.device) for k,v in raw.items()}
def build_extra(raw,prev):
    top=sorted([name for name in prev if name.startswith('head')],key=prev.get,reverse=True)
    layer=int(win({k:v for k,v in prev.items() if k.startswith('layer')})[5:])
    extra={f'top{num}':np.any([raw[k] for k in top[:num]],axis=0) for num in [2,4,8]}
    for i in range(raw['end'].shape[-1]):
        extra[f'cell{layer}.{i}']=raw[f'layer{layer}']&raw[f'pos{i}']
    return extra
@torch.no_grad()
def calibrate(m,folder,seed,n=160):
    start=time.perf_counter()
    folder.mkdir(parents=True,exist_ok=True)
    basis_data=fit_basis(m,folder)
    basis=tensor(basis_data['sub'],m)
    raw=masks(m)
    pa,pb,ha,hb=prefixes(n,'cal_intervention')
    def score(names,which):
        patterns=as_masks(m,names)
        candidates=list(names)+(['rank2','rank4'] if which==0 else [])
        scores=[]
        for i in range(0,n,32):
            f=folder/f'cal{which}_{i:03d}.npz'
            if not f.exists():
                sl=slice(i,i+32)
                a=cache(m,ha[sl])
                bc=cache(m,hb[sl])
                b=bc,flatten(bc)
                diff=flatten(a)-b[1]
                # Any labels used here are independent calibration labels, never supplied to a prefix computation.
                y,_,_=future(pa[sl],pb[sl],('cal_intervention',i),4)
                labels=wrap(y)
                fa=rel(suffix(m,a,labels))
                initial=mse(rel(suffix(m,bc,labels))-fa)
                out=[]
                for name in candidates:
                    change=selector(name,diff,patterns,basis)
                    patched=transplant(b,change)
                    dist=mse(rel(suffix(m,patched,labels))-fa)
                    out.append(initial-dist)
                atomic_npz(f,score=torch.stack(out,1).cpu().numpy(),names=candidates,initial=initial.cpu().numpy())
            zz=np.load(f)
            assert list(zz['names'])==candidates
            scores.append(zz['score'])
        vals=np.concatenate(scores,axis=0).mean(0)
        return dict(zip(candidates,map(float,vals)))
    stage1=score(raw,0)
    ex=build_extra(raw,stage1)
    all_scores={**stage1,**score(ex,1)}
    raw.update(ex)
    selected=win(all_scores)
    alone=['head','layer','pos','cell','block','top']
    selected_by={group:win({a:w for a,w in all_scores.items() if a.startswith(group)}) for group in alone}
    group={'selected':selected,**selected_by,'end':'end','separators':'separators','last_coord':'v2','rank2':'rank2','rank4':'rank4','all_hidden':'every_v','all_visible':'every_u'}
    result=dict(seed=seed,selected=selected,selected_by=group,calibration_n=n,calibration_scores=all_scores,
                support={k:float(mask.mean()) for k,mask in raw.items()},seconds=time.perf_counter()-start,
                basis_singular=basis_data['singular'],fit_n=1024,layer_convention='zero-based',
                sim=repeat_test(m,'caltarget'))
    atomic_npz(folder/'patterns.npz',**raw)
    save(folder/'location.json',result)
    print('selected',seed,selected,round(all_scores[selected],4),group,'seconds',result['seconds'],flush=True)
    return result
def cal_one(seed,source):
    sha=hashlib.sha256(Path(source).read_bytes()).hexdigest()
    folder=ROOT/f'cal-{seed}-{sha[:12]}'
    if not (folder/'location.json').exists():
        m=net.loadnet(source)
        calibrate(m,folder,seed)
    return dict(folder=str(folder),sha=sha,source=str(source),result=read(folder/'location.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--source',required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',default=4,type=int)
    opt=p.parse_args()
    compute(opt.device,opt.threads)
    cal_one(opt.seed,opt.source)
