"""Shared-prefix evaluation. The suffix mask repeats the original causal experiment with no cross-task access."""
import sys,os,time
from pathlib import Path
import net
import torch
import numpy as np
from stats_core import read,save
from task import sample
def compute(place='cpu',threads=4):
    net.device=place
    torch.set_num_threads(threads if place=='cpu' else 2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
def tensor(x,model):
    return torch.as_tensor(x,device=model.input.weight.device,dtype=torch.float32)
@torch.no_grad()
def cache(m,h):
    # No task inputs after HIST_END are provided here.
    return m(m.pack(tensor(h,m)),cache=True)
def flatten(kv):
    return torch.cat([z.reshape(len(z),-1) for pair in kv for z in pair],dim=1)
def expanded(v,shape):
    vals=v.split([x[0].numel() for pair in shape for x in pair],dim=1)
    return [(vals[2*i].reshape_as(k),vals[2*i+1].reshape_as(w)) for i,(k,w) in enumerate(shape)]
@torch.no_grad()
def suffix(m,states,y):
    """Output [histories, fresh labels, queried coordinates]. Exact positional reset for each target and query."""
    assert m.k==2 and not m.mt
    b,n,k=y.shape
    y=tensor(y,m)
    offset=states[0][0].shape[2]
    t=m.tail-1
    nseq=n*k
    q=torch.arange(k,device=y.device).repeat(b*n)[:,None]
    p=m.pack(y.new_zeros((b*nseq,0,2*k)),y[:,:,None,:].expand(b,n,k,k).reshape(-1,k),q)[:,1:]
    x=m.input(p)+m.pos[offset:offset+t]
    x=x.reshape(b,nseq*t,-1)
    a=torch.arange(t*nseq,device=x.device)
    future=(a[:,None]>=a[None,:]) & (a[:,None]//t==a[None,:]//t)
    mask=torch.ones((t*nseq,offset+t*nseq),dtype=torch.bool,device=x.device)
    mask[:,offset:]=future
    first=mask.clone()
    if m.local:first[:,:offset-1]=False
    for i,layer in enumerate(m.layers):
        x,_=layer(x,first if i==0 else mask,states[i])
    return m.out(x[:,t-1::t]).reshape(b,n,k)
@torch.no_grad()
def grid(m,h,y,batch=32,chunk=24):
    blocks=[]
    for i in range(0,len(h),batch):
        kv=cache(m,h[i:i+batch])
        z=y[i:i+batch]
        blocks.append(torch.cat([suffix(m,kv,z[:,j:j+chunk]) for j in range(0,y.shape[1],chunk)],1).cpu().numpy())
    return np.concatenate(blocks).astype(float)
@torch.no_grad()
def repeat_test(m,key,b=8,j=8):
    h,y,_,_=sample('cont',b,j,('calibration','many',key))
    rng=np.random.default_rng(21)
    z=rng.normal(size=(b,7,2))
    c=cache(m,h)
    out=suffix(m,c,z)
    naive=net.predict(m,np.repeat(h,z.shape[1],axis=0),z.reshape(-1,2)).reshape(z.shape)
    err=float(np.max(np.abs(out.cpu().numpy()-naive)))
    zz=z.copy()
    zz[:,1:]+=100
    leak=float((suffix(m,c,zz)[:,0]-out[:,0]).abs().max())
    assert err<.00015 and leak<.0001,(err,leak)
    ident=flatten(c)
    assert torch.equal(ident,flatten(expanded(ident,c)))
    return dict(max_diff=err,max_cross_talk=leak)
if __name__=='__main__':
    compute(sys.argv[1] if len(sys.argv)>1 else 'cpu')
    m=net.loadnet('artifacts/cont-137/pilot.pt')
    rec={}
    for j in (0,1,4,8,16):
        rec[j]=repeat_test(m,'pilot',j=j)
    print(rec)
    save('analysis/shared_prefix_check.json',rec)
