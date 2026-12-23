"""Causal numeric Transformer. No environment, true target or posterior is accepted by encode."""
import math,os,sys,time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from stats_core import uid,save,read
from task import sample,ref,loss
device='cuda'
def to(x):
    return torch.as_tensor(x,dtype=torch.float32,device=device)
def online(env,b,j):
    # Exact marginal of noisy observed history. Conditional noise is independent on the target.
    k=1 if env=='two' else 2
    r=torch.rand((b,1),device=device)
    if env=='two':phi=(r>.5).float()*math.pi
    elif env=='bank':phi=torch.floor(4*r)*(math.pi/2)
    elif env=='fixed':phi=r*0
    elif env=='alt':phi=(90*torch.floor(4*r)+60*torch.frac(4*r)-30)*(math.pi/180)
    else:phi=(180*torch.floor(2*r)+120*torch.frac(2*r)-15)*(math.pi/180)
    z=torch.randn((b,j+1,k*2),device=device)
    u=z[:,:,:k]*math.sqrt(1.25)
    c,s=phi.cos(),phi.sin()
    if k==1:m=u*c.unsqueeze(-1)
    else:m=torch.stack((c*u[:,:,0]+s*u[:,:,1],c*u[:,:,1]-s*u[:,:,0]),-1)
    h=torch.cat((u[:,:j],.64*m[:,:j]+math.sqrt(.738)*z[:,:j,k:]),2)
    t=.64*m[:,j]+math.sqrt(.488)*z[:,j,k:]
    q=(torch.rand((b,1),device=device)*k).long()
    return h,u[:,j],t.gather(1,q),q
class Block(nn.Module):
    def __init__(self,w,heads,rope):
        super().__init__()
        self.heads=heads
        self.norm1,self.norm2=nn.LayerNorm(w),nn.LayerNorm(w)
        self.qkv=nn.Linear(w,3*w)
        self.out=nn.Linear(w,w)
        self.ff=nn.Sequential(nn.Linear(w,4*w),nn.GELU(approximate='tanh'),nn.Linear(4*w,w))
        if rope:
            phases=torch.arange(300)[:,None]*10000.**(-torch.arange(0,w//heads,2)/(w//heads))
            self.register_buffer('cs',phases.cos(),persistent=False)
            self.register_buffer('sn',phases.sin(),persistent=False)
        self.rope=rope
    def turn(self,x):
        c=self.cs[:x.size(2)].to(x.dtype)
        s=self.sn[:x.size(2)].to(x.dtype)
        a,b=x.chunk(2,-1)
        return torch.cat((a*c-b*s,b*c+a*s),-1)
    def forward(self,x,mask,prev=None):
        b,n,w=x.shape
        q,k,v=self.qkv(self.norm1(x)).reshape(b,n,3,self.heads,-1).permute(2,0,3,1,4).unbind(0)
        if self.rope:q,k=self.turn(q),self.turn(k)
        if prev is not None:
            k=torch.cat((prev[0],k),2)
            v=torch.cat((prev[1],v),2)
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=mask is None)
        x=x+self.out(y.transpose(1,2).reshape(b,n,w))
        return x+self.ff(self.norm2(x)),(k,v)
class Net(nn.Module):
    def __init__(self,env,enc='single',width=None,layers=None,local=True):
        super().__init__()
        self.env=env
        self.k=k=1 if env=='two' else 2
        self.mt=mt=env=='mt'
        self.enc='shift' if mt else enc
        self.w=w=width or (128 if k==1 or mt else 256)
        self.depth=layers or (8 if mt else 4 if k==1 else 6)
        self.local=local and not mt
        self.double_token=self.enc=='double'
        self.group=1+2*k*(1+self.double_token)
        self.tail=1+k*(1+self.double_token)+1
        # Observed coordinate, value, coordinate times value, type, query indicator.
        self.input=nn.Linear(16,w)
        self.pos=None if mt else nn.Parameter(torch.randn(300,w)*.025)
        self.layers=nn.ModuleList(Block(w,8 if mt else w//32,mt) for _ in range(self.depth))
        self.out=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,2 if mt else 1))
        self.apply(self.init)
        self.register_buffer('ids',torch.eye(4),persistent=False)
        self.register_buffer('tri',torch.ones(300,300,dtype=torch.bool).tril(),persistent=False)
        a=torch.arange(300)//self.group
        self.register_buffer('loc',self.tri & (a[:,None]==a[None,:]),persistent=False)
    def init(self,m):
        if isinstance(m,nn.Linear):
            nn.init.normal_(m.weight,std=.02)
            nn.init.zeros_(m.bias)
    def pack(self,h,y=None,q=None):
        b,j,d=h.shape
        k=self.k
        t=j*self.group
        p=torch.zeros((b,t+(1 if y is None else self.tail),16),device=h.device)
        p[:,t,10]=1
        if self.mt:p[:,t,:4]=-11
        s=2 if self.double_token else 1
        if j:
            g=p[:,:t].view(b,j,self.group,16)
            g[:,:,0,9]=1
            if self.mt:g[:,:,0,:4]=-10
            g[:,:,1::s,:4]=self.ids[:d]
            g[:,:,s::s,4]=h
            if not self.mt:
                g[:,:,s::s,5:9]=h[...,None]*self.ids[:d]
                g[:,:,s::s,11]=1
        if y is not None:
            p[:,t+1:-1:s,:4]=self.ids[:k]
            p[:,t+s:-1:s,4]=y
            if not self.mt:
                p[:,t+s:-1:s,5:9]=y[...,None]*self.ids[:k]
                p[:,t+s:-1:s,12]=1
                p[:,-1,13]=1
            p[:,-1,:4]=self.ids[q.flatten()+k]
        if self.mt:
            p[:,:,4]=torch.cat((torch.zeros_like(p[:,:1,4]),p[:,:-1,4]),1)
            p[:,:,5:]=0
        return p
    def forward(self,p,past=None,cache=False):
        off=0 if past is None else past[0][0].size(2)
        n=p.shape[1]
        x=self.input(p)
        if self.pos is not None:x=x+self.pos[off:off+n].to(x.dtype)
        memory=[]
        for i,layer in enumerate(self.layers):
            mask=None
            if self.local and i==0:mask=self.loc[off:off+n,:off+n]
            elif off:mask=self.tri[off:off+n,:off+n]
            x,kv=layer(x,mask,None if past is None else past[i])
            if cache:memory.append(kv)
        if cache:return memory
        return self.out(x[:,-1]).float()
    def trainloss(self,b,j,pad=None):
        h,y,t,q=online(self.env,b,j)
        p=self.pack(h,y,q)
        if pad and pad>p.size(1):p=F.pad(p,(0,0,pad-p.size(1),0))
        out=self(p)
        e=(t-out[:,:1]).square()
        if self.mt:
            lv=out[:,1:2].clamp(-5,4)
            e=(e*torch.exp(-lv)+lv)*.5
        return e.mean()
    def both(self,h,y,past=None):
        z=[]
        for i in range(self.k):
            q=torch.full((len(y),1),i,device=y.device,dtype=torch.long)
            p=self.pack(h,y,q)
            if past is not None:p=p[:,-(self.tail-1):]
            z.append(self(p,past)[:,0])
        return torch.stack(z,1)
@torch.no_grad()
def predict(net,h,y,bs=256):
    res=[]
    for i in range(0,len(y),bs):
        res.append(net.both(to(h[i:i+bs]),to(y[i:i+bs])).cpu().numpy())
    return np.concatenate(res).astype(float)
def new(env,seed,enc,**kw):
    torch.manual_seed(seed)
    return Net(env,enc,**kw).to(device)
def loadnet(path):
    a=torch.load(path,map_location='cpu',weights_only=False)
    m=new(a['env'],a['seed'],a['enc'],**a.get('arch',{}))
    m.load_state_dict(a['net'])
    return m.eval()
