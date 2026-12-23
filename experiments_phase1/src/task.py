"""Gaussian task generator and independent finite-history references."""
import numpy as np
from scipy.special import i0e,i1e,softmax
from stats_core import uid
Q,R,A=1.25,.8,.64
arcs={'cont':[(-15,105),(165,285)],'mt':[(-15,105),(165,285)],
      'dev':[(105,120),(150,165),(285,300),(330,345)],'ood':[(120,150),(300,330)],
      'alt':[(-30,30),(60,120),(150,210),(240,300)]}
def angles(r,env,n):
    if isinstance(env,(int,float,np.floating)):return np.full(n,np.deg2rad(float(env)))
    if env=='two':return np.pi*r.integers(0,2,n)
    if env=='fixed':return np.zeros(n)
    if env=='bank':return np.pi/2*r.integers(0,4,n)
    if env=='wide':return r.random(n)*2*np.pi
    a,b=np.asarray(arcs[env])[r.integers(len(arcs[env]),size=n)].T
    return np.deg2rad(a+(b-a)*r.random(n))
def direction(phi):
    return np.stack([np.cos(phi),np.sin(phi)],-1)
def rot(x,d):
    # R(phi) transpose applied to a column, vectorized along the last axis.
    while d.ndim<x.ndim:d=d[...,None,:]
    if x.shape[-1]==1:return x*d[...,:1]
    return np.stack((x[...,0]*d[...,0]+x[...,1]*d[...,1],x[...,1]*d[...,0]-x[...,0]*d[...,1]),axis=-1)
def sample(env,n,j,key,k=None,phi=None):
    r=np.random.default_rng(uid('data',key))
    if k is None:k=1 if env=='two' else 2
    if phi is None:phi=angles(r,env,n)
    d=direction(phi)
    u,z,eu,ev=r.standard_normal((4,n,j,k))
    hh=np.concatenate((u+.5*eu,.8*rot(u,d)+.6*z+.5*ev),axis=-1)
    y,t=targets(phi,k,('target',key))
    return hh,y,t,phi
def targets(phi,k,key):
    r=np.random.default_rng(uid('new',key))
    x,z,e=r.normal(size=(3,len(phi),k))
    return x+.5*e,.8*rot(x,direction(phi))+.6*z
def sufficient(h):
    u,v=np.split(h,2,-1)
    c=(u*v).sum(axis=(1,2))
    s=np.zeros_like(c) if u.shape[-1]==1 else (u[:,:,1]*v[:,:,0]-u[:,:,0]*v[:,:,1]).sum(1)
    return np.stack([c,s],1)*R/(Q**2-R**2)
def mean_dir(s,env,points=256):
    if env=='two':return np.stack([np.tanh(s[:,0]),np.zeros(len(s))],1)
    if env=='fixed':return np.tile([1.,0.],(len(s),1))
    if env=='wide':
        z=np.linalg.norm(s,axis=1,keepdims=True)
        return s*(i1e(z)/i0e(z))/np.maximum(z,1e-100)
    if env=='bank':env=4
    if isinstance(env,int):
        grid=direction(np.arange(env)*(2*np.pi/env))
    else:
        grid=direction(np.deg2rad(np.concatenate([a+(b-a)*(np.arange(points)+.5)/points for a,b in arcs[env]])))
    return np.concatenate([softmax(b@grid.T,axis=1)@grid for b in np.array_split(s,max(1,len(s)//1024))])
def ref(h,y,env):
    return A*rot(y,mean_dir(sufficient(h),env))
def loss(p,t):
    return ((p-t)**2).mean(-1)
def task_risks(h,y,t,phi,env):
    k=y.shape[1]
    s=sufficient(h)
    d=direction(phi)
    out={'target':np.zeros_like(t),'known':A*rot(y,d),'fixed':A*y,'pool':h[:,:,k:].sum(1)/(h.shape[1]+.25)}
    if env=='two':
        out['bayes']=ref(h,y,'two')
        out['hard']=A*y*np.sign(s[:,0:1])
    else:
        for name in ('wide','cont','bank','alt'):
            out[name]=A*rot(y,mean_dir(s,name))
        for K in (4,8,16):
            g=direction(np.arange(K)*2*np.pi/K)
            out['hard'+str(K)]=A*rot(y,g[(s@g.T).argmax(1)])*(h.shape[1]>0)
            out['soft'+str(K)]=A*rot(y,mean_dir(s,K))
        out['mle']=A*rot(y,s/np.maximum(np.linalg.norm(s,axis=1,keepdims=True),1e-30))
    u,v=h[:,:,:k],h[:,:,k:]
    out['empirical']=(v.transpose(0,2,1)@u@np.linalg.solve(u.transpose(0,2,1)@u+np.eye(k),y[...,None]))[...,0]
    return {name:loss(p,t) for name,p in out.items()}
