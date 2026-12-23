"""Per-coordinate L2 projection under N(0,1.25 I), and verification on fresh labels and hidden responses."""
from many import *
from task import *
from uncertainty import *
from eval_sets import seeds,lengths,common
from roundb import logbook,check_budget
from engine import Monitor
import argparse
ROOT=Path('analysis/e4')
def quadrature(order):
    x,w=np.polynomial.hermite.hermgauss(order)
    y=np.stack(np.meshgrid(x,x,indexing='ij'),axis=-1).reshape(-1,2)*np.sqrt(2*Q)
    W=np.outer(w,w).ravel()/np.pi
    assert np.allclose(W.sum(),1) and np.allclose(y.T@(W[:,None]*y),np.eye(2)*Q)
    return y,W
def matrices(d):
    return A*np.stack([np.stack([d[:,0],-d[:,1]],1),np.stack([d[:,1],d[:,0]],1)],1)
def product(a,b):return (a*b).sum((1,2))
def risk_lin(a):return Q*product(a,a)/2
def observed(y,t):return ((y-t)**2).mean((1,2))
def project(F,y,w,M,known):
    """Row-vector convention. Project each response onto [1,y1,y2], then split the matrix error exactly."""
    b=np.einsum('j,bjk->bk',w,F)
    hat=np.einsum('bjo,ji->bio',F,y*w[:,None])/Q
    lin=np.einsum('ji,bio->bjo',y,hat)
    r=F-lin-b[:,None]
    nonlinear=((r*r).mean(2)*w).sum(1)
    intercept=(b**2).mean(1)
    mag_hat=np.sqrt(product(hat,hat))
    mag_ref=np.sqrt(product(M,M))
    scale=Q*(mag_hat-mag_ref)**2/2
    direction_error=Q*(mag_hat*mag_ref-product(hat,M))
    bias=scale+direction_error+intercept+nonlinear
    info=risk_lin(M-known)
    geom=Q*product(hat-M,M-known)
    direct=((F-y@M)**2).mean(2)@w
    total=((F-y@known)**2).mean(2)@w
    assert np.max(abs(bias-direct))<1e-8
    assert np.max(abs(info+bias+geom-total))<1e-8
    return dict(intercept=intercept,nonlinear=nonlinear,scale=scale,direction=direction_error,
                bias=bias,info=info,geom=geom,full_d2=total,approx=info+bias,linear_approx=info+scale+direction_error,
                numerical_residual=total-info-bias-geom,hat=hat,offset=b)
def verify_projection():
    r=np.random.default_rng(322)
    y,w=quadrature(11)
    M=matrices(direction(r.normal(size=20)))
    known=matrices(direction(r.normal(size=20)))
    F=y@M
    z=project(F,y,w,M,known)
    assert max(abs(z['bias']))<1e-10
    z=project(F+.2+y[None]**2*.3,y,w,M,known)
    assert np.allclose(z['nonlinear'],.3**2*2*Q**2)
    assert np.allclose(z['intercept'],(.2+.3*Q)**2)
    assert np.allclose(z['direction'],0.)
    assert np.allclose(z['scale'],0.)
    return {'linear':True,'curved':True,'numerical_max':np.max(abs(z['numerical_residual']))}
def held_labels(phi,key,n=16):
    gen=np.random.default_rng(uid('independent-e4-labels',key))
    u,e,z=gen.normal(size=(3,len(phi),n,2))
    return u+.5*e,.8*rot(u,direction(phi))+.6*z
def block(m,h,phi,dist,y,t,order,extra):
    sy=sufficient(h)
    M=matrices(mean_dir(sy,dist))
    known=matrices(direction(phi))
    train=matrices(mean_dir(sy,'cont'))
    wide=matrices(mean_dir(sy,'wide'))
    g,w=quadrature(order)
    inputs=np.broadcast_to(g,(len(phi),*g.shape))
    all_y=np.concatenate((inputs,y),axis=1)
    f=grid(m,h,all_y,batch=32,chunk=16)
    F,P=f[:,:len(g)],f[:,len(g):]
    vals=project(F,g,w,M,known)
    hat=vals['hat']
    for name,N in [('train',train),('wide',wide)]:
        d2=risk_lin(hat-N)+vals['intercept']+vals['nonlinear']
        info2=risk_lin(N-known)
        inter=Q*product(hat-N,N-known)
        assert np.max(abs(d2+info2+inter-vals['full_d2']))<1e-8
        vals[name+'_d2']=d2
        vals[name+'_gap']=info2
        vals[name+'_cross']=inter
        vals['obs_'+name]=observed(y@N,t)
    vals.update(phi=phi,ref_M=M,known_M=known,
                obs_model=observed(P,t),obs_known=observed(y@known,t),obs_ref=observed(y@M,t),
                obs_bias=observed(P,y@M),obs_squaredgap=observed(P,y@known),
                obs_interference=np.mean(2*(P-y@M)*(y@M-y@known),axis=(1,2)),
                empirical_orthogonality=np.mean(2*(P-y@known)*(y@known-t),axis=(1,2)),
                predictions=P,queries=y,truth=t)
    vals['excess']=vals['obs_model']-vals['obs_known']
    vals['residual']=vals['excess']-vals['approx']
    vals['linear_residual']=vals['excess']-vals['linear_approx']
    vals['conditional_residual']=vals['excess']-vals['full_d2']
    vals['exact_check']=vals['excess']-vals['obs_bias']-observed(y@M,y@known)-vals['obs_interference']-vals['empirical_orthogonality']
    assert np.max(abs(vals['exact_check']))<1e-6
    if extra:
        gg,ww=quadrature(23)
        FF=grid(m,h[:32],np.broadcast_to(gg,(min(len(h),32),*gg.shape)).copy(),batch=16,chunk=16)
        second=project(FF,gg,ww,M[:32],known[:32])
        for key in ['bias','direction','scale','nonlinear','intercept']:
            vals['check_'+key]=second[key]-vals[key][:32]
    return vals
def attr(seed,place,order=17,n=1024,cells=None):
    lock=read('analysis/locations.json')[str(seed)]
    assert hashlib.sha256(Path(lock['source']).read_bytes()).hexdigest()==lock['sha']
    m=net.loadnet(lock['source'])
    start=time.perf_counter()
    for dist in ['cont','ood']:
        for j in [8,0,1,4,16]:
            if cells and j not in cells:continue
            sub=ROOT/f'{dist}_{j}_{seed}'
            sub.mkdir(exist_ok=True,parents=True)
            key=('e4test',dist,j)
            h,_,_,phi=sample(dist,n,j,key)
            y,t=held_labels(phi,key)
            for i in range(0,n,128):
                p=sub/f'block_{i:04d}.npz'
                if p.exists():
                    z=np.load(p)
                    assert str(z['modelsha'])==lock['sha'] and int(z['order'])==order
                    continue
                sl=slice(i,i+128)
                z=block(m,h[sl],phi[sl],dist,y[sl],t[sl],order,extra=i==0)
                atomic_npz(p,modelsha=lock['sha'],order=order,device=place,**z)
                if place=='cuda':
                    mon.guard()
                    check_budget('e4',time.perf_counter()-start)
            print('E4',seed,dist,j,'elapsed',round(time.perf_counter()-start,1),flush=True)
    save(ROOT/f'attribution_{seed}_{int(time.time())}.json',dict(device=place,seconds=time.perf_counter()-start,n=n,order=order,cells=cells or lengths))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--seeds',type=int,nargs='+',default=seeds)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--cells',nargs='+',type=int)
    op=parser.parse_args()
    compute(op.device,op.threads)
    test=verify_projection()
    if op.check:
        m=net.loadnet('artifacts/cont-137-B/last.pt')
        h,_,_,p=sample('dev',32,8,('diagnostic','geometry'))
        y,t=held_labels(p,('diagnostic','geometry'))
        z=block(m,h,p,'dev',y,t,9,True)
        test.update(closure_max=abs(z['exact_check']).max(),quad_mean_abs=abs(z['check_bias']).mean())
        save(ROOT/'geometry_check.json',test)
        print(test,flush=True)
    else:
        assert Path('analysis/locations.json').exists()
        if op.device=='cuda':mon=Monitor()
        start=time.perf_counter()
        try:
            for s in op.seeds:attr(s,op.device,n=common['testN']['attribution'],cells=op.cells)
        finally:
            if op.device=='cuda':
                save(ROOT/'meter.json',mon.done())
                logbook('e4',time.perf_counter()-start)
