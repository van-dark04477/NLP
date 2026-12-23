"""Choose a quadrature order from a development stream only; condition on no test labels."""
from attribution import *
compute('cpu',3)
res=[]
for s in [137,419]:
    m=net.loadnet(f'artifacts/cont-{s}-B/last.pt')
    for domain in ('cont','dev'):
        key=('cal_quadrature',domain)
        h,y,t,phi=sample(domain,48,8,key)
        M=matrices(mean_dir(sufficient(h),domain))
        K=matrices(direction(phi))
        comp={}
        for order in [9,13,17,23]:
            g,w=quadrature(order)
            labels=np.tile(g[None],(48,1,1))
            out=grid(m,h,labels,batch=24,chunk=24)
            comp[order]=project(out,g,w,M,K)
        for order in [9,13,17]:
            delta=comp[order]['bias']-comp[23]['bias']
            res.append(dict(seed=s,domain=domain,order=order,mean=float(delta.mean()),mean_abs=float(abs(delta).mean()),max_abs=float(abs(delta).max()),ref=float(comp[23]['bias'].mean())))
        print(s,domain,res[-1],flush=True)
save('analysis/e4/quad_cal.json',res)
