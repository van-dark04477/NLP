"""Use the first unselected checkpoint only to test downstream plumbing, on CPU."""
import net,torch,sys,numpy as np
from task import sample,ref
from stats_core import save
net.device='cpu'
torch.set_num_threads(3)
m=net.loadnet('artifacts/cont-137/pilot.pt')
@torch.no_grad()
def run():
    h,y,t,p=sample('cont',32,8,'pilotB')
    a,*_=sample('cont',32,8,'pilotA')
    b=net.to(h)
    y=net.to(y)
    ca=m(m.pack(net.to(a)),cache=True)
    cb=m(m.pack(b),cache=True)
    diff=(m.both(b,y,ca)-m.both(net.to(a),y)).abs().max()
    assert diff<1e-4
    delta=ca[2][1]-cb[2][1]
    u=torch.linalg.svd(delta.flatten(0,2),full_matrices=False)[2][:2].T
    cb[2]=(cb[2][0],cb[2][1]+(delta@u)@u.T)
    out=m.both(b,y,cb)
    assert torch.isfinite(out).all()
    r=ref(h,y.numpy(),'cont')
    f=out.numpy()
    gap=np.mean((f-t)**2-(r-t)**2)
    decomp=np.mean((f-r)**2+2*(f-r)*(r-t))
    assert abs(gap-decomp)<1e-7
    save('analysis/downstream_smoke.json',dict(prefix_delta=float(diff),decomposition_error=float(abs(gap-decomp)),rank=2,step=500))
run()
