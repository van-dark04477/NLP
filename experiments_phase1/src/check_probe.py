from stats_core import *
from task import *
out={}
for ang,K in [(45,4),(22.5,8),(11.25,16)]:
    h,y,t,phi=sample(ang,4096,8,('calibration','bank',K))
    y=direction(phi)
    continuous=ref(h,y,'cont')[:,0]
    best=A*np.cos(np.pi/K)
    out[str(K)]=boot(continuous-best)[0]
save('analysis/probe_gate.json',out)
print(out,flush=True)
assert out['4'][1]>.0001
