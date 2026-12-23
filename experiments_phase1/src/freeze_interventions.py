"""Calibrate under held validation streams and lock before any final test. CPU can overlap the GPU queue."""
from transfer import *
from eval_sets import model_file
from task import ref,loss,sample
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check_ready(seed,follow):
    begin=time.monotonic()
    while True:
        try:
            path=model_file('cont',seed)
            return path
        except (AssertionError,FileNotFoundError):
            if not follow or time.monotonic()-begin>2400:raise
            if 'Traceback' in Path('logs/trainB_cont.log').read_text(errors='replace'):raise RuntimeError('see trainB_cont.log')
            time.sleep(3)
def choose_dev(seed,src):
    # No final-test angles used to select the branch.
    path=ROOT/f'development_{seed}_{sha(src)[:12]}.npz'
    if not path.exists():
        f=net.loadnet(src)
        h,y,t,phi=sample('dev',8192,8,('dev','mechanism-choice',8))
        m=ref(h,y,'dev')
        p=net.predict(f,h,y,bs=128)
        known=A*rot(y,direction(phi))
        inf=loss(m,known)
        bias=loss(p,m)
        atomic_npz(path,info=inf,bias=bias,phi=phi,p=p,reference=m,known=known)
    a=np.load(path)
    ci=summarise(dict(info=a['info'],bias=a['bias'],diff=a['bias']-a['info']),seed='dev-branch')
    return dict(file=str(path),metrics=ci,choose_A=bool(ci['diff'][0]>0))
def seal(follow):
    start=time.perf_counter()
    locks={}
    choices={}
    vals=[]
    for seed in seeds:
        src=check_ready(seed,follow)
        progress=read(src.parent/'progress.json')
        status=progress['history'][-1]
        vals.append(status['eta'])
        info=cal_one(seed,src)
        folder=Path(info['folder'])
        info['frozen_files']={k:sha(folder/k) for k in ('basis.npz','patterns.npz')}
        choices[str(seed)]=choose_dev(seed,src)
        locks[str(seed)]=info
        print('calibrated',seed,choices[str(seed)]['metrics'],info['result']['selected'],flush=True)
    if not all(q>0 for q in vals):
        save('analysis/id_review.json',{'values':vals,'needs_review':True})
        raise RuntimeError('non-positive gain on one or more final seeds. Diagnose using validation only before locking.')
    # Do not let an incomplete final epoch release further evaluation.
    if follow:
        for _ in range(120):
            if Path('analysis/e2_gate_B.json').exists():break
            time.sleep(.5)
    assert read('analysis/e2_gate_B.json')['passed']
    which='A' if all(r['choose_A'] for r in choices.values()) else 'B'
    config=dict(choice=which,by_seed=choices,n=8192,protocol_sha=sha('configs/analysis_protocol.json'),frozen_cpu_s=sum(a['result']['seconds'] for a in locks.values()))
    for name,data in [('branch',config),('locations',locks)]:
        p=Path(f'analysis/{name}.json')
        if p.exists():
            assert read(p)==data,'frozen choices differ'
        else:save(p,data)
    print('locked',which,flush=True)
if __name__=='__main__':
    compute('cpu',4)
    seal('--follow' in sys.argv)
