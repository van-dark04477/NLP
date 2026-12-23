"""One GPU queue. Each stage is idempotent. Validation never uses an evaluation task."""
from engine import *
import argparse
from task import *
from stats_core import *
SEEDS=[137,419,827]
def burn(env):
    return sum(read(f)['gpu_s'] for f in Path('artifacts').glob(env+'-*/progress.json'))
def train(env,seed,until,lr=.00035,tag='',batch=64):
    start=time.perf_counter()
    cfg=read('analysis/bench.json')
    assert cfg['forecast']['passed']
    typ=env if env in ('two','mt') else 'cont'
    stable=(tag=='-stable')
    d=Path(f'artifacts/{env}-{seed}'+tag)
    d.mkdir(exist_ok=True)
    last=d/'last.pt'
    if last.exists() and (d/'progress.json').exists() and read(d/'progress.json')['step']>=until:return
    clean()
    enc=cfg[typ]['enc']
    micro=min(cfg[typ]['micro'],batch)
    if (d/'micro.json').exists():micro=read(d/'micro.json')['micro']
    mon=Monitor()
    try:
        m=new(env,seed,enc)
        if stable and env!='mt':
            # Bring the input signal closer to the RMS of the residual stream.
            with torch.no_grad():
                m.input.weight.mul_(3.)
                for block in m.layers:
                    block.out.weight.mul_(1./math.sqrt(2*m.depth))
                    block.ff[-1].weight.mul_(1./math.sqrt(2*m.depth))
        rr=Runner(m,micro,batch)
        rr.init()
        init=0
        history=[]
        used=0.
        if last.exists():
            old=torch.load(last,map_location='cpu',weights_only=False)
            assert (old['env'],old['seed'],old['enc'],old['lr_init'])==(env,seed,enc,lr)
            m.load_state_dict(old['net'])
            rr.opt.load_state_dict(old['optimizer'])
            rr.lr=rr.opt.param_groups[0]['lr']
            if not rr.lr.is_cuda:rr.lr=rr.opt.param_groups[0]['lr']=rr.lr.to('cuda')
            torch.cuda.set_rng_state(old['cuda'])
            torch.set_rng_state(old['cpu'])
            init,history,used=old['step'],old['history'],old['gpu_s']
            del old
        val=sample(env,2048,8,('valid',env,8))
        h,y,t,phi=val
        p=ref(h,y,env)
        base=float((t*t).mean())
        bayes=float(loss(p,t).mean())
        # Deterministic length schedule independent of angles; no mixed length padding.
        js=[0,1,2,4,4]+[8]*9+[16,16] if env=='two' else [0,1,4,4,4]+[8]*9+[16,16]
        seq=np.random.default_rng(uid('lengths',seed)).choice(js,50000)
        last_t=sync()
        trace=torch.zeros((500,2),device='cuda')
        count=0
        for step in range(init+1,until+1):
            if step%50==1:
                mon.guard()
                # Meter before submitting more work.
                if used+time.perf_counter()-start>=(11.9*3600 if env=='two' else 180*3600):
                    raise RuntimeError('stop: budget')
                factor=max(.18,(max(1,step)/3000)**(-.65))
                rr.lr.fill_(lr*min(1,step/250)*(min(1.,factor) if stable else factor))
            j=int(seq[step-1])
            trace[count].copy_(rr.step(j))
            count+=1
            if step!=until and step%500!=0:continue
            elapsed=sync()-last_t
            raw=trace[:count].cpu().numpy()
            if not np.isfinite(raw).all():raise FloatingPointError(f'NaN at or before {step}')
            if len(raw)>20 and np.std(raw[:,0])<1e-8:raise ValueError('constant loss stream')
            m.eval()
            pred=predict(m,h,y)
            risk=float(loss(pred,t).mean())
            eta=(base-risk)/(base-bayes) if env!='fixed' else None
            excess=float(loss(pred,p).mean())
            if not np.isfinite(excess):raise FloatingPointError('validation NaN')
            m.train()
            entry=dict(step=step,loss=raw[:,0].mean(),grad=raw[:,1].mean(),lr=rr.lr.item(),val=risk,base=base,bayes=bayes,eta=eta,dev=excess,train_s=elapsed,steps=count,peak_GB=mon.peak/1.e9)
            history.append(entry)
            now=used+(sync()-start)
            obj=dict(env=env,seed=seed,enc=enc,step=step,history=history,gpu_s=now,lr_init=lr,net=m.state_dict(),batch=batch,micro=micro,
                     optimizer=rr.opt.state_dict(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),precision='bf16',length_seed=uid('lengths',seed))
            t0=sync()
            atomicpt(last,obj)
            if step==min(r['step'] for r in history if r['dev']==min(a['dev'] for a in history)):
                atomicpt(d/'best.pt',{k:v for k,v in obj.items() if k not in ('optimizer','cuda','cpu')})
            if step==500 and env=='cont' and seed==SEEDS[0]:atomicpt(d/'pilot.pt',{k:v for k,v in obj.items() if k not in ('optimizer','cuda','cpu')})
            save(d/'progress.json',dict(env=env,seed=seed,step=step,history=history,gpu_s=now,enc=enc,micro=micro,checkpoint_s=sync()-t0,params=sum(a.numel() for a in m.parameters())))
            print(f'{env} {seed} {step} risk={risk:.4f} ref={bayes:.4f} eta={eta if eta==None else round(eta,4)} deviation={excess:.5f} ms={1000*elapsed/count:.2f} peak={mon.peak/1.e9:.3f}',flush=True)
            if burn('two')>=11.9*3600 or burn('*')>175*3600:raise RuntimeError('budget cap')
            count=0
            last_t=sync()
    except (torch.cuda.OutOfMemoryError,MemoryError) as e:
        if micro<=4:raise
        save(d/'micro.json',{'micro':micro//2,'why':str(e)})
        print('retry',env,seed,micro//2,flush=True)
        return 'smaller'
    finally:
        telemetry=mon.done()
        save(d/('telemetry_%d.json'%until),telemetry)
def stage(env,seeds,steps,tag=''):
    for seed in seeds:
        tries=0
        while train(env,seed,steps,tag=tag)=='smaller':
            clean()
            tries+=1
            if tries>4:raise MemoryError('minimum batch')
def pilot():
    stage('two',[137],1500)
    stage('cont',[137],500)
    stage('two',SEEDS,4000)
    for n in (4000,8000,16000):
        if n!=4000:stage('two',SEEDS,n)
        v=[min(read(f'artifacts/two-{s}/progress.json')['history'],key=lambda a:a['dev']) for s in SEEDS]
        ratio=np.mean([a['eta'] for a in v])
        if ratio>=.7:break
    save('analysis/e1_gate.json',{'eta':ratio,'steps':n,'pass':bool(ratio>=.7)})
    if ratio<.7:raise RuntimeError('e1 gate')
if __name__=='__main__':
    stream=start_stream()
    if sys.argv[1]=='pilot':pilot()
    elif sys.argv[1]=='stable':
        for env in sys.argv[2].split(','):
            stage(env,[int(s) for s in sys.argv[4:]] or SEEDS,int(sys.argv[3]),'-stable')
        if sys.argv[2]=='two' and len(sys.argv)==4:
            v=[min(read(f'artifacts/two-{s}-stable/progress.json')['history'],key=lambda a:a['dev']) for s in SEEDS]
            eta=np.mean([a['eta'] for a in v])
            save('analysis/e1_gate_stable.json',dict(eta=eta,seed_eta=[a['eta'] for a in v],steps=int(sys.argv[3]),passed=bool(eta>=.7)))
            if eta<.7:raise RuntimeError('e1 stable gate')
    else:
        for env in sys.argv[1].split(','):stage(env,[int(s) for s in sys.argv[3:]] or SEEDS,int(sys.argv[2]))
