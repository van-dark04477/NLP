"""Validation-only training of the authorized repair. No access to final test data."""
from roundb import *
import traceback
def censored_step(env,seed,until=None):
    tag=f'{env}-{seed}-B'
    path=directory(env,seed)
    path.mkdir(exist_ok=True,parents=True)
    last=path/'last.pt'
    stop=until or CFG['steps'][env]
    if (path/'progress.json').exists() and last.exists() and read(path/'progress.json')['step']>=stop:
        return
    if env!='two':
        assert read('analysis/e1_test_gate.json')['passed']
        assert read('analysis/probe_gate.json')['4'][1]>.0001
        if env=='alt':assert read('analysis/branch.json')['choice']=='A'
    typ=env if env in ('two','mt') else 'cont'
    mb=read(f'analysis/capB_{typ}.json')['micro']
    if (path/'micro.json').exists():mb=read(path/'micro.json')['micro']
    t=monitor_time()
    clean()
    mon=Monitor()
    status='started'
    try:
        check_budget(tag)
        rr=BRunner(make(env,seed),mb,batch=CFG['batch'])
        m=rr.m
        rr.init()
        prior=0.
        first=0
        history=[]
        if last.exists():
            old=torch.load(last,map_location='cpu',weights_only=False)
            assert old['cfg']==CFG and (old['seed'],old['env'])==(seed,env)
            rr.restore(old)
            first,history,prior=old['step'],old['history'],old['gpu_s']
            if prior<0:prior=read(path/'progress.json')['gpu_s']
            del old
        rates=schedule(env)
        lengths=jseq(env,seed,len(rates))
        assert stop<=len(rates)
        hist,y,target,phi=sample(env,2048,8,('valid',env,8))
        p=ref(hist,y,env)
        base=loss(0,target)
        b=loss(p,target)
        vbase,vbayes=base.mean(),b.mean()
        if not (path/'validation_spec.npz').exists():
            np.savez_compressed(path/'validation_spec.npz',truth=target,analytic=p,phi=phi,labels=y,base=base,bayes=b)
        trace=torch.empty(500,2,device='cuda')
        start=sync()
        count=0
        best=min([r['dev'] for r in history] or [np.inf])
        for i in range(first,stop):
            j=int(lengths[i])
            if i%20==0:mon.guard()
            if i%500==0:check_budget(tag,monitor_time()-t)
            rr.lr.fill_(float(rates[i]))
            trace[count].copy_(rr.step(j))
            count+=1
            step=i+1
            if step%500 and step!=stop:continue
            elapsed=sync()-start
            stats=trace[:count].cpu().numpy()
            mon.guard()
            if not np.isfinite(stats).all():raise FloatingPointError(f'non-finite train block ending at {step}')
            m.eval()
            out=predict(m,hist,y,bs=256)
            m.train()
            risk=loss(out,target)
            eta=(vbase-risk.mean())/(vbase-vbayes) if env!='fixed' else None
            dev=loss(out,p).mean()
            if not np.isfinite(dev):raise FloatingPointError('validation failure')
            measured=dict(step=step,lr=float(rates[i]),val=risk.mean(),base=vbase,bayes=vbayes,eta=eta,dev=dev,
                        steps=count,train_s=elapsed,peak_GB=mon.peak/1e9,**stats_grad(stats))
            history.append(measured)
            sync()
            now=prior+monitor_time()-t
            state=dict(env=env,seed=seed,enc=m.enc,step=step,history=history,gpu_s=now,batch=CFG['batch'],micro=mb,
                       cfg=CFG,precision='bf16',length_seed=uid('lengths',seed),**get_state(rr))
            t0=sync()
            np.savez_compressed(path/f'val_{step:05d}.npz',pred=out,loss=risk,train_trace=stats,history_lengths=lengths[step-count:step])
            if dev<best:
                best=dev
                atomicpt(path/'best.pt',{k:v for k,v in state.items() if k not in ('optimizer','cpu','cuda')})
            atomicpt(last,state)
            save(path/'progress.json',dict(env=env,seed=seed,step=step,micro=mb,batch=rr.micro*rr.n,history=history,
                       parameters=sum(p.numel() for p in m.parameters()),gpu_s=prior+monitor_time()-t,checkpoint_s=sync()-t0,tag=tag))
            print(f'{tag} {step}/{stop} MSE={risk.mean():.5f} ref={vbayes:.4f} eta={eta if eta is None else round(eta,4)} dev={dev:.5f} LR={rates[i]:.6g} clipped={measured["clip_frac"]:.2%} peak={measured["peak_GB"]:.2f}GB {elapsed*1000/count:.2f}ms',flush=True)
            del state
            count=0
            start=sync()
        status='complete'
    except (torch.cuda.OutOfMemoryError,MemoryError) as e:
        status='oom'
        if mb<=4:raise
        save(path/'micro.json',dict(micro=mb//2,cause=str(e),time=time.time()))
        print(tag,'microbatch reduced to',mb//2,flush=True)
        return 'retry'
    finally:
        z=mon.done()
        z.update(started=t,duration_s=monitor_time()-t,status=status,micro=mb)
        save(path/f'telemetry_{int(time.time()*1000)}.json',z)
        logbook(tag,monitor_time()-t,status)
def fit(env,seeds=SEEDS,stop=None):
    for seed in seeds:
        while censored_step(env,seed,stop)=='retry':clean()
def e1gate():
    val=[]
    choose=[]
    for seed in SEEDS:
        p=directory('two',seed)
        z=read(p/'progress.json')
        assert z['step']==CFG['steps']['two']
        sel=min(z['history'],key=lambda r:r['dev'])
        choose.append(sel)
        r=np.load(p/f'val_{sel["step"]:05d}.npz')['loss']
        a=np.load(p/'validation_spec.npz')
        val.append(r)
    base,bayes=a['base'],a['bayes']
    dif=np.stack([base-np.mean(val,0),base-bayes],1)
    eta=boot(dif,ratio=True)
    ci=boot(base-bayes)[0]
    assert np.allclose(eta[0],np.mean([v['eta'] for v in choose]))
    out=dict(eta=eta,gain=ci,passed=bool(eta[0]>=.70 and ci[1]>0),checkpoints=choose,seeds=SEEDS)
    save('analysis/e1_gate_B.json',out)
    print('J8 GATE',eta,[a['eta'] for a in choose],flush=True)
    if not out['passed']:raise RuntimeError('E1 B validation gate not passed')
def gate4():
    scores=[read(directory('cont',s)/'progress.json')['history'][-1] for s in SEEDS]
    avg=float(np.mean([q['eta'] for q in scores]))
    save('analysis/e2_gate_B.json',dict(eta=avg,passed=bool(avg>0),seeds=scores))
    if avg<=0:raise RuntimeError('E2 continuous zero ID gain')
if __name__=='__main__':
    stream=start_stream()
    for env in sys.argv[1].split(','):
        fit(env,[int(s) for s in sys.argv[2:]] or SEEDS)
        if len(sys.argv)==2:
            if env=='two':e1gate()
            if env=='cont':gate4()
