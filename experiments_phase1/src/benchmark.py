from engine import *
from stats_core import report,plotter,figsave
start_stream()
assert Path('analysis/smoke.json').is_file()
root=Path('analysis/bench')
root.mkdir(exist_ok=True)
def run(env,enc,micro,pad=0,long=False,j=8,pair=False):
    tag=f'{env}_{enc}_{micro}_{pad}_{j}_{int(long)}_{int(pair)}'
    file=root/(tag+'.json')
    if file.exists():return read(file)
    clean()
    mon=Monitor()
    tm=time.perf_counter()
    models=[new(env,11+i,enc) for i in range(2 if pair else 1)]
    rr=[Runner(m,micro) for m in models]
    streams=[torch.cuda.current_stream()]
    if pair:streams.append(torch.cuda.Stream())
    for r in rr:
        r.init(j,pad)
        r.step(j,pad)
    sync()
    warm=100 if long else 30
    steps=1000 if long else 120
    def batch(n):
        for i in range(n):
            for idx,r in enumerate(rr):
                if pair:
                    with torch.cuda.stream(streams[idx]):stats=r.step(j,pad)
                else:stats=r.step(j,pad)
        return stats
    batch(warm)
    sync()
    mon.guard()
    mon.rows.clear()
    ts=[]
    for _ in range(10):
        start=sync()
        stats=batch(steps//10)
        dur=sync()-start
        ts.append(dur/(steps//10)/len(rr))
        mon.guard()
        if not torch.isfinite(stats).all():raise ValueError('NaN benchmark '+tag)
    z=mon.done()
    z.update(env=env,enc=enc,micro=micro,pad=pad,length=pad or j*models[0].group+models[0].tail,j=j,
       steps=steps,warm=warm,workers=len(rr),batch=64,mean=np.mean(ts),p50=np.median(ts),p90=np.percentile(ts,90),
       throughput=64/np.mean(ts),times=ts,seconds=time.perf_counter()-tm,end=time.time(),loss=stats[0].item())
    save(file,z)
    print(tag,'ms %.3f, %.0f/s, %.2f GB, util %.1f%%'%(1000*z['mean'],z['throughput'],z['peak_GB'],z['util']),flush=True)
    return z
def trial(*args,**kw):
    try:return run(*args,**kw)
    except (torch.cuda.OutOfMemoryError,MemoryError) as e:
        print('memory limit',args,str(e),flush=True)
    clean()
    return None
def main():
    cfg={}
    for env in ['two','cont','mt']:
        encs=['single','double'] if env!='mt' else ['shift']
        rows=[]
        for enc in encs:
            for mb in [16,32,64]:
                row=trial(env,enc,mb)
                if row is None:break
                rows.append(row)
        if not rows:raise MemoryError('no feasible microbatch')
        best=max(rows,key=lambda z:z['throughput'])
        enc,mb=best['enc'],best['micro']
        actual=trial(env,enc,mb,long=True)
        if actual is None:raise MemoryError('unstable selected microbatch')
        cfg[env]=dict(enc=enc,micro=mb,actual=actual)
        if env!='mt':
            pad=128 if env=='two' else 256
            mp=mb
            while mp>=4:
                z=trial(env,enc,mp,pad=pad,long=True)
                if z is not None:break
                mp//=2
            if z is None:raise MemoryError('long sequence memory')
            cfg[env]['long']=z
        if actual['util']<90 and 2*actual['peak_GB']<6.1:
            z=trial(env,enc,mb,pair=True)
            if z and z['throughput']>actual['throughput']*1.04:
                z=trial(env,enc,mb,pair=True,long=True)
            cfg[env]['pair']=z
        save('analysis/partial.json',cfg)
    rows=[read(p) for p in root.glob('*.json')]
    total=sum(z['seconds'] for z in rows)/3600
    times={k:d['actual']['p90'] for k,d in cfg.items()}
    e1=60000*times['two']*1.20/3600+sum(z['seconds'] for z in rows if z['env']=='two')/3600
    main=360000*times['cont']*1.20/3600
    extra=(120000*times['cont']+60000*times['mt'])*1.20/3600
    cap=total+e1+main+extra+20+5
    cfg['forecast']=dict(bench=total,e1=e1,main=main,extra=extra,total=cap,passed=bool(cap<200 and e1<12))
    save('analysis/bench.json',cfg)
    plt=plotter()
    f,ax=plt.subplots(1,2,figsize=(9,3.4))
    for a,env in zip(ax,['two','cont']):
        for enc in ['single','double']:
            sub=sorted([r for r in rows if r['env']==env and r['enc']==enc and r['steps']==120 and r['workers']==1],key=lambda z:z['micro'])
            a.plot([r['micro'] for r in sub],[r['throughput'] for r in sub],'o-',label=enc)
        a.set(title=env,xticks=[16,32,64],xlabel='Microbatch',ylabel='Episodes / second')
        a.legend()
    figsave(plt,'bench')
    s=f"""# 阶段 0C　单卡微基准

RTX 5060 Laptop，BF16、SDPA、CUDA Graph 和融合 AdamW。有效批量 64。短筛选预热 30 步后计时 120 步，入选项预热 100 步后计时 1000 步。每段同步，计入在线采样、梯度累积、裁剪与更新。分位数取十个同步块的单步均值。长序列用前置零填充测压力，不进入科学评测。NVML 全卡约每 40 ms 采样，短峰值可能漏检，另记录 PyTorch 保留峰值。

| 组 | 编码 | 长度 | 微批量 | 并发 | 步数 | 平均 / P90 毫秒 | 每秒任务 | 利用率 | 全卡 / 保留 GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for z in sorted(rows,key=lambda r:r['end']):
        s+=f"| {z['env']} | {z['enc']} | {z['length']} | {z['micro']} | {z['workers']} | {z['steps']} | {1000*z['mean']:.2f} / {1000*z['p90']:.2f} | {z['throughput']:.0f} | {z['util']:.1f}% | {z['peak_GB']:.2f} / {z['reserved_GB']:.2f} |\n"
    report('00c_Benchmark',s+f"""
![编码吞吐](../figures/bench.png)

微基准合计 {total*3600:.1f} 秒。按 J=8 的 P90 加 20% 波动余量及最大更新数估算，二维 {e1:.2f} GPU 小时，主训练 {main:.2f}，神经对照与最重分支 {extra:.2f}。另预留 20 小时评测和 5 小时存盘与重试，保守合计 {cap:.2f} 小时。预算检查{'通过' if cfg['forecast']['passed'] else '未通过'}。实际训练按验证表现提前冻结，使用各个 J 的实测更新速度复核。

[选型与预测](../analysis/bench.json) · [逐配置分块计时](../analysis/bench/)
""")
if __name__=='__main__':main()
