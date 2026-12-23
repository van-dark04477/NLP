from net import *
from task import *
from stats_core import report
start=time.perf_counter()
def check():
    rec=[]
    for env in ('two','cont','mt'):
        for enc in (['shift'] if env=='mt' else ['single','double']):
            m=new(env,3100,enc)
            h,y,t,q=online(env,64,8)
            p=m.pack(h,y,q)
            n=8*m.group+1
            assert not p[:,-1,4].any() if env!='mt' else torch.equal(p[:,-1,4],y[:,-1])
            assert torch.equal(m.pack(h),p[:,:n])
            assert torch.equal(p[:,:n],m.pack(h,y+1,1-q if m.k==2 else q)[:,:n])
            with torch.no_grad():
                a=m(p,cache=True)
                b=m(m.pack(h),cache=True)
                err=max((u[:,:,:n]-v).abs().max().item() for ab,bb in zip(a,b) for u,v in zip(ab,bb))
                assert err<1e-4,err
                if env!='mt':
                    delta=(m(p)-m(p[:,n:],past=b)).abs().max().item()
                    assert delta<1e-4,delta
                else:delta=None
                path='cache/smoke.pt'
                torch.save(m.state_dict(),path)
                twin=new(env,312,enc)
                twin.load_state_dict(torch.load(path,weights_only=True))
                assert torch.equal(m(p),twin(p))
            for j in ((0,1,2,4,8,16) if env=='two' else (0,1,4,8,16)):
                m.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    l=m.trainloss(16,j)
                l.backward()
                assert torch.isfinite(l) and all(torch.isfinite(a.grad).all() for a in m.parameters())
            r=dict(env=env,enc=enc,seq=p.shape[1],params=sum(a.numel() for a in m.parameters()),prefix=err,cache=delta)
            print(r,flush=True)
            rec.append(r)
            del m,twin
    return rec
def leakage():
    rows=[]
    for env,k in [('two',1),('cont',2),('bank',2),('fixed',2),('alt',2)]:
        h,y,t,phi=sample(env,32768,8,('quality',env),k)
        d=direction(phi)
        # Same-label targets: changed orientation of hidden block with independent Gaussian residual.
        assert np.allclose(rot(y,-d),-rot(y,d))
        a=np.cov(np.c_[y,h[:,0]].T)
        cross=np.abs(a[:k,k:]).max()
        varerr=np.abs(a.diagonal()-1.25).max()
        s=sufficient(h)
        post=mean_dir(s[:100],env)
        conv=np.max(np.abs(post-mean_dir(s[:100],env,2048)))
        align=np.mean((s*d).sum(1))*(1.25**2-.8**2)/.8/8/k
        assert cross<.045 and varerr<.045 and abs(align-.8)<.035 and conv<.0001
        corr=0
        if env!='fixed':
            feats=np.concatenate([y,y**2,y[:,0:1]*y[:,-1:]],axis=1)
            corr=max(abs(np.corrcoef(xx,dd)[0,1]) for xx in feats.T for dd in d.T if dd.std()>.001)
            assert corr<.035
        # Independently test GPU-generated conditional sampler. No hidden environment is passed to model.
        hh,yy,tt,qq=(z.cpu().numpy() for z in online(env,32768,8))
        coverr=np.max(np.abs(np.var(np.c_[hh[:,0],yy],axis=0)-1.25))
        risk0=float(np.mean(tt**2))
        assert coverr<.05 and abs(risk0-1)<.05
        rows.append(dict(env=env,cross=cross,varerr=varerr,corr=corr,conv=conv,align=align,gpu_var=coverr,gpu_target=risk0))
    return rows
rec=check()
rows=leakage()
import platform,scipy
r=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,cuda=torch.version.cuda,bf16=torch.cuda.is_bf16_supported(),models=rec,data=rows,seconds=time.perf_counter()-start)
save('analysis/smoke.json',r)
s=f"""# 阶段 0B　生成器与因果隔离

{r['device']}，驱动见 [硬件记录](../logs/device.csv)。PyTorch {r['torch']}，CUDA {r['cuda']}，Python {r['python']}。共 {r['seconds']:.2f} 秒。

所有模型在 J = 0 和各入选历史长度均通过 BF16 前后向及权重重载检查。历史与目标分别采样，任务标记与掩码仅由维度、长度和角色决定。改变目标标签和查询后历史输入逐元素相同。主模型在查询位置将标签置零，多任务对照仅接收前一位置的标签。表中误差比较单独前缀与整段因果执行，缓存列比较分段与整段预测。

| 组 | 编码 | J=8 长度 | 参数 | 前缀最大误差 | 缓存预测误差 |
|---|---|---:|---:|---:|---:|
"""
for m in rec:s+=f"| {m['env']} | {m['enc']} | {m['seq']} | {m['params']} | {m['prefix']:.2g} | {m['cache'] if m['cache']!=None else '不移植'} |\n"
s+="""
每组 32768 个任务，目标与历史的经验交叉协方差应接近零。比较目标一、二阶统计量与方向的最大绝对相关。固定环境不定义相关。限域积分在 100 个历史上比较每段 256 点与 2048 点。GPU 训练使用等价的条件高斯采样，CPU 评估从独立潜变量加观测噪声构造。

| 组 | 最大交叉协方差 | 目标与方向相关 | 旋转对齐协方差，理论 0.8 | 积分差 | GPU 目标二阶矩 |
|---|---:|---:|---:|---:|---:|
"""
for a in rows:s+=f"| {a['env']} | {a['cross']:.4f} | {a['corr'] if a['env']!='fixed' else '无变异'} | {a['align']:.4f} | {a['conv']:.2g} | {a['gpu_target']:.4f} |\n"
report('00b_Isolation',s+'\n独立正态样本下相关系数的单项 95% 零假设范围约为 ±0.0108，多个相关量的最大值可更大。有限样本诊断不能排除一切捷径。结构隔离来自编码器接口和因果掩码。\n\n[完整检查记录](../analysis/smoke.json) · [参考曲线](../figures/appendix.png)')
