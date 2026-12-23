"""Two consistent worlds and the fixed-truth negative-transfer stress test."""
from net import *
from stats_core import *
from task import *
from roundb import SEEDS,logbook,Monitor
mon=Monitor()
start=time.perf_counter()
assert read('analysis/e1_gate_B.json')['passed']
out=Path('analysis/e1')
out.mkdir(exist_ok=True)
def model_path(s):return Path(f'artifacts/two-{s}-B/best.pt')
def calibration(m,s):
    h,y,t,phi=sample('two',256,8,('calibration','slope'))
    v=to(y).requires_grad_(True)
    true=torch.autograd.grad(m.both(to(h),v).sum(),v)[0].detach().cpu().numpy()
    errors={}
    for step in [.001,.003,.01,.03,.1]:
        errors[str(step)]=float(np.sqrt(np.mean((((predict(m,h,y+step)-predict(m,h,y-step))/(2*step))-true)**2)))
    return dict(step=float(min(errors,key=errors.get)),errors=errors)
def per_seed(s,eps):
    path=out/f'{s}.npz'
    if path.exists():return dict(np.load(path))
    m=loadnet(model_path(s))
    a={}
    for j in [0,1,2,4,8,16]:
        h,y,t,phi=sample('two',8192 if j==8 else 2048,j,('e1test',j))
        a['risk'+str(j)]=loss(predict(m,h,y),t)
    h,y,t,phi=sample('two',8192,8,('e1test',8))
    sign=direction(phi)[:,:1]
    reverse=h.copy()
    reverse[:,:,1]*=-1
    hyp=ref(h,y,'two')
    shuffled=h.copy()
    shuffled[:,:,1]=np.roll(h[:,:,1],1,axis=1)
    same=sample('two',len(t),8,('e1test','other'),phi=phi)[0]
    p=predict(m,h,y)
    pm=predict(m,reverse,y)
    slope=lambda x:(predict(m,x,y+eps)-predict(m,x,y-eps))/(2*eps)
    a1=slope(h)
    a2=slope(reverse)
    ab=ref(h,np.ones_like(y),'two')
    a.update(base=loss(0,t),bayes=loss(hyp,t),hard=loss(A*np.sign(ab)*y,t),wrong=loss(pm,t),world=loss(pm,-t),
             same=loss(predict(m,same,y),t),mismatch=loss(predict(m,shuffled,y),t),nohist=loss(predict(m,h[:,:0],y),t),
             intercept=predict(m,h,np.zeros_like(y))[:,0]**2,signed=((a1-a2)*sign)[:,0],
             amplitude=np.abs(a1[:,0]),reference_amp=np.abs(ab[:,0]),agreement=(a1*ab>0)[:,0]*1.,slope_err=loss(a1,ab),
             asym=loss(a1,-a2),excess=loss(p,t)-loss(hyp,t),harm=loss(pm,t)-loss(p,t))
    z=.5*y
    a['hom']=loss(p,2*predict(m,h,z))
    extra=np.random.default_rng(uid('additive')).normal(size=y.shape)*np.sqrt(Q)
    a['add']=loss(predict(m,h,y+extra),p+predict(m,h,extra))
    g=np.linspace(-2.5,2.5,21)
    plus=h[:512].copy()
    plus[:,:,1]*=sign[:512]
    minus=plus.copy()
    minus[:,:,1]*=-1
    for key,x in [('pos',plus),('neg',minus)]:
        a[key]=predict(m,np.repeat(x,len(g),axis=0),np.tile(g,len(x))[:,None]).reshape(len(x),-1)
    a['refcurve']=ref(plus,np.ones((512,1)),'two')*g
    a['grid']=g
    temp=path.with_suffix('.partial.npz')
    np.savez_compressed(temp,**a)
    os.replace(temp,path)
    mon.guard()
    return a
if not (out/'measure.json').exists():
    save(out/'measure.json',{str(s):calibration(loadnet(model_path(s)),s) for s in SEEDS})
measure=read(out/'measure.json')
data=[per_seed(s,measure[str(s)]['step']) for s in SEEDS]
budget_file=out/'gpu.json'
meter=mon.done()
if not budget_file.exists():
    save(budget_file,meter)
    logbook('exp1_evaluation',time.perf_counter()-start)
def combine(key):return np.stack([a[key] for a in data]).mean(0)
def ratio(a):return (a['base'].mean()-a['risk8'].mean())/(a['base'].mean()-a['bayes'].mean())
eta=boot(np.stack([combine('base')-combine('risk8'),combine('base')-combine('bayes')],1),ratio=True)
seed_eta=[ratio(a) for a in data]
save('analysis/e1_test_gate.json',dict(eta=eta,byseed=seed_eta,passed=bool(eta[0]>=.7)))
print('E1 TEST GATE',eta,seed_eta,flush=True)
keys=['base','nohist','bayes','hard','risk8','world','wrong','same','mismatch','harm','excess','signed','amplitude','reference_amp','agreement','slope_err','intercept','hom','add','asym']
labels=['解析无历史','模型无历史，同一批任务','有限历史贝叶斯','硬选择','模型 J=8','一致反向世界','错误历史','同环境独立前缀','跨任务打乱配对','错误历史增加 MSE','相对有限历史的额外 MSE','按真实方向对齐的斜率差','模型斜率绝对值','参考斜率绝对值','与参考斜率同号比例','斜率误差均方','零点截距均方','齐次性偏差均方','可加性偏差均方','反对称偏差均方']
x=np.stack([combine(k) for k in keys],1)
# Generate the paired bootstrap count matrix in blocks, then compute all columns together.
def matrix_ci(x):
    r=np.random.default_rng(uid('outer',len(x)))
    a=[]
    for n in range(0,5000,100):
        idx=r.integers(len(x),size=(100,len(x)))
        weights=np.bincount((idx+np.arange(100)[:,None]*len(x)).ravel(),minlength=100*len(x)).reshape(100,-1)
        a.append(weights@x/len(x))
    return np.vstack((x.mean(0),np.quantile(np.concatenate(a),[.025,.975],axis=0))).T.tolist()
ci=dict(zip(keys,matrix_ci(x)))
plt=plotter()
f,ax=plt.subplots(1,3,figsize=(12,3.6))
times=0
for s in SEEDS:
    for suffix,style in [('',':'),('-stable','--'),('-B','-')]:
        r=read(f'artifacts/two-{s}{suffix}/progress.json')
        times+=r['gpu_s']
        ax[0].plot([a['step'] for a in r['history']],[a['eta'] for a in r['history']],style,color=['#205986','#ca602c','#00826d'][SEEDS.index(s)],label=str(s) if suffix=='-B' else None)
ax[0].axhline(.7,color='black',lw=1,ls='--')
ax[0].set(title='Validation gain (solid: B)',xlabel='Updates',ylabel='Eta')
ax[0].legend(fontsize=8)
for key,l in [('pos','Positive'),('neg','Negative')]:
    g=data[0]['grid']
    arr=combine(key)
    mean=arr.mean(0)
    band=1.96*arr.std(0)/np.sqrt(len(arr))
    ax[1].plot(g,mean,label=l)
    ax[1].fill_between(g,mean-band,mean+band,alpha=.18)
    ax[1].plot(g,combine('refcurve').mean(0)*(1 if key=='pos' else -1),'k--',lw=1)
ax[1].set(title='Same target, different history',xlabel='Visible label',ylabel='Prediction')
ax[1].legend(fontsize=8)
lengths=[0,1,2,4,8,16]
curve=[]
for j in lengths:
    h,y,t,p=sample('two',8192 if j==8 else 2048,j,('e1test',j))
    curve.append([combine('risk'+str(j)).mean(),loss(ref(h,y,'two'),t).mean()])
ax[2].plot(lengths,curve,'o-')
ax[2].set(title='Risk by history length',xlabel='J',ylabel='MSE')
ax[2].legend(['Model','Finite Bayes'],fontsize=8)
figsave(plt,'e1')
seconds=time.perf_counter()-start
save('analysis/e1_results.json',dict(eta=eta,byseed=seed_eta,stats=ci,curve=curve,training_s=times,eval_s=seconds))
s=f"""# 实验 1　历史改变对目标标签的响应

J = 8 时，三种子平均风险对应的 η 为 **{fmt(eta)}**。用解析零预测在同一组测试任务上的风险作为分子与分母的共同基线，参考收益为 {ci['base'][0]-ci['bayes'][0]:.4f}。管理门槛 0.7 {'通过' if eta[0]>=.7 else '未通过'}。解析无历史总体风险为 1。

| 训练种子 | 验证所选步 | 校准差分步长 | 测试 MSE | η |
|---|---:|---:|---:|---:|
"""
for z,a,e in zip(SEEDS,data,seed_eta):
    best=min(read(f'artifacts/two-{z}-B/progress.json')['history'],key=lambda b:b['dev'])
    s+=f"| {z} | {best['step']} | {measure[str(z)]['step']} | {a['risk8'].mean():.4f} | {e:.4f} |\n"
s+="""
## 配对结果

8192 组独立历史与目标。对同一组的两种世界、各个查询、扰动和模型配对，先对三种子取平均，再按任务组做 5000 次 bootstrap。95% 区间反映固定三个模型下的测试抽样变异。曲线取上述任务中的 512 组历史扫描 21 个标签，虚线为有限历史贝叶斯。

| 指标 | 均值 [95% CI] |
|---|---:|
"""
for key,label in zip(keys,labels):s+=f'| {label} | {fmt(ci[key])} |\n'
s+='\n| J | 模型风险 | 有限历史参考 |\n|---:|---:|---:|\n'
for j,(m,b) in zip(lengths,curve):s+=f'| {j} | {m:.4f} | {b:.4f} |\n'
report('01_Paired',s+f"""
![响应曲线与训练诊断](../figures/e1.png)

保持可见目标不变时，响应的有向斜率差为 {ci['signed'][0]:.3f}，应结合幅度与任务风险判断。反转历史并同步反转真值可保持世界自洽。只反转历史使风险增加 {ci['harm'][0]:.3f}，表明错误结构会带来负迁移。二选一开关仍可解释这项实验。

最初的学习率公式在预热期提前施加幂律，峰值约 0.00175。沿同一配置延长至 16000 步后，按验证偏差选取的平均 η 为 {read('analysis/e1_gate.json')['eta']:.3f}。第二轮限制峰值至 0.00035，加强输入尺度并缩小残差支路的初始化。两项修正同时发生，不能单独归因。前两轮的验证 η 分别为 0.3298 和 0.6532，全部保留。方案 B 统一从头重训，采用有效批量 256、500 步预热、平台期至第 13000 步和余弦收尾，对偏置、LayerNorm 和位置编码关闭衰减，恢复标准残差初始化，梯度裁剪阈值设为 2。图中点线、虚线、实线分别对应初始配置、第二轮和方案 B。新配置同时改变了样本总量与优化器，无法从一条轨迹确定哪个改动起了作用。训练计时含三轮共 {times:.1f} 秒，独立评测与统计 {seconds:.1f} 秒。

[汇总](../analysis/e1_results.json) · [差分校准](../analysis/e1/measure.json) · [首轮日志](../logs/pilot.log) · [第二轮日志](../logs/stable2.log) · [方案 B 日志](../logs/trainB_two.log) · [门槛复核](01a_Optimization.md)
""")
if eta[0]<.7:raise RuntimeError('hold: test gate')
