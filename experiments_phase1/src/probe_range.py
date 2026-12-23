"""Reference-only resolution study, independent keys, no network calls."""
from uncertainty import *
from task import *
start=time.perf_counter()
Js=[1,4,8,16,32,64,128,256]
probes={'K4':(45.,45.),'K8':(22.5,22.5),'K16':(11.25,11.25),'S135':(135.,30.),'S315':(315.,30.)}
N=4096
path=Path('analysis/resolution')
path.mkdir(exist_ok=True)
rows=[]
for label,(angle,delta) in probes.items():
    bound=A*np.cos(np.deg2rad(delta))
    for j in Js:
        p=path/f'{label}_{j}.npz'
        if not p.exists():
            parts=[]
            for block in range(4):
                h,_,_,phi=sample(angle,N//4,j,('probe_reference_only',label,j,block))
                d=direction(phi)
                suff=sufficient(h)
                full=A*(mean_dir(suff,'wide')*d).sum(-1)
                train=A*(mean_dir(suff,'cont')*d).sum(-1)
                if label.startswith('S'):
                    assert np.max(train)<=bound+1e-10
                    # The support endpoints attain the common 30-degree bound, independently of the quadrature.
                    assert np.allclose([A*np.dot(direction(np.deg2rad(angle+u)),d[0]) for u in [-30,30]],bound)
                parts.append(np.stack((full,train),-1))
            atomic_npz(p,values=np.concatenate(parts))
        full,train=np.load(p)['values'].T
        main=train if label.startswith('K') else full
        data={'primary':main-bound,'wide':full-bound,'train':train-bound,'rate':(main>bound+.0001).astype(float)}
        ci=summarise(data,seed=uid('analytic',label,j))
        rows.append(dict(label=label,angle=angle,j=j,n=N,bound=bound,known=A,primary_gap=ci['primary'][0],lo=ci['primary'][1],hi=ci['primary'][2],wide_gap=ci['wide'][0],train_gap=ci['train'][0],train_max=train.max(),over=ci['rate'][0],over_lo=ci['rate'][1],over_hi=ci['rate'][2]))
    print(label,[(r['j'],round(r['primary_gap'],5)) for r in rows if r['label']==label],flush=True)
compile_table('analysis/probe_range.csv',rows)
plt=plotter()
fig,axs=plt.subplots(1,2,figsize=(10,3.8))
for name in probes:
    z=[r for r in rows if r['label']==name]
    for a,key in zip(axs,['primary_gap','over']):
        a.plot(range(len(Js)),[r[key] for r in z],marker='o',ms=4,label=name,linestyle='--' if name=='S315' else '-')
        a.set_xticks(range(len(Js)),Js)
        a.set_xlabel('History tasks')
        a.axvspan(3.5,7.1,color='#8895a2',alpha=.10,zorder=-2)
axs[0].axhline(0,ls=':',color='k',lw=1.2)
axs[0].set_ylabel('Reference minus convex upper bound')
axs[0].set_title('Mean signed gap')
axs[1].set_ylabel('Share of fresh histories')
axs[1].set_title('Reference above bound by > 0.0001')
axs[1].legend(fontsize=8,loc='lower right')
figsave(plt,'probe_range')
mins={key:next((r['j'] for r in rows if r['label']==key and r['lo']>.0001),None) for key in probes}
sec=time.perf_counter()-start
save('analysis/probe_range.json',dict(rows=rows,seconds=sec,first_positive=mins))
s="""# 实验 2 前置核验　探针能区分多密的规则库

每个角度和 J 使用 4096 组全新的校准历史，独立于神经模型测试。查询隐藏块第一坐标，给定单位标签向量 (cos φ, sin φ)。4、8、16 角库的逐点包络上界为 0.64 cos(π/K)。对 135° 和 315°，原连续训练支持集的最近角度相距 30°，任何训练角度凸混合均不超过 0.55426。

表中前三项以限域连续训练先验的有限历史参考作为主参考，后两项以全圆均匀先验作为主参考。已知环境预测始终为 0.64。正向缺口等于参考预测减去包络上界。区间为分历史配对 bootstrap 5000 次的逐点 95% 区间。

| 探针 | J | 上界 | 主参考缺口 [95% CI] | 全圆缺口 | 训练先验缺口 | 主参考越界比例 |
|---|---:|---:|---:|---:|---:|---:|
"""
for r in rows:
    if r['j'] in [8,16]:
        s+=f"| {r['label']} | {r['j']} | {r['bound']:.5f} | {fmt([r['primary_gap'],r['lo'],r['hi']],5)} | {r['wide_gap']:.5f} | {r['train_gap']:.5f} | {r['over']:.1%} |\n"
s+="""
![探针分辨率](../figures/probe_range.png)

## 有限历史的影响

以下是已检查的 J 中，主参考平均缺口的 95% 区间下界首次超过 0.0001 的长度。只作为分辨范围诊断，未搜索新的测试角度。

"""
for label,n in mins.items():s+=f"- {label}　{n if n is not None else '在检查范围内未达到'}\n"
report('02a_Probe_Resolution',s+f"""
全圆后验的均值长度为 I₁(κ)/I₀(κ)。有限历史会使长度缩短，角度估计误差也会减小沿探针方向的分量。平均缺口为负时仍可能存在部分可辨别历史。OOD 区域的训练先验预测均未超过理论上界。全圆参考掌握不同先验知识，其优势不能全部归因于模型推断不足。

灰色区域 J > 16 只用于参考解分辨率核验。没有从长历史参考结果推断神经模型表现。本次 CPU 用时 {sec:.1f} 秒。[完整数据](../analysis/probe_range.csv) · [原始参考预测](../analysis/resolution/)
""")
