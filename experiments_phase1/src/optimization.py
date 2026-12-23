"""Validation report from the training log. Requires no test data."""
from uncertainty import *
c=read('configs/roundB.json')
ss=c['seeds']
v=read('analysis/e1_gate_B.json')
b=read('analysis/benchB_two_256.json')
q=read('analysis/restartB.json')
plt=plotter()
fig,ax=plt.subplots(1,3,figsize=(12,3.4))
stats=[]
for seed,record in zip(ss,v['checkpoints']):
    p=Path(f'artifacts/two-{seed}-B')
    meta=read(p/'progress.json')
    hist=meta['history']
    rate=np.array([a['lr'] for a in hist])
    clips=np.array([a['clip_frac'] for a in hist])
    old=np.array([a['would_clip_1'] for a in hist])
    xs=np.array([a['step'] for a in hist])/1000
    bases=np.load(p/'validation_spec.npz')
    pred=np.load(p/f"val_{record['step']:05d}.npz")['loss']
    risk=batched(pred)[0]
    eta=boot_ratio(bases['base']-pred,bases['base']-bases['bayes'])
    stats.append(dict(seed=seed,step=record['step'],risk=risk,eta=eta,old=old.mean(),clip=clips.mean(),end=hist[-1]['eta'],peak=max(r['peak_GB'] for r in hist),s=meta['gpu_s']))
    if seed==ss[0]:ax[0].plot(np.r_[0,xs],np.r_[0,rate*1e4],lw=2.6)
    ax[1].plot(xs,clips*100,label=str(seed))
    ax[2].plot(xs,[a['eta'] for a in hist],label=str(seed))
ax[0].set(ylabel='Learning rate (x 1e-4)',title='Warmup, plateau, cosine',ylim=(0,5.5))
ax[1].set(ylabel='Clipped updates (%)',title='Global gradient norm > 2')
ax[2].set(ylabel='History gain ratio',title='J = 8, validation only',ylim=(-.05,1.1))
ax[2].axhline(.7,ls='--',lw=1,color='#763a55')
for a in ax:a.set(xlabel='Optimizer updates (thousands)',xticks=[0,5,10,15,20])
ax[1].legend(fontsize=8)
ax[2].legend(loc='center right',fontsize=8)
figsave(plt,'optimization')
save('analysis/optimization.json',dict(seeds=stats,gate=v))
s=f"""# 实验 1　方案 B 的独立验证门槛复核

三种子 η 为 **{fmt(v['eta'])}**，门槛 0.7 {'通过' if v['passed'] else '未通过'}。旧配置与第二轮的验证均值为 0.3298 和 0.6532。每个种子从头训练，保留所有种子。使用同一组 2048 个验证任务选取与有限历史贝叶斯预测均方差最小的检查点。风险下降分母为 {fmt(v['gain'])}。

| 种子 | 所选步 | 验证 MSE [95%] | η [95%] | 末步 η | 范数 >1 | 实际裁剪 >2 | 峰值 GB | 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for a in stats:
    s+=f"| {a['seed']} | {a['step']} | {fmt(a['risk'])} | {fmt(a['eta'])} | {a['end']:.4f} | {a['old']:.1%} | {a['clip']:.1%} | {a['peak']:.2f} | {a['s']:.1f} |\n"
report('01a_Optimization',s+f"""
![平台与裁剪](../figures/optimization.png)

## 改动与可复现性

- 预热 500 步，最高学习率 0.0005，维持至 13000 步，最后降至 0.00003。二维有效批量和微批量均为 256。每个种子 20000 步，共 512 万个任务组。上一轮每种子约 102 万个任务组。
- AdamW 对矩阵施加 0.01 权重衰减。偏置、位置编码和 LayerNorm 不衰减。恢复残差支路权重初始化标准差 0.02，输入投影标准差保持 0.06。裁剪前梯度范数按更新保存。超过 1 的比例只描述本轮轨迹，不能代替另一个优化实验。
- 另用独立基准种子，100 次预热后测量 1000 步，平均 {b['mean']*1000:.2f} ms，吞吐 {b['throughput']:.0f} 任务/秒，显存峰值 {b['peak_GB']:.2f} GB。阈值 1 和 2 分别覆盖 {b['would_clip_1']:.1%}、{b['clip_frac']:.1%}。中断后重新创建优化器和 CUDA Graph，下一步参数差的最大值为 {q['param_max']:.2g}，损失与梯度范数的最大差为 {q['trace_max']:.2g}。
- 三种子训练共 {sum(a['s'] for a in stats):.1f} 秒。95% 区间采用 5000 次任务组配对 bootstrap，并以检查点已经选定为条件。不同种子共享验证集。因选择检查点也用了这批任务，区间不校正模型选择偏差。η 可因有限抽样略高于 1。此次同时改变了样本量、日程、初始化和梯度处理，不能认定某一改动单独有效。

[预设](../configs/roundB.json) · [优化器分组和微基准](../analysis/benchB_two_256.json) · [逐种子结果](../analysis/optimization.json) · [旧配置熔断记录](01_Validation_HOLD.md)
""")
