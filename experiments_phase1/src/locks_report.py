"""Calibration-only report. Prevent formal E3 data from selecting an intervention or branch."""
from uncertainty import *
from eval_sets import seeds
lock=read('analysis/locations.json')
decision=read('analysis/branch.json')
raw=[]
for seed in seeds:
    d=Path(f'artifacts/cont-{seed}-B')
    z=read(d/'progress.json')
    b=np.load(d/'validation_spec.npz')
    r=np.load(d/'val_12000.npz')
    ci=boot_ratio(b['base']-r['loss'],b['base']-b['bayes'])
    raw.append(dict(seed=seed,seconds=z['gpu_s'],eta=ci,risk=z['history'][-1]['val'],record=lock[str(seed)]['result'],dev=decision['by_seed'][str(seed)]['metrics'],history=z['history']))
plt=plotter()
fig,ax=plt.subplots(1,3,figsize=(12,3.5))
for row in raw:
    hist=row['history']
    sx=[e['step']/1000 for e in hist]
    name=str(row['seed'])
    ax[0].plot(sx,[e['eta'] for e in hist],label=name)
    ax[1].plot(range(1,7),[row['record']['calibration_scores'][f'layer{i}'] for i in range(6)],'o-',label=name)
ax[0].set(title='Continuous ID validation',xlabel='Optimizer steps (thousands)',ylabel='History gain ratio')
ax[0].legend(fontsize=8)
ax[1].set(title='Single-layer cache swaps',xlabel='Layer (one-based)',ylabel='Calibration distance reduction')
x=np.arange(3)
for i,key in enumerate(['bias','info']):
    v=np.array([z['dev'][key] for z in raw])
    ax[2].bar(x+(i-.5)*.35,v[:,0],width=.35,label=['Response','Information'][i],yerr=np.vstack([v[:,0]-v[:,1],v[:,2]-v[:,0]]),capsize=2)
ax[2].set(xticks=x,xticklabels=seeds,title='Held-out development strips',xlabel='Training seed',ylabel='Squared error per coordinate')
ax[2].legend(fontsize=8)
figsave(plt,'calibration4')
cc=decision['choice']
s=f"""# 四维连续组　校准冻结与分支选择

冻结点为每个种子第 12000 步。J = 8，每次更新 256 个任务组，样本数每种子 307.2 万。表中验证 η 来自 2048 个共同历史与目标，95% 区间按独立任务组配对重采样 5000 次。仅用于检查 ID 收益。三个模型训练总计 {sum(a['seconds'] for a in raw):.1f} 秒。

| 种子 | 验证风险 | 验证 η [95%] | 校准选中的干预 | 作用范围 | 校准耗时 |
|---|---:|---:|---|---:|---:|
"""
for r in raw:
    loc=r['record']
    winner=loc['selected']
    coverage=f"{loc['support'][winner]:.1%}" if winner in loc['support'] else winner
    s+=f"| {r['seed']} | {r['risk']:.5f} | {fmt(r['eta'])} | {winner} | {coverage} | {loc['seconds']:.1f} 秒 |\n"
s+="""
干预代码采用从 0 开始的层索引。例如 block1+3 表示第 2–4 层连续三层的全部历史缓存。作用范围按 KV 坐标数计算。模型不设摘要瓶颈。第 1 层在任务内使用因果掩码，目标在这一层仅能访问固定的历史结束标记，故替换整段第 1 层缓存仅作结构阴性对照。

1024 组历史拟合低秩基，另取 160 对历史，每对 4 个新目标做定位。选择标准是移植后与供体的去截距响应距离下降最多。完整缓存对照不参与选择。单层、单头、位置和子空间均保留至独立评测。

![开发集诊断](../figures/calibration4.png)

## 只选择一项深入实验

开发集使用原始两个缺口的外侧四条 15° 带，共 8192 个独立任务组。每个种子使用相同的目标和历史。归因使用仅在这些开发角度均匀分布的条件均值，向模型提供的输入不包含这个先验。表中差值为响应偏差减去信息不足。

| 种子 | 响应偏差 | 信息不足 | 配对差值 [95%] |
|---|---:|---:|---:|
"""
for z in raw:s+=f"| {z['seed']} | {fmt(z['dev']['bias'])} | {fmt(z['dev']['info'])} | {fmt(z['dev']['diff'])} |\n"
ex='各个种子的响应偏差均高于信息损失，采用等预算四缺口验证。' if cc=='A' else '三个种子没有一致满足预设不等式，采用嵌套历史信息量验证。'
report('02b_Calibration',s+f"""
已锁定分支 **{cc}**。{ex} 最终角度区间与以上开发角度不重叠。分支选择不证明差异有因果来源。正式结果见实验 3、4 和深入报告。

[模型与干预哈希](../analysis/locations.json) · [分支选择](../analysis/branch.json) · [统计预设](../configs/analysis_protocol.json) · [训练日志](../logs/trainB_cont.log)
""")
