"""Render the gate report exclusively from already persisted scalar logs."""
from stats_core import *
import itertools
def main():
    seeds=[137,419,827]
    plt=plotter()
    f,ax=plt.subplots(1,2,figsize=(10.6,4.3),sharey=True)
    f.subplots_adjust(wspace=.10)
    rows=[]
    labels=['Original schedule','Capped warmup + rescaled residuals']
    for idx,tag in enumerate(['','-stable']):
        for seed in seeds:
            d=f'artifacts/two-{seed}{tag}'
            z=read(d+'/progress.json')
            hh=z['history']
            best=min(hh,key=lambda a:a['dev'])
            rows.append(dict(config=idx,seed=seed,seconds=z['gpu_s'],peak=max(a['peak_GB'] for a in hh),last=hh[-1],best=best,folder=d))
            line=ax[idx].plot([a['step']/1000 for a in hh],[a['eta'] for a in hh],lw=1.9,label=str(seed),ls={137:'-',419:'--',827:'-.'}[seed])[0]
            ax[idx].scatter([best['step']/1000],[best['eta']],marker='o',c=line.get_color(),s=49,edgecolors='white',linewidths=1,zorder=5)
        ax[idx].axhline(.7,ls=':',color='#8c374c',lw=1.7)
        ax[idx].text(.5,.724,'Gate 0.70',fontsize=9,color='#8c374c')
        ax[idx].set(title=labels[idx],xlabel='Optimizer updates (thousands)',yticks=[0,.25,.5,.7,1],ylim=(-.12,1.10),xlim=(0,16.5))
        ax[idx].legend(loc='lower right',bbox_to_anchor=(1,.12),fontsize=9,framealpha=.95)
    ax[0].set_ylabel('History gain ratio on validation set')
    figsave(plt,'e1_gate')
    p=rows[0]['best']
    eta=np.array([a['best']['eta'] for a in rows]).reshape(2,3)
    seedres=[eta[:,i].mean(1) for i in itertools.product(range(3),repeat=3)]
    ci=np.quantile(seedres,[.025,.975],axis=0,method='inverted_cdf')
    eta_old,eta_new=eta.mean(1)
    agg=np.mean([r['best']['val'] for r in rows[3:]])
    assert abs(eta_new-read('analysis/e1_gate_stable.json')['eta'])<1e-8
    assert not read('analysis/e1_gate_stable.json')['passed']
    seconds=sum(r['seconds'] for r in rows)
    bench=sum(read(f)['seconds'] for f in Path('analysis/bench').glob('two*.json'))
    warm=sum(read(f)['seconds'] for f in Path('analysis/bench').glob('*.json'))
    first=read('artifacts/cont-137/progress.json')['gpu_s']
    needed=p['base']-.7*(p['base']-p['bayes'])
    peak=max(r['peak'] for r in rows)
    matched=np.mean([r['last']['eta'] for r in rows[3:]])
    save('analysis/hold_summary.json',dict(eta=eta,seed_bootstrap=ci,paired_seeds=seeds,validation_risk=agg,risk_cutoff=needed,training_seconds=seconds,two_benchmark_s=bench,all_benchmark_s=warm,pilot_s=first,rows=rows))
    s=f"""# 实验 1　二维校准未达到启动门槛

**阶段 I 已暂停。** 第二轮排查后，J = 8 的三种子平均验证 η 为 **{eta_new:.4f}**，低于 0.7000。种子 827 的模型风险和零预测接近。测试集保持封存。没有选择性剔除种子，也没有启动四维正式训练。

![两轮训练验证轨迹和选中检查点](../figures/e1_gate.png)

曲线每 500 步评估一次，圆点标出按验证集上模型与有限历史贝叶斯预测之间的均方差最小选取的检查点。两条近零曲线有重叠。图中虚线横标为项目门槛。

## 量化证据

共享 2048 个固定验证任务。解析无历史预测为 0，总体风险为 1，本批验证风险为 {p['base']:.6f}。有限历史贝叶斯风险为 {p['bayes']:.6f}。可实现的风险下降为 {p['base']-p['bayes']:.6f}。在这批任务上，η 达标要求平均模型 MSE 至多为 {needed:.6f}，实测 {agg:.6f}，相差 {agg-needed:.6f}。

| 配置 | 种子 | 所选步 | 验证 MSE | η | 最后一步 η | 用时，秒 |
|---|---:|---:|---:|---:|---:|---:|
"""
    for r in rows:
        b=r['best']
        s+=f"| {'原配置' if not r['config'] else '修正配置'} | [{r['seed']}](../{r['folder']}/progress.json) | {b['step']} | {b['val']:.6f} | {b['eta']:.4f} | {r['last']['eta']:.4f} | {r['seconds']:.1f} |\n"
    s+=f"""
所有模型使用相同无历史及有限历史风险，平均 η 等于三种子平均风险对应的比值。修正配置统一取最后一步的 η 为 {matched:.4f}，仍未达标。两个高分种子不能替代三个预定种子。

仅用三个已保存的种子汇总量，枚举 27 种有放回的种子重采样。原配置平均 η 为 {eta_old:.4f}，描述性 95% 百分位区间为 [{ci[0,0]:.4f}, {ci[1,0]:.4f}]。修正配置为 {eta_new:.4f}，区间为 [{ci[0,1]:.4f}, {ci[1,1]:.4f}]。样本仅三个，区间很粗。验证日志没有保存逐任务预测，停机后未运行额外推理。这些区间不能替代独立测试的分层配对 bootstrap，也不能证明总体能力不足。

## 排查记录

1. 原配置在 4000 步出现分化。沿同一优化轨迹检查 8000 和 16000 步，419 学到明显收益，137 和 827 持续接近零。排查中发现幂律衰减在预热时被放大，实际峰值约 0.00175。
2. 全部三个种子从头重跑相同 16000 步。学习率上限设为 0.00035，输入投影初始权重放大 3 倍，残差支路输出权重乘以 1/√(2L)。137 和 419 通过，827 没有稳定利用历史。两处修正同时发生，无法从这组数据判断单一原因。

训练过程没有发现非有限损失。终止信号为代码主动发出的 `RuntimeError: e1 stable gate`。触发门槛的是三种子验证均值。未测独立测试斜率、模型 J = 0 风险或因果迁移效应，不能把停机解释为这些效应不存在。

## 计算和保存情况

二维训练两轮共 96000 次更新，计时 {seconds:.1f} 秒，含二维微基准约 {(bench+seconds)/3600:.3f} GPU 小时。二维训练全卡采样峰值 {peak:.2f} GB。全阶段已记录微基准 {warm:.1f} 秒、训练 {seconds:.1f} 秒、四维试跑 {first:.1f} 秒，合计约 {(seconds+warm+first)/3600:.3f} GPU 小时。计时不含解释器启动、短 CUDA 健康检查和末次存盘尾段。

四维只运行了 500 步开发检查点。CPU 对同一前缀分段重算的最大差为 1.12 × 10⁻⁸，rank-2 接口可执行，误差恒等式残差为 5.55 × 10⁻¹⁷。三项均属流程检查。校准参考的 4 角库有向缺口均值为 0.1281，8、16 角库均值为 −0.0061、−0.0397，密库的平均缺口不足。未开启 OOD 测试。

15 个检查点经 CPU 读取和归档校验。7 个 last.pt 的优化器步数与轨迹一致，保存了 CPU 与 CUDA 随机状态和长度调度种子。未单独验证中断前后逐位一致性。[文件清单和 SHA-256](../analysis/ckpt_manifest.json) · [检查点目录](../artifacts/) · [复现说明](../README.md)

## 待决定的恢复方案

下列成本按本机二维训练实测约 2.2 ms/步估算，另留加载和验证余量。任何方案均保留原始结果与 0.7 门槛。

| 方案 | 预计新增 GPU 时间 | 收益与限制 |
|---|---:|---|
| A　允许一次统一优化器重启 | 约 0.01–0.02 小时 | 三个修正配置从最后权重重启 AdamW，统一再跑 4000 步。成本低，但 827 已长期停滞 |
| B　允许一次固定新配置的三种子复核 | 约 0.04–0.08 小时 | 统一更换归一化或初始化方案，保持数据、任务与目标损失，三种子从头运行。可以检验初始化敏感性，仍可能失败 |
| C　保持停机 | 0 | 保存现有失败记录，四维科学问题继续开放 |

[第一轮日志](../logs/pilot.log) · [第二轮日志](../logs/stable2.log) · [门槛数据](../analysis/e1_gate_stable.json) · [计算明细](../analysis/hold_summary.json) · [参考探针](../analysis/probe_gate.json) · [早期检查](../analysis/downstream_smoke.json)
"""
    report('01_Validation_HOLD',s)
if __name__=='__main__':main()
