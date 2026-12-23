from stats_core import *
a,b=[read('analysis/'+n+'_sanity.json') for n in ['oracle','rotation']]
t=sum(read('analysis/'+n+'_sanity_time.json')['seconds'] for n in ['oracle','rotation'])
two=np.array([[r[k] for k in ('history_tasks','hierarchical_bayes_MSE','hard_two_rule_selector_MSE','flipped_history_MSE','SE')] for r in a['rows']])
four=np.array([list(r.values()) for r in b['rows']])
assert np.allclose(two[:,1:4],[[1.0026]*3,[.8407,1.0613,1.4879],[.7333,.8611,1.8078],[.6107,.6603,2.1712],[.5223,.5338,2.4314],[.4896,.4907,2.5286],[.4868,.4868,2.5379]],atol=.000051,rtol=0)
assert np.allclose(four[:,1:3],[[.8115,.8291],[.6038,.6995],[.5342,.6941],[.5048,.7172]],atol=.000051,rtol=0)
assert np.allclose(four[:,3],[.205,.747,.943,.997],atol=.00051,rtol=0)
plt=plotter()
f,ax=plt.subplots(1,2,figsize=(9,3.3))
for i,label in enumerate(['Bayes','Hard selection','Flipped history']):
    ax[0].plot(range(7),two[:,i+1],'o-',label=label)
ax[0].set(xticks=range(7),xticklabels=two[:,0].astype(int),xlabel='History tasks',ylabel='MSE',title='2D paired worlds')
ax[0].legend(fontsize=8)
ax[1].plot(four[:,0],100*four[:,3],'o-')
ax[1].set(xticks=four[:,0],xlabel='History tasks',ylabel='Reference above bank (%)',title='4D probe at 45 degrees',ylim=(0,105))
figsave(plt,'appendix')
s=f"""# 阶段 0A　附录解析复核

两份附录在 CPU 上合计运行 {t:.2f} 秒。逐项核对 21 个二维风险、8 个四维风险和 4 个越界比例，全部落在原表舍入误差内。已知环境的经验 MSE 为 {a['known_environment_oracle_MSE_empirical']:.6f}，理论值为 0.488。确信错误环境的经验风险为 {a['known_wrong_environment_MSE_empirical']:.6f}，理论值为 2.536。

## 二维回归

种子 20261111，每行 10 万组，区间用任务损失标准误构造 95% 正态近似。同一目标在不同历史长度下重复使用，行间相关。

| J | 有限历史贝叶斯 MSE [95% CI] | 硬选择 | 错误历史 |
|---:|---:|---:|---:|
"""
for j,m,h,w,se in two:s+=f'| {int(j)} | {fmt([m,m-1.96*se,m+1.96*se])} | {h:.4f} | {w:.4f} |\n'
s+="""
## 四维旋转

种子 20261112，45° 下每行 2 万组，越界率采用 95% Wilson 区间。每行前五组的全圆闭式和 8192 点积分在 1e−10 内一致。

| J | 全圆先验 MSE | 四角后验混合 MSE | 参考越界比例 [95% CI] |
|---:|---:|---:|---:|
"""
for j,m,h,p in four:
    n=20000
    z=1.96
    c=(p+z*z/(2*n))/(1+z*z/n)
    d=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    s+=f'| {int(j)} | {m:.4f} | {h:.4f} | {fmt([p,c-d,c+d],5)} |\n'
report('00a_CPU',s+"""
![复核曲线](../figures/appendix.png)

历史增加后，参考解与四角库在指定探针上可区分。这一结果仅验证数据和参考解。后续神经网络使用独立随机流。

[二维原始结果](../analysis/oracle_sanity.json) · [四维原始结果](../analysis/rotation_sanity.json)
""")
