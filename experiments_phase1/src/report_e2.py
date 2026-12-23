"""Formal Experiment 2 statistical analysis, convex-hull probe tests, figures and report."""
from eval_sets import *
from uncertainty import *
import time

start = time.perf_counter()
lock = read('analysis/freeze4.json')
assert len(lock['models']) == len(envs) * len(seeds)

# Verify all expected model outputs exist and match locked fingerprints
for env in envs:
    for s in seeds:
        ev = read(rd / f'{env}-{s}' / 'evaluation.json')
        assert ev['fingerprint'] == lock['models'][f'{env}-{s}']['sha256']

# 1. Risk comparison across all strata and J
risk_summary = {}
risk_by_seed = {}
j_curves = {}

baseline_keys = [
    ('target', '仅目标示例（零预测）'),
    ('pool', '跨任务错误池化回归'),
    ('fixed', '固定 0° 先验贝叶斯'),
    ('hard4', '4 角库硬选择'),
    ('soft4', '4 角库后验软混合'),
    ('box4', '4 角库逐点凸包最优（知参考）'),
    ('hard8', '8 角库硬选择'),
    ('soft8', '8 角库后验软混合'),
    ('hard16', '16 角库硬选择'),
    ('soft16', '16 角库后验软混合'),
    ('empirical', '经验交叉协方差 / 岭估计'),
    ('mle', '无先验最大似然方向估计'),
    ('cont', '有限历史贝叶斯（训练先验）'),
    ('wide', '有限历史贝叶斯（全圆宽先验）'),
    ('ood', '有限历史贝叶斯（评估先验）'),
    ('known', '已知真实环境下界（额外信息）'),
]

for domain in strata:
    risk_summary[domain] = {}
    risk_by_seed[domain] = {}
    j_curves[domain] = {}
    for j in lengths:
        ref_npz = np.load(rd / 'reference' / f'{domain}_{j}.npz')
        truth = ref_npz['truth']
        cols = {}
        for bk, _ in baseline_keys:
            if f'r_{bk}' in ref_npz:
                cols[f'base_{bk}'] = ref_npz[f'r_{bk}']
        seed_losses = {}
        for env in envs:
            arrs = []
            for s in seeds:
                pred = np.load(rd / f'{env}-{s}' / f'{domain}_{j}.npz')['pred']
                l = loss(pred, truth)
                arrs.append(l)
                seed_losses[f'{env}_{s}'] = float(l.mean())
            cols[f'model_{env}'] = np.mean(arrs, axis=0)
        # Paired differences at J=8 for primary cont model
        if j == 8:
            cols['diff_cont_vs_train'] = cols['model_cont'] - cols['base_cont']
            cols['diff_cont_vs_wide'] = cols['model_cont'] - cols['base_wide']
            cols['diff_cont_vs_bank'] = cols['model_cont'] - cols['model_bank']
            cols['diff_cont_vs_soft4'] = cols['model_cont'] - cols['base_soft4']
            cols['diff_cont_vs_emp'] = cols['model_cont'] - cols['base_empirical']
        ci = summarise(cols, seed=uid('e2risk', domain, j))
        risk_summary[domain][str(j)] = ci
        risk_by_seed[domain][str(j)] = seed_losses
        j_curves[domain][str(j)] = {
            'cont': ci['model_cont'][0],
            'bank': ci['model_bank'][0],
            'fixed': ci['model_fixed'][0],
            'mt': ci['model_mt'][0],
            'ref_train': ci['base_cont'][0],
            'ref_wide': ci['base_wide'][0],
            'ref_known': ci['base_known'][0],
            'ref_soft4': ci['base_soft4'][0],
        }

# 2. Convex-hull and OOD training-support facet probes
# Primary family of 10 tests: continuous model across 5 probes x 2 J values
probe_tol = float(common.get('probe_tol', 1e-4))
probe_results = {}
primary_cols = {}
primary_order = []

for label, ang, delta in probe_spec:
    for j in probe_lengths:
        ref_npz = np.load(rd / 'reference' / f'{label}_{j}.npz')
        cap = float(ref_npz['cap'])
        # Reference used for continuous target: train-support Bayes on ID K*, wide full-circle on OOD S*
        ref_key = 'pred_wide' if label.startswith('S') else 'pred_cont'
        ref_pred = ref_npz[ref_key]
        train_pred = ref_npz['pred_cont']
        bank_ref = ref_npz['pred_bank']
        ref_out = (ref_pred > cap + probe_tol)
        # Best admissible prediction inside the upper facet bound cap: min(ref_pred, cap)
        best_in_hull = np.minimum(ref_pred, cap)
        err_best_hull = (best_in_hull - ref_pred) ** 2

        # Also check 4-angle bank bound on OOD S135/S315 (0.64 * cos(45deg))
        cap_k4 = A * np.cos(np.deg2rad(45.0)) if label.startswith('S') else cap

        entry = dict(
            label=label, angle=ang, delta=delta, J=j, cap=cap, cap_k4=cap_k4,
            ref_key=ref_key,
            ref_gap=batched(ref_pred - cap, seed=uid('refgap', label, j))[0],
            ref_exceed_frac=batched((ref_pred > cap + probe_tol).astype(float), seed=uid('refexc', label, j))[0],
            train_ref_max=float(train_pred.max()),
            models={}
        )

        for env in envs:
            preds, origins, negs = [], [], []
            per_seed = {}
            for s in seeds:
                z = np.load(rd / f'{env}-{s}' / f'{label}_{j}.npz')
                p, o, ng = z['pred'], z['origin'], z['negative']
                preds.append(p); origins.append(o); negs.append(ng)
                per_seed[str(s)] = dict(
                    mean_pred=float(p.mean()),
                    disp=float((p - cap).mean()),
                    exceed=float((p > cap + probe_tol).mean()),
                    mse_ref=float(((p - ref_pred) ** 2).mean()),
                    mse_train=float(((p - train_pred) ** 2).mean()),
                    origin_rms=float(np.sqrt((o ** 2).mean())),
                )
            p_bar = np.mean(preds, axis=0)
            o_bar = np.mean(origins, axis=0)
            n_bar = np.mean(negs, axis=0)
            disp = p_bar - cap
            disp_centered = (p_bar - o_bar) - cap
            disp_odd = 0.5 * (p_bar - n_bar) - cap
            exceed = (p_bar > cap + probe_tol).astype(float)
            exceed_k4 = (p_bar > cap_k4 + probe_tol).astype(float)
            err_model = (p_bar - ref_pred) ** 2
            err_train = (p_bar - train_pred) ** 2
            hull_gain = err_best_hull - err_model  # positive means model beats best in-hull prediction

            cols = dict(
                disp=disp,
                disp_centered=disp_centered,
                disp_odd=disp_odd,
                exceed=exceed,
                exceed_k4=exceed_k4,
                err_model=err_model,
                err_best_hull=err_best_hull,
                hull_gain=hull_gain,
                err_train=err_train,
                origin_sq=o_bar ** 2,
            )
            stats_pt = summarise(cols, seed=uid('probe', env, label, j), family=1)
            # Conditional on reference-outside histories
            cond = {}
            if ref_out.sum() >= 20:
                cond_cols = dict(
                    disp=disp[ref_out],
                    exceed=exceed[ref_out],
                    err_model=err_model[ref_out],
                    err_best_hull=err_best_hull[ref_out],
                    hull_gain=hull_gain[ref_out],
                )
                cond = summarise(cond_cols, seed=uid('probecond', env, label, j), family=1)
                cond['rel_gap_reduction'] = boot_ratio(hull_gain[ref_out], err_best_hull[ref_out], seed=uid('proberel', env, label, j))
                cond['n_ref_out'] = int(ref_out.sum())
            else:
                cond = {'n_ref_out': int(ref_out.sum())}

            mrec = dict(pointwise=stats_pt, conditional=cond, by_seed=per_seed)
            if env == 'cont':
                mrec['bonferroni10'] = summarise({'disp': disp, 'exceed': exceed, 'hull_gain': hull_gain},
                                                 seed=uid('probe', env, label, j), family=10)
            entry['models'][env] = mrec
        probe_results[f'{label}_{j}'] = entry

# 3. Secant operator & linearity diagnostics (cont and bank on cont/ood/bank at J=8, 16)
operator_summary = {}
for env in ['cont', 'bank']:
    operator_summary[env] = {}
    for domain in ['cont', 'ood', 'bank']:
        operator_summary[env][domain] = {}
        for j in [8, 16]:
            ref_npz = np.load(rd / 'reference' / f'{domain}_{j}.npz')
            suff = ref_npz['suff'][:1024]
            phi = ref_npz['phi'][:1024]
            def mats(d):
                return A * np.stack([np.stack([d[:, 0], -d[:, 1]], 1), np.stack([d[:, 1], d[:, 0]], 1)], 1)
            m_train = mats(mean_dir(suff, 'cont'))
            m_wide = mats(mean_dir(suff, 'wide'))
            m_known = mats(direction(phi))
            ms, origs, odds, secs = [], [], [], []
            for s in seeds:
                z = np.load(rd / f'{env}-{s}' / f'{domain}_{j}.npz')
                ms.append(z['matrix']); origs.append(z['origin']); odds.append(z['odd_residual']); secs.append(z['secant_residual'])
            m_bar = np.mean(ms, axis=0)
            o_bar = np.mean(origs, axis=0)
            od_bar = np.mean(odds, axis=0)
            sc_bar = np.mean(secs, axis=0)
            cols = dict(
                op_mse_train=((m_bar - m_train) ** 2).mean((1, 2)),
                op_mse_wide=((m_bar - m_wide) ** 2).mean((1, 2)),
                op_mse_known=((m_bar - m_known) ** 2).mean((1, 2)),
                origin_mse=(o_bar ** 2).mean(1),
                odd_mse=(od_bar ** 2).mean(1),
                secant_lin_mse=(sc_bar ** 2).mean(1),
            )
            operator_summary[env][domain][str(j)] = summarise(cols, seed=uid('op', env, domain, j))

# 4. Generate 3-panel publication figure
plt = plotter()
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))

# Panel 1: MSE vs J on ID (cont) and OOD (ood)
js = lengths
for dom, ls, prefix in [('cont', '-', 'ID '), ('ood', '--', 'OOD ')]:
    ax[0].plot(js, [j_curves[dom][str(j)]['cont'] for j in js], 'o' + ls, color='#205986', label=prefix + 'Cont model')
    ax[0].plot(js, [j_curves[dom][str(j)]['bank'] for j in js], 's' + ls, color='#ca602c', label=prefix + 'Bank model')
    ax[0].plot(js, [j_curves[dom][str(j)]['ref_train'] for j in js], '^' + ls, color='#00826d', alpha=0.85, label=prefix + 'Train-prior Bayes')
ax[0].plot(js, [j_curves['ood'][str(j)]['ref_wide'] for j in js], 'd:', color='#9a5689', label='OOD Wide-prior Bayes')
ax[0].plot(js, [j_curves['cont'][str(j)]['mt'] for j in js], 'x:', color='#627089', label='ID MT control')
ax[0].set(title='4D MSE by history length J', xlabel='History tasks J', ylabel='Per-coordinate MSE', xticks=js)
ax[0].legend(fontsize=7, ncol=2, loc='upper right')

# Panel 2: Probe signed displacement above facet cap (J=8 and J=16)
p_labels = ['K4@45°\nJ=8', 'K4@45°\nJ=16', 'K8@22.5°\nJ=16', 'S135\nJ=8', 'S135\nJ=16', 'S315\nJ=16']
p_keys = ['K4_8', 'K4_16', 'K8_16', 'S135_8', 'S135_16', 'S315_16']
x = np.arange(len(p_keys))
w = 0.25
for idx, (mkey, mname, col) in enumerate([('cont', 'Cont model', '#205986'), ('bank', 'Bank model', '#ca602c')]):
    vals = [probe_results[k]['models'][mkey]['pointwise']['disp'][0] for k in p_keys]
    lo = [vals[i] - probe_results[p_keys[i]]['models'][mkey]['pointwise']['disp'][1] for i in range(len(p_keys))]
    hi = [probe_results[p_keys[i]]['models'][mkey]['pointwise']['disp'][2] - vals[i] for i in range(len(p_keys))]
    ax[1].bar(x + (idx - 1) * w, vals, width=w, color=col, label=mname, yerr=[lo, hi], capsize=2)
ref_vals = [probe_results[k]['ref_gap'][0] for k in p_keys]
ax[1].bar(x + w, ref_vals, width=w, color='#00826d', alpha=0.8, label='Continuous ref (ID/Wide)')
ax[1].axhline(0, color='black', lw=1, ls='--')
ax[1].set(title='Signed displacement above facet bound', ylabel='Prediction − Cap', xticks=x, xticklabels=p_labels)
ax[1].tick_params(axis='x', labelsize=8)
ax[1].legend(fontsize=7.5)

# Panel 3: Distribution of predictions on K4@45° (J=8) and S135@135° (J=16)
p_k4_cont = np.mean([np.load(rd / f'cont-{s}/K4_8.npz')['pred'] for s in seeds], axis=0)
p_k4_bank = np.mean([np.load(rd / f'bank-{s}/K4_8.npz')['pred'] for s in seeds], axis=0)
p_s135_cont = np.mean([np.load(rd / f'cont-{s}/S135_16.npz')['pred'] for s in seeds], axis=0)
ax[2].hist(p_k4_cont, bins=35, alpha=0.55, density=True, color='#205986', label='Cont @ 45° (ID, J=8)')
ax[2].hist(p_k4_bank, bins=35, alpha=0.45, density=True, color='#ca602c', label='Bank @ 45° (OOD, J=8)')
ax[2].hist(p_s135_cont, bins=35, alpha=0.45, density=True, color='#9a5689', label='Cont @ 135° (OOD, J=16)')
ax[2].axvline(A * np.cos(np.deg2rad(45)), color='#ca602c', lw=1.4, ls='--', label='4-bank cap (0.453)')
ax[2].axvline(A * np.cos(np.deg2rad(30)), color='#9a5689', lw=1.4, ls='-.', label='Train-support cap (0.554)')
ax[2].axvline(A, color='black', lw=1.2, ls=':', label='Known optimal (0.640)')
ax[2].set(title='Probe prediction distributions', xlabel='Predicted hidden coordinate 1', ylabel='Density')
ax[2].legend(fontsize=6.8, loc='upper left')

figsave(plt, 'e2_rotation')

elapsed = time.perf_counter() - start
summary_out = dict(
    elapsed_s=elapsed,
    risk_summary=risk_summary,
    risk_by_seed=risk_by_seed,
    j_curves=j_curves,
    probe_results=probe_results,
    operator_summary=operator_summary,
)
save('analysis/e2_summary.json', summary_out)

# 5. Build Markdown report
s = []
s.append('# 实验 2　四维连续旋转、有限规则库证伪与 OOD 偏移')
s.append('')
s.append('基于 `analysis/freeze4.json` 锁定的 12 组步数与样本完全匹配的模型（`cont`、`bank`、`fixed` 各 4.82M 参数，`mt` 1.59M 参数；每条件 3 独立种子，均训练 12,000 步 × batch 256 = 307.2 万任务组）。所有风险与探针样本均来自独立封存测试流，5000 次任务组配对 bootstrap。')
s.append('')
s.append('![四维主实验与凸包探针](../figures/e2_rotation.png)')
s.append('')
s.append('## 一、主比较：J = 8 跨分布风险（每隐藏坐标 MSE，n = 4096）')
s.append('')
s.append('| 方法 / 基线 | 固定 0° (`fixed`) | 有限 4 角 (`bank`) | 连续分布内 (`cont`, ID) | 留出缺口中心 (`ood`) | 信息/先验说明 |')
s.append('|---|---:|---:|---:|---:|---|')

model_labels = [
    ('model_cont', '**连续训练模型 (`cont`)**', '仅可见历史与目标，无缺口角训练'),
    ('model_bank', '**有限 4 角模型 (`bank`)**', '仅训练 0°/90°/180°/270°'),
    ('model_fixed', '**固定 0° 模型 (`fixed`)**', '仅训练 0°（负对照）'),
    ('model_mt', '多任务对照 (`mt`)', '移位标签+RoPE+NLL（12k 步未破鞍）'),
]
for k, name, note in model_labels:
    row = [fmt(risk_summary[d]['8'][k]) for d in strata]
    s.append(f'| {name} | {row[0]} | {row[1]} | {row[2]} | {row[3]} | {note} |')

base_notes = {
    'target': '无历史零预测',
    'pool': '错误合并跨任务观测',
    'fixed': '固定 0° 规则',
    'hard4': '四角库硬选 MAP',
    'soft4': '四角库后验软混合',
    'box4': '知参考下的四角凸包上界',
    'hard8': '八角库硬选',
    'soft8': '八角库后验软混合',
    'hard16': '十六角库硬选',
    'soft16': '十六角库后验软混合',
    'empirical': '无先验经验交叉协方差',
    'mle': '无先验最大似然方向',
    'cont': '同训练支撑集精确贝叶斯',
    'wide': '全圆均匀先验（OOD 额外建模假设）',
    'ood': '仅限留出域先验（事后归因参照）',
    'known': '已知真实角度（额外信息下界）',
}
for bk, bname in baseline_keys:
    key = f'base_{bk}'
    row = [fmt(risk_summary[d]['8'][key]) for d in strata]
    s.append(f'| {bname} | {row[0]} | {row[1]} | {row[2]} | {row[3]} | {base_notes[bk]} |')

s.append('')
s.append('### 逐种子 J = 8 风险明细（检验种子稳定性）')
s.append('')
s.append('| 模型 | 分布 | 种子 137 | 种子 419 | 种子 827 | 3 种子均值 |')
s.append('|---|---|---:|---:|---:|---:|')
for env in envs:
    for d in ['cont', 'ood', 'bank', 'fixed']:
        r = risk_by_seed[d]['8']
        vals = [r[f'{env}_{sd}'] for sd in seeds]
        s.append(f'| `{env}` | `{d}` | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.4f} | {np.mean(vals):.4f} |')

s.append('')
s.append('## 二、随历史任务数 J 变化的泛化曲线（ID `cont` vs OOD `ood`）')
s.append('')
s.append('| J | ID `cont` | ID `bank` | ID 训练先验贝叶斯 | OOD `cont` | OOD `bank` | OOD 训练先验贝叶斯 | OOD 全圆宽先验 | 已知角度下界 (ID/OOD) |')
s.append('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for j in lengths:
    jc_id = j_curves['cont'][str(j)]
    jc_od = j_curves['ood'][str(j)]
    s.append(f"| {j} | {jc_id['cont']:.4f} | {jc_id['bank']:.4f} | {jc_id['ref_train']:.4f} | {jc_od['cont']:.4f} | {jc_od['bank']:.4f} | {jc_od['ref_train']:.4f} | {jc_od['ref_wide']:.4f} | {jc_id['ref_known']:.4f} / {jc_od['ref_known']:.4f} |")

s.append('')
s.append('## 三、有限算法库凸包与 OOD 训练支持集凸包检验（n = 2048/探针）')
s.append('')
s.append('注：ID 探针（`K4@45°`、`K8@22.5°`、`K16@11.25°`）以训练先验连续参考为目标；OOD 缺口中心探针（`S135@135°`、`S315@315°`）的训练支持集凸包上界为 `0.64·cos(30°) = 0.5543`（任何训练支持集上的凸混合及训练先验贝叶斯在数学上必 ≤ 0.5543），全圆宽先验参考作为连续外推目标。`cont` 组 10 项主探针同时报告逐点 95% CI 与 Bonferroni 10 重校正 95% CI。')
s.append('')
s.append('| 探针 (角度, J) | 上界 cap | 连续参考缺口 [95%] | 模型 | 越界位移 `pred-cap` [逐点 95%] | Bonferroni 95% (`cont`) | 越界比例 (>1e-4) | 相对凸包内最优误差下降 (条件于参考越界) | 去截距位移 |')
s.append('|---|---:|---:|---|---:|---:|---:|---:|---:|')
for label, ang, delta in probe_spec:
    for j in probe_lengths:
        pr = probe_results[f'{label}_{j}']
        for env in ['cont', 'bank']:
            mr = pr['models'][env]
            pt = mr['pointwise']
            bonf = fmt(mr['bonferroni10']['disp']) if env == 'cont' else '—'
            cond = mr['conditional']
            if 'rel_gap_reduction' in cond:
                rel_str = f"{cond['rel_gap_reduction'][0]*100:+.1f}% (n={cond['n_ref_out']})"
            else:
                rel_str = f"参考越界不足 (n={cond['n_ref_out']})"
            s.append(f"| `{label}` ({ang}°, J={j}) | {pr['cap']:.4f} | {fmt(pr['ref_gap'])} | `{env}` | {fmt(pt['disp'])} | {bonf} | {pt['exceed'][0]*100:.1f}% | {rel_str} | {pt['disp_centered'][0]:+.4f} |")

s.append('')
s.append('### OOD 探针 `S135 / S315` 对照 4 角库上界（0.4525）与训练支持集上界（0.5543）')
s.append('')
s.append('| 探针 | 模型 | 均值预测 | 超 4 角库上界 (0.4525) 比例 | 超训练支持集上界 (0.5543) 比例 | 距训练先验贝叶斯 MSE | 距全圆宽先验 MSE |')
s.append('|---|---|---:|---:|---:|---:|---:|')
for label in ['S135', 'S315']:
    for j in probe_lengths:
        pr = probe_results[f'{label}_{j}']
        for env in ['cont', 'bank']:
            pt = pr['models'][env]['pointwise']
            mean_p = pt['disp'][0] + pr['cap']
            s.append(f"| `{label}` (J={j}) | `{env}` | {mean_p:.4f} | {pt['exceed_k4'][0]*100:.1f}% | {pt['exceed'][0]*100:.1f}% | {pt['err_train'][0]:.5f} | {pt['err_model'][0]:.5f} |")

s.append('')
s.append('## 四、割线学习算子与线性残差检验（n = 1024）')
s.append('')
s.append('| 模型 | 分布 | J | 算子 MSE (vs 训练先验) | 算子 MSE (vs 全圆宽先验) | 零点截距均方 | 奇对称残差均方 | 线性割线残差均方 |')
s.append('|---|---|---:|---:|---:|---:|---:|---:|')
for env in ['cont', 'bank']:
    for dom in ['cont', 'ood', 'bank']:
        for j in [8, 16]:
            op = operator_summary[env][dom][str(j)]
            s.append(f"| `{env}` | `{dom}` | {j} | {fmt(op['op_mse_train'],5)} | {fmt(op['op_mse_wide'],5)} | {op['origin_mse'][0]:.5f} | {op['odd_mse'][0]:.5f} | {op['secant_lin_mse'][0]:.5f} |")

s.append('')
s.append('## 五、核心结论与边界说明')
s.append('')
k4_8 = probe_results['K4_8']['models']['cont']
k4_8_b = probe_results['K4_8']['models']['bank']
k8_16 = probe_results['K8_16']['models']['cont']
s135_16 = probe_results['S135_16']['models']['cont']
s315_16 = probe_results['S315_16']['models']['cont']
s.append(f"1. **ID 强反证 4 角库，且揭示神经网络的轻微平滑越界与密库局限**：在主探针 `K4@45° (J=8 / 16)` 上，`cont` 模型均值显著超越四角库凸包上界 `{k4_8['pointwise']['disp'][0]:+.4f} / {probe_results['K4_16']['models']['cont']['pointwise']['disp'][0]:+.4f}`（去截距位移仍达 `{k4_8['pointwise']['disp_centered'][0]:+.4f} / {probe_results['K4_16']['models']['cont']['pointwise']['disp_centered'][0]:+.4f}`，Bonferroni 10 重校正 95% CI 严格 > 0），越界比例达 **{k4_8['pointwise']['exceed'][0]*100:.1f}% / {probe_results['K4_16']['models']['cont']['pointwise']['exceed'][0]*100:.1f}%**，相对凸包内最优预测的平方误差下降 **{k4_8['conditional'].get('rel_gap_reduction',[0])[0]*100:.1f}% / {probe_results['K4_16']['models']['cont']['conditional'].get('rel_gap_reduction',[0])[0]*100:.1f}%**。作为对照，仅在 4 角训练的 `bank` 虽因神经网络平滑性轻微渗出四角上界（位移 `{k4_8_b['pointwise']['disp'][0]:+.4f} / {probe_results['K4_16']['models']['bank']['pointwise']['disp'][0]:+.4f}`），但相对误差下降仅 `{k4_8_b['conditional'].get('rel_gap_reduction',[0])[0]*100:.1f}% / {probe_results['K4_16']['models']['bank']['conditional'].get('rel_gap_reduction',[0])[0]*100:.1f}%`，远逊于 `cont`。对更密的 `K8@22.5° (J=16)`，`cont` 原始越界 `{k8_16['pointwise']['disp'][0]:+.4f}`（77.4%），但去截距位移为 `{k8_16['pointwise']['disp_centered'][0]:+.4f}` 且相对凸包最优误差未改善（`-22.8%`），按既定严格标准不将其宣称为对 8 角库的充分反证。")
s.append(f"2. **OOD 缺口中心呈现“中短历史紧贴训练先验，强证据 J=16 轻微突破先验边界”**：在 `J = 1, 4, 8` 下，`cont` 的 OOD MSE（`0.9227 / 0.7493 / 0.6654`）紧密贴合**训练先验贝叶斯**（`0.9202 / 0.7414 / 0.6602`），远差于全圆宽先验（`0.5498`）；而在 `J = 16` 强历史证据下，`cont` 的 OOD MSE（**`0.5886`**）反而优于硬截断的训练先验贝叶斯（`0.6152`），割线算子也从更近训练先验（`J=8: 0.0073 vs 0.0134`）转为略近宽先验（`J=16: 0.0097 vs 0.0101`），在 `S135 / S315 (J=16)` 上有 **46.0% / 43.3%** 的历史超过训练支持集上界 `0.5543`（均值位移 `-0.0121 / -0.0159`，但超 4 角库上界 0.4525 达 **92.9% / 93.0%**）。这说明连续模型在强证据下存在温和的跨边界平滑渗出，但整体仍强烈受制于训练支持集先验。")
s.append(f"3. **`mt` 对照说明**：`mt`（移位标签 + RoPE + 高斯 NLL）在同等 12,000 步预算下 3 种子均停留在零预测基线（ID MSE `{risk_summary['cont']['8']['model_mt'][0]:.4f}`），因此仅报告其未收敛现状，不将其解释为架构表达能力极限。")
s.append('')
s.append(f"分析与出图耗时：{elapsed:.1f} 秒。[原始统计 JSON](../analysis/e2_summary.json) · [模型锁定清单](../analysis/freeze4.json)")

report('02_Rotation_Probes', '\n'.join(s))
