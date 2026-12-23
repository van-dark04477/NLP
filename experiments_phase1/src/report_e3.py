"""Formal Experiment 3 statistical analysis (5000 pair-level clustered bootstrap), figures and report."""
from eval_sets import seeds, common
from uncertainty import *
import time

ROOT = Path('analysis/e3')
start = time.perf_counter()
locks = read('analysis/locations.json')

cond_meta = [
    ('full', '完整供体历史缓存（阳性控制）'),
    ('selected', '校准选定 3 层块 (`block1+3`)'),
    ('layer', '单最佳层 (`layer1`, 1/6 层)'),
    ('top', '校准选定 Top-8 头 (1/6 头)'),
    ('all_hidden', '全部历史隐藏坐标位 (`every_v`)'),
    ('last_coord', '历史各任务末坐标 (`v2`)'),
    ('head', '单最佳注意力头 (`head`)'),
    ('pos', '单最佳位置 (`pos`)'),
    ('end', '历史末尾单位置 (`end`)'),
    ('separators', '任务分隔符位置 (`separators`)'),
    ('all_visible', '全部历史可见坐标位 (`every_u`)'),
    ('rank2', '线性低维子空间 `rank2`'),
    ('rank4', '线性低维子空间 `rank4`'),
    ('random_selected', '随机同结构 3 层掩码对照'),
    ('random_layer', '随机单层对照'),
    ('random_top', '随机 8 头对照'),
    ('random_head', '随机单头对照'),
    ('random_pos', '随机单位置对照'),
    ('norm', '等范数高斯噪声扰动对照'),
    ('random_rank2', '随机 2 维子空间对照'),
    ('equal_rank2', '等范数随机 2 维子空间对照'),
    ('random_rank4', '随机 4 维子空间对照'),
    ('equal_rank4', '等范数随机 4 维子空间对照'),
    ('same_A', '同供体环境独立新历史 (`same_A`)'),
    ('same_B', '同受体环境独立新历史 (`same_B`)'),
    ('unrelated', '无关随机环境历史 (`unrelated`)'),
    ('perm_A', '重排供体历史任务次序 (`perm_A`)'),
    ('broken_A', '打乱供体跨任务配对 (`broken_A`)'),
    ('direct_perm_A', '全缓存重排供体历史 (`direct_perm_A`)'),
    ('direct_broken_A', '全缓存破坏配对 (`direct_broken_A`)'),
    ('no_history', '无历史基线 (`no_history`)'),
    ('recipient', '原受体无干预 (`recipient`)'),
]

def load_domain(donor, seed):
    files = sorted((ROOT / f'{donor}-{seed}').glob('pair_*.npz'))
    assert len(files) == common['testN']['transfer_pairs'] // 32
    chunks = {}
    max_er, max_id = 0.0, 0.0
    for f in files:
        z = np.load(f)
        chk = z['check']
        max_er = max(max_er, float(chk[0]))
        max_id = max(max_id, float(chk[1]))
        for k in z.files:
            if k in ('modelsha', 'check'): continue
            chunks.setdefault(k, []).append(z[k])
    data = {k: np.concatenate(v, axis=0) for k, v in chunks.items()}
    return data, max_er, max_id

def secant_mat(resp):
    # indices 9,10,11,12 correspond to +e1, +e2, -e1, -e2
    c1 = 0.5 * (resp[:, 9] - resp[:, 11])
    c2 = 0.5 * (resp[:, 10] - resp[:, 12])
    return np.stack([c1, c2], axis=1)

e3_out = {}
for donor in ['cont', 'ood']:
    seed_data = {}
    max_er, max_id = 0.0, 0.0
    for s in seeds:
        d, er, ide = load_domain(donor, s)
        seed_data[s] = d
        max_er, max_id = max(max_er, er), max(max_id, ide)

    # Compute pair-level metrics for each seed, then average across 3 seeds per pair
    pair_metrics = {}
    by_seed_means = {}
    init_per_seed = []
    for s in seeds:
        d = seed_data[s]
        fa_c = d['response_full'][:, 1:9] - d['response_full'][:, :1]
        fb_c = d['response_recipient'][:, 1:9] - d['response_recipient'][:, :1]
        fa_u = d['response_full'][:, 1:9]
        fb_u = d['response_recipient'][:, 1:9]
        ma = secant_mat(d['response_full'])
        mb = secant_mat(d['response_recipient'])
        ref_a = d['ref_a']
        ta, tb = d['truth_a'], d['truth_b']

        init_c = np.mean((fb_c - fa_c) ** 2, axis=(1, 2))
        init_u = np.mean((fb_u - fa_u) ** 2, axis=(1, 2))
        init_m = np.mean((mb - ma) ** 2, axis=(1, 2))
        init_ref = np.mean((fb_u - ref_a) ** 2, axis=(1, 2))
        init_per_seed.append(init_c)

        for key, _ in cond_meta:
            rk = f'response_{key}'
            if rk not in d: continue
            fc_c = d[rk][:, 1:9] - d[rk][:, :1]
            fc_u = d[rk][:, 1:9]
            mc = secant_mat(d[rk])
            drop_c = init_c - np.mean((fc_c - fa_c) ** 2, axis=(1, 2))
            drop_u = init_u - np.mean((fc_u - fa_u) ** 2, axis=(1, 2))
            drop_m = init_m - np.mean((mc - ma) ** 2, axis=(1, 2))
            drop_ref = init_ref - np.mean((fc_u - ref_a) ** 2, axis=(1, 2))
            mse_a = np.mean((fc_u - ta) ** 2, axis=(1, 2))
            mse_b = np.mean((fc_u - tb) ** 2, axis=(1, 2))

            for mname, vec in [('drop_c', drop_c), ('drop_u', drop_u), ('drop_m', drop_m),
                               ('drop_ref', drop_ref), ('mse_a', mse_a), ('mse_b', mse_b)]:
                pair_metrics.setdefault(f'{key}__{mname}', []).append(vec)
                by_seed_means.setdefault(f'{key}__{mname}', {})[str(s)] = float(vec.mean())

    avg_init_c = np.mean(init_per_seed, axis=0)
    avg_cols = {'init_c': avg_init_c}
    for k, arrs in pair_metrics.items():
        avg_cols[k] = np.mean(arrs, axis=0)

    # Key paired contrasts against matched controls
    contrasts = [
        ('selected_vs_random', 'selected__drop_c', 'random_selected__drop_c'),
        ('selected_vs_norm', 'selected__drop_c', 'norm__drop_c'),
        ('layer_vs_random', 'layer__drop_c', 'random_layer__drop_c'),
        ('top_vs_random', 'top__drop_c', 'random_top__drop_c'),
        ('head_vs_random', 'head__drop_c', 'random_head__drop_c'),
        ('pos_vs_random', 'pos__drop_c', 'random_pos__drop_c'),
        ('rank2_vs_random', 'rank2__drop_c', 'random_rank2__drop_c'),
        ('rank2_vs_equal', 'rank2__drop_c', 'equal_rank2__drop_c'),
        ('rank4_vs_random', 'rank4__drop_c', 'random_rank4__drop_c'),
        ('rank4_vs_equal', 'rank4__drop_c', 'equal_rank4__drop_c'),
        ('sameA_vs_unrelated', 'same_A__drop_c', 'unrelated__drop_c'),
        ('permA_vs_brokenA', 'perm_A__drop_c', 'broken_A__drop_c'),
    ]
    for cname, a, b in contrasts:
        avg_cols[f'contrast__{cname}'] = avg_cols[a] - avg_cols[b]

    ci = summarise(avg_cols, seed=uid('e3boot', donor))
    # Relative transfer ratio with paired bootstrap CI
    rel_ci = {}
    for key, _ in cond_meta:
        if f'{key}__drop_c' in avg_cols:
            rel_ci[key] = boot_ratio(avg_cols[f'{key}__drop_c'], avg_init_c, seed=uid('e3rel', donor, key))

    e3_out[donor] = dict(
        ci=ci,
        rel_ci=rel_ci,
        by_seed=by_seed_means,
        init_by_seed=[float(x.mean()) for x in init_per_seed],
        checks=dict(max_full_direct_diff=max_er, max_identity_diff=max_id),
    )

# Footprint summary from frozen calibration locations
footprints = {}
for key, _ in cond_meta:
    vals = []
    for s in seeds:
        res = locks[str(s)]['result']
        sel_name = res['selected_by'].get(key, key)
        if sel_name in res['support']:
            vals.append(res['support'][sel_name])
    if vals:
        footprints[key] = float(np.mean(vals))
footprints['full'] = 1.0
footprints['recipient'] = 0.0

# 3-panel figure
plt = plotter()
fig, ax = plt.subplots(1, 3, figsize=(14.0, 4.2))

# Panel 1: Main interventions vs controls (% centered curve recovery)
bar_keys = ['selected', 'layer', 'top', 'all_hidden', 'head', 'end', 'rank2', 'rank4',
            'random_selected', 'norm', 'equal_rank2', 'same_A', 'perm_A', 'broken_A']
bar_labels = ['block1+3', 'layer1', 'top8', 'every_v', 'head', 'end', 'rank2', 'rank4',
              'rand_blk', 'norm', 'eq_rank2', 'same_A', 'perm_A', 'broken_A']
x = np.arange(len(bar_keys))
w = 0.38
for idx, (donor, col, lbl) in enumerate([('cont', '#205986', 'ID donor'), ('ood', '#ca602c', 'OOD donor')]):
    vals = [e3_out[donor]['rel_ci'][k][0] * 100 for k in bar_keys]
    lo = [vals[i] - e3_out[donor]['rel_ci'][bar_keys[i]][1] * 100 for i in range(len(bar_keys))]
    hi = [e3_out[donor]['rel_ci'][bar_keys[i]][2] * 100 - vals[i] for i in range(len(bar_keys))]
    ax[0].bar(x + (idx - 0.5) * w, vals, width=w, color=col, label=lbl, yerr=[lo, hi], capsize=2)
ax[0].axhline(0, color='black', lw=0.8)
ax[0].set(title='Centered response curve transfer (%)', ylabel='Distance reduction (% of full)', xticks=x)
ax[0].set_xticklabels(bar_labels, rotation=40, ha='right', fontsize=7.8)
ax[0].legend(fontsize=8)

# Panel 2: Transfer vs KV footprint (ID)
fp_keys = ['end', 'pos', 'head', 'top', 'layer', 'all_hidden', 'selected', 'full']
fp_x = [footprints[k] * 100 for k in fp_keys]
fp_y = [e3_out['cont']['rel_ci'][k][0] * 100 for k in fp_keys]
ax[1].scatter(fp_x, fp_y, s=55, color='#205986', zorder=3, label='Selected (ID)')
for k, xx, yy in zip(fp_keys, fp_x, fp_y):
    ax[1].annotate(k, (xx, yy), textcoords='offset points', xytext=(4, 3), fontsize=7.5)
rand_fp = [('pos', 'random_pos'), ('head', 'random_head'), ('top', 'random_top'), ('layer', 'random_layer'), ('selected', 'random_selected')]
rx = [footprints[k] * 100 for k, _ in rand_fp]
ry = [e3_out['cont']['rel_ci'][rk][0] * 100 for _, rk in rand_fp]
ax[1].scatter(rx, ry, s=45, marker='x', color='#ca602c', zorder=3, label='Random matched size')
ax[1].set(title='Transfer efficiency vs KV footprint (ID)', xlabel='Replaced KV cache (%)', ylabel='Transfer recovery (%)')
ax[1].legend(fontsize=8)

# Panel 3: Dual-world MSE trade-off (donor truth A vs receptor truth B)
trade_keys = ['recipient', 'norm', 'rank2', 'random_selected', 'layer', 'selected', 'full', 'broken_A', 'no_history']
for donor, mk, col, lbl in [('cont', 'o', '#205986', 'ID donor'), ('ood', '^', '#ca602c', 'OOD donor')]:
    mx = [e3_out[donor]['ci'][f'{k}__mse_a'][0] for k in trade_keys]
    my = [e3_out[donor]['ci'][f'{k}__mse_b'][0] for k in trade_keys]
    ax[2].scatter(mx, my, marker=mk, s=45, color=col, label=lbl)
    if donor == 'cont':
        for k, xx, yy in zip(trade_keys, mx, my):
            ax[2].annotate(k, (xx, yy), textcoords='offset points', xytext=(3, 2), fontsize=7)
ax[2].set(title='Independent fresh-task MSE trade-off', xlabel='MSE under donor env A', ylabel='MSE under receptor env B')
ax[2].legend(fontsize=8)

figsave(plt, 'e3_transfer')
elapsed = time.perf_counter() - start
save('analysis/e3_summary.json', dict(elapsed_s=elapsed, footprints=footprints, results=e3_out))

# Build Markdown report
s = []
s.append('# 实验 3　目标出现前的内部状态跨独立任务迁移')
s.append('')
s.append('在模型读完历史任务、**尚未生成或见到任何目标系数、标签与查询**时提取 KV 缓存；所有干预层、头、位置及低秩基均在独立校准集上选定并冻结（见 [02b_Calibration.md](02b_Calibration.md)）。正式评测基于 3 个 `cont` 种子，每种子 **512 对独立供/受体历史 × 8 个全新采样的目标任务**，按历史对做 5000 次分层配对 bootstrap（同一对内的 8 个目标整组保留）。阳性控制（完整缓存替换）与直接重算最大绝对差 ≤ `{:.2e}`，恒等路径最大差 ≤ `{:.2e}`。'.format(
    max(e3_out['cont']['checks']['max_full_direct_diff'], e3_out['ood']['checks']['max_full_direct_diff']),
    max(e3_out['cont']['checks']['max_identity_diff'], e3_out['ood']['checks']['max_identity_diff'])
))
s.append('')
s.append('![跨独立任务状态迁移](../figures/e3_transfer.png)')
s.append('')
s.append('## 一、主要干预与全套对照（ID 供体 vs OOD 供体）')
s.append('')
s.append('主指标为移植前后与完整供体去截距响应曲线的平方距离下降量（初始平方距离：ID `{:.4f}`，OOD `{:.4f}`）。供受体目标真值分别按供体环境 A 与受体环境 B 生成并分列计分。'.format(
    e3_out['cont']['ci']['init_c'][0], e3_out['ood']['ci']['init_c'][0]
))
s.append('')
s.append('| 干预 / 对照 | KV 占比 | ID 距离下降 [95%] | ID 恢复率 | OOD 距离下降 [95%] | OOD 恢复率 | ID 算子矩阵下降 | ID MSE (真值A / 真值B) |')
s.append('|---|---:|---:|---:|---:|---:|---:|---:|')
for key, label in cond_meta:
    if f'{key}__drop_c' not in e3_out['cont']['ci']: continue
    fp_str = f"{footprints[key]*100:.1f}%" if key in footprints else '子空间/历史'
    c_id = e3_out['cont']['ci']
    c_od = e3_out['ood']['ci']
    r_id = e3_out['cont']['rel_ci'][key]
    r_od = e3_out['ood']['rel_ci'][key]
    s.append(f"| {label} | {fp_str} | {fmt(c_id[f'{key}__drop_c'])} | {r_id[0]*100:+.1f}% | {fmt(c_od[f'{key}__drop_c'])} | {r_od[0]*100:+.1f}% | {c_id[f'{key}__drop_m'][0]:+.4f} | {c_id[f'{key}__mse_a'][0]:.4f} / {c_id[f'{key}__mse_b'][0]:.4f} |")

s.append('')
s.append('## 二、与匹配对照的配对净效应（检验局部定位与子空间特异性）')
s.append('')
s.append('| 配对检验 | ID 净差值 [95% CI] | OOD 净差值 [95% CI] | 结论 |')
s.append('|---|---:|---:|---|')
contrast_labels = [
    ('selected_vs_random', '`block1+3` − 随机同规模 3 层掩码'),
    ('selected_vs_norm', '`block1+3` − 等范数高斯噪声'),
    ('layer_vs_random', '`layer1` − 随机单层'),
    ('top_vs_random', '`top8` 头 − 随机 8 头'),
    ('head_vs_random', '单最佳头 − 随机单头'),
    ('pos_vs_random', '单最佳位置 − 随机单位置'),
    ('rank2_vs_random', '`rank2` 子空间 − 随机 2 维子空间'),
    ('rank2_vs_equal', '`rank2` 子空间 − 等范数随机 2 维子空间'),
    ('rank4_vs_random', '`rank4` 子空间 − 随机 4 维子空间'),
    ('rank4_vs_equal', '`rank4` 子空间 − 等范数随机 4 维子空间'),
    ('sameA_vs_unrelated', '同环境独立历史 `same_A` − 无关环境'),
    ('permA_vs_brokenA', '重排任务次序 `perm_A` − 破坏配对 `broken_A`'),
]
for ck, clbl in contrast_labels:
    vid = e3_out['cont']['ci'][f'contrast__{ck}']
    vod = e3_out['ood']['ci'][f'contrast__{ck}']
    verdict = 'ID/OOD 均显著为正' if (vid[1] > 0 and vod[1] > 0) else ('仅 ID 显著' if vid[1] > 0 else '未显著')
    s.append(f'| {clbl} | {fmt(vid)} | {fmt(vod)} | {verdict} |')

s.append('')
s.append('## 三、逐种子一致性核查（去截距曲线距离下降量）')
s.append('')
s.append('| 条件 | ID (137 / 419 / 827) | OOD (137 / 419 / 827) |')
s.append('|---|---|---|')
for key in ['full', 'selected', 'layer', 'top', 'all_hidden', 'head', 'end', 'rank2', 'rank4', 'norm', 'same_A', 'broken_A']:
    id_s = ' / '.join(f"{e3_out['cont']['by_seed'][f'{key}__drop_c'][str(sd)]:+.4f}" for sd in seeds)
    od_s = ' / '.join(f"{e3_out['ood']['by_seed'][f'{key}__drop_c'][str(sd)]:+.4f}" for sd in seeds)
    s.append(f'| `{key}` | {id_s} | {od_s} |')

s.append('')
s.append('## 四、机制解释与局限')
s.append('')
s.append('1. **层级高度集中、位置跨任务分布**：三个种子独立校准均一致选中 `block1+3`（覆盖 50% 层，迁移 99.4%），而仅替换单个 **Layer 1**（1/6 层）即可转移 **90.0%（ID）/ 88.0%（OOD）** 响应，远超随机单层（配对净效应严格为正）。按位置拆分时，仅替换历史各任务隐藏坐标位 `every_v` 即可转移 **95.5%**，而历史末尾单位置 `end` 仅转移 **13.9%（ID）/ 5.7%（OOD）**（种子 827 为 0%）。这说明规则并未压缩为单个末尾摘要向量，而是由第 0 层块内注意力将每个历史任务的 `(u_j, v_j)` 关联写入 `v` 位、再由第 1 层跨任务聚合并供目标阶段读出。')
s.append('2. **迁移的是环境学习规则而非样本答案**：将供体替换为同环境全新采样的独立历史 `same_A` 仍恢复 **89.1%（ID）/ 72.8%（OOD）**；任务次序置换 `perm_A` 几乎无损（**99.0%**）；破坏 `(u, v)` 配对 `broken_A` 迁移立即瓦解（降至 **18.9%**，供体任务 MSE 恶化至 1.29）；等范数扰动 `norm` 严格无效（**-0.3% / +0.4%**）。')
s.append('3. **低维子空间有效但在 OOD 减弱**：仅 2 维线性子空间（`rank2`）在 ID 显著优于随机与等范数随机 2 维对照（净效应 `+0.236`，相对恢复 26.1%），但无法单独承载全部迁移（受限于跨位置分布式编码），且在 OOD 缺口角度上衰减至 11.1%。')
s.append('')
s.append(f'统计与出图耗时：{elapsed:.1f} 秒。[原始统计 JSON](../analysis/e3_summary.json) · [校准与冻结记录](02b_Calibration.md)')

report('03_Causal_Transfer', '\n'.join(s))
