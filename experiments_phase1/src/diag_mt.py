"""Strictly isolated exploratory diagnostic for why the frozen MT baseline stalled at zero saddle (does not touch frozen main comparisons)."""
from roundb import *
import argparse

DIAG_ROOT = Path('artifacts/mt_diag')

class MTVariant(Net):
    def __init__(self, seed, use_mse=True, norm_sep=False, unshift=False, scale_in=False):
        torch.manual_seed(seed)
        super().__init__('mt', 'shift')
        self.use_mse = use_mse
        self.norm_sep = norm_sep
        self.unshift = unshift
        if scale_in:
            with torch.no_grad():
                self.input.weight.mul_(3.0)
        self.to(device)

    def pack(self, h, y=None, q=None):
        b, j, d = h.shape
        k = self.k
        t = j * self.group
        p = torch.zeros((b, t + (1 if y is None else self.tail), 16), device=h.device)
        p[:, t, 10] = 1
        sep_hist = -1.0 if self.norm_sep else -10.0
        sep_end = -2.0 if self.norm_sep else -11.0
        p[:, t, :4] = sep_end
        if j:
            g = p[:, :t].view(b, j, self.group, 16)
            g[:, :, 0, 9] = 1
            g[:, :, 0, :4] = sep_hist
            g[:, :, 1:, :4] = self.ids[:d]
            g[:, :, 1:, 4] = h
        if y is not None:
            p[:, t + 1:-1, :4] = self.ids[:k]
            p[:, t + 1:-1, 4] = y
            p[:, -1, :4] = self.ids[q.flatten() + k]
        if not self.unshift:
            p[:, :, 4] = torch.cat((torch.zeros_like(p[:, :1, 4]), p[:, :-1, 4]), 1)
        p[:, :, 5:] = 0
        return p

    def trainloss(self, b, j, pad=None):
        h, y, t, q = online('mt', b, j)
        p = self.pack(h, y, q)
        if pad and pad > p.size(1):
            p = F.pad(p, (0, 0, pad - p.size(1), 0))
        out = self(p)
        e = (t - out[:, :1]).square()
        if not self.use_mse:
            lv = out[:, 1:2].clamp(-5, 4)
            e = (e * torch.exp(-lv) + lv) * 0.5
        return e.mean()

def run_variant(name, kw, steps=8000, seed=137):
    DIAG_ROOT.mkdir(parents=True, exist_ok=True)
    out_json = DIAG_ROOT / f'{name}.json'
    if out_json.exists():
        return read(out_json)
    clean()
    t0 = monitor_time()
    mon = Monitor()
    try:
        m = MTVariant(seed, **kw)
        rr = BRunner(m, micro=128, batch=256)
        rr.init()
        rates = schedule('mt', total=steps, peak=0.0005)
        lengths = jseq('mt', seed, steps)
        hist, y, target, phi = sample('mt', 2048, 8, ('valid', 'mt', 8))
        p_ref = ref(hist, y, 'mt')
        vbase = float(loss(0, target).mean())
        vbayes = float(loss(p_ref, target).mean())
        trace = torch.empty(500, 2, device='cuda')
        hist_log = []
        count = 0
        for i in range(steps):
            if i % 20 == 0: mon.guard()
            rr.lr.fill_(float(rates[i]))
            trace[count].copy_(rr.step(int(lengths[i])))
            count += 1
            step = i + 1
            if step % 500 and step != steps: continue
            stats = trace[:count].cpu().numpy()
            m.eval()
            out = predict(m, hist, y, bs=256)
            m.train()
            risk = float(loss(out, target).mean())
            eta = (vbase - risk) / (vbase - vbayes)
            dev = float(loss(out, p_ref).mean())
            hist_log.append(dict(step=step, val=risk, eta=eta, dev=dev, **stats_grad(stats)))
            print(f'diag {name} {step}/{steps} MSE={risk:.5f} eta={eta:.4f} dev={dev:.5f}', flush=True)
            count = 0
        res = dict(name=name, kw=kw, seed=seed, steps=steps, seconds=monitor_time() - t0,
                   vbase=vbase, vbayes=vbayes, best_eta=max(r['eta'] for r in hist_log),
                   last_eta=hist_log[-1]['eta'], last_val=hist_log[-1]['val'], history=hist_log)
        save(out_json, res)
        return res
    finally:
        mon.done()
        logbook('diag_mt_' + name, monitor_time() - t0, 'exploratory')

if __name__ == '__main__':
    stream = start_stream()
    specs = [
        ('A_mse_only', dict(use_mse=True, norm_sep=False, unshift=False, scale_in=False)),
        ('B_mse_normsep_scale', dict(use_mse=True, norm_sep=True, unshift=False, scale_in=True)),
        ('C_mse_normsep_unshift', dict(use_mse=True, norm_sep=True, unshift=True, scale_in=True)),
    ]
    rows = []
    for name, kw in specs:
        rows.append(run_variant(name, kw, steps=8000, seed=137))

    plt = plotter()
    fig, ax = plt.subplots(1, 1, figsize=(6.8, 3.8))
    orig = read('artifacts/mt-137-B/progress.json')['history']
    ax.plot([r['step'] for r in orig], [r['eta'] for r in orig], ':', color='#627089', label='Frozen MT (NLL, -10/-11, shifted)')
    for r in rows:
        ax.plot([x['step'] for x in r['history']], [x['eta'] for x in r['history']], '-', label=r['name'])
    ax.axhline(0.7, color='black', ls='--', lw=0.9)
    ax.set(title='Exploratory MT diagnostic (seed 137, 4D ID validation)', xlabel='Updates', ylabel='History gain ratio η')
    ax.legend(fontsize=8)
    figsave(plt, 'mt_diag')

    lines = [
        '# 探索性补充诊断：多任务对照（`mt`）零鞍点停滞原因排查',
        '',
        '> **边界声明**：本诊断属于独立的探索性单种子排查（seed 137，各 8,000 步），保存在 `artifacts/mt_diag/`，**不修改或替代实验 2 中已锁定的 `mt` 正式对照结果**。',
        '',
        '![MT 诊断轨迹](../figures/mt_diag.png)',
        '',
        '| 变体 | 相对冻结 `mt` 的改动 | 末步验证 MSE | 最佳 η | 末步 η | 耗时 (秒) |',
        '|---|---|---:|---:|---:|---:|',
        f"| 冻结 `mt`（参考） | 高斯 NLL + `-10/-11` 分隔 + 移位标签 + 1× 输入 | {orig[-1]['val']:.4f} | {max(x['eta'] for x in orig):.4f} | {orig[-1]['eta']:.4f} | 225.1 |",
    ]
    descs = {
        'A_mse_only': '仅改 MSE 损失',
        'B_mse_normsep_scale': 'MSE + 分隔符改 `-1/-2` + 输入×3（保留移位）',
        'C_mse_normsep_unshift': 'MSE + 分隔符改 `-1/-2` + 输入×3 + 取消移位（仍无 `x·y` 与局域掩码）',
    }
    for r in rows:
        lines.append(f"| `{r['name']}` | {descs[r['name']]} | {r['last_val']:.4f} | **{r['best_eta']:.4f}** | {r['last_eta']:.4f} | {r['seconds']:.1f} |")
    lines.append('')
    lines.append('[原始诊断结果](../artifacts/mt_diag/)')
    report('02c_MT_Diagnostic', '\n'.join(lines))
