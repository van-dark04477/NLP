"""Isolated Long-J (J <= 60, max_len=360) training & evaluation for cont and bank.
Reuses the exact Round B optimization recipe from experiments_phase1/ without modifying Phase I.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
P1_SRC = REPO / "experiments_phase1/src"
ROOT = REPO / "experiments_longJ"
ART = ROOT / "artifacts"
RES = ROOT / "results"
ART.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(P1_SRC))
import task
from stats_core import uid

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN = 360
SEEDS = [137, 419, 827]
JS_SCHEDULE = [0, 1, 4, 8, 8, 16, 16, 32, 32, 32, 48, 48, 60, 60, 60, 60]
EVAL_JS = [0, 1, 4, 8, 16, 32, 48, 60]
PROBE_JS = [8, 16, 32, 48, 60]

STEPS = 12000
BATCH = 256
WARMUP = 500
PLATEAU = 0.65
MIN_FRAC = 0.06
PEAK_LR = 3.5e-4
CLIP = 2.0
DECAY = 0.01
BETAS = (0.9, 0.98)


def online_gen(env, b, j):
    k = 2
    r = torch.rand((b, 1), device=DEVICE)
    if env == "bank":
        phi = torch.floor(4 * r) * (math.pi / 2)
    else:  # cont (2x60 deg gaps)
        phi = (180 * torch.floor(2 * r) + 120 * torch.frac(2 * r) - 15) * (math.pi / 180)
    z = torch.randn((b, j + 1, k * 2), device=DEVICE)
    u = z[:, :, :k] * math.sqrt(1.25)
    c, s = phi.cos(), phi.sin()
    m = torch.stack((c * u[:, :, 0] + s * u[:, :, 1], c * u[:, :, 1] - s * u[:, :, 0]), -1)
    h = torch.cat((u[:, :j], 0.64 * m[:, :j] + math.sqrt(0.738) * z[:, :j, k:]), 2)
    t = 0.64 * m[:, j] + math.sqrt(0.488) * z[:, j, k:]
    q = (torch.rand((b, 1), device=DEVICE) * k).long()
    return h, u[:, j], t.gather(1, q), q


class Block(nn.Module):
    def __init__(self, w, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.qkv = nn.Linear(w, 3 * w)
        self.out = nn.Linear(w, w)
        self.ff = nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(approximate="tanh"), nn.Linear(4 * w, w))

    def forward(self, x, mask):
        b, n, w = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        x = x + self.out(y.transpose(1, 2).reshape(b, n, w))
        return x + self.ff(self.norm2(x))


class LongNet(nn.Module):
    def __init__(self, env, width=256, layers=6, max_len=MAX_LEN):
        super().__init__()
        self.env = env
        self.k = 2
        self.w = width
        self.depth = layers
        self.max_len = max_len
        self.group = 5
        self.tail = 4
        self.input = nn.Linear(16, width)
        self.pos = nn.Parameter(torch.randn(max_len, width) * 0.025)
        self.layers = nn.ModuleList(Block(width, width // 32) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.apply(self._init)
        self.register_buffer("ids", torch.eye(4), persistent=False)
        tri = torch.ones(max_len, max_len, dtype=torch.bool).tril()
        a = torch.arange(max_len) // self.group
        self.register_buffer("loc", tri & (a[:, None] == a[None, :]), persistent=False)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def pack(self, h, y, q):
        b, j, d = h.shape
        t = j * self.group
        p = torch.zeros((b, t + self.tail, 16), device=h.device)
        p[:, t, 10] = 1
        if j:
            g = p[:, :t].view(b, j, self.group, 16)
            g[:, :, 0, 9] = 1
            g[:, :, 1:, :4] = self.ids[:d]
            g[:, :, 1:, 4] = h
            g[:, :, 1:, 5:9] = h[..., None] * self.ids[:d]
            g[:, :, 1:, 11] = 1
        p[:, t + 1:-1, :4] = self.ids[:2]
        p[:, t + 1:-1, 4] = y
        p[:, t + 1:-1, 5:9] = y[..., None] * self.ids[:2]
        p[:, t + 1:-1, 12] = 1
        p[:, -1, 13] = 1
        p[:, -1, :4] = self.ids[q.flatten() + 2]
        return p

    def forward(self, p):
        n = p.shape[1]
        x = self.input(p) + self.pos[:n].to(p.dtype)
        for i, layer in enumerate(self.layers):
            mask = self.loc[:n, :n] if i == 0 else None
            x = layer(x, mask)
        return self.out(x[:, -1]).float()

    def trainloss(self, b, j):
        h, y, t, q = online_gen(self.env, b, j)
        p = self.pack(h, y, q)
        out = self(p)
        return (t - out[:, :1]).square().mean()

    def both(self, h, y):
        z = []
        for i in range(2):
            q = torch.full((len(y), 1), i, device=y.device, dtype=torch.long)
            p = self.pack(h, y, q)
            z.append(self(p)[:, 0])
        return torch.stack(z, 1)


@torch.no_grad()
def predict(model, h, y, bs=128):
    res = []
    use_cuda = DEVICE == "cuda"
    for i in range(0, len(y), bs):
        hh = torch.as_tensor(h[i:i + bs], dtype=torch.float32, device=DEVICE)
        yy = torch.as_tensor(y[i:i + bs], dtype=torch.float32, device=DEVICE)
        if use_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                out = model.both(hh, yy)
        else:
            out = model.both(hh, yy)
        res.append(out.float().cpu().numpy())
    return np.concatenate(res).astype(float)


def make_model(env, seed):
    torch.manual_seed(seed)
    m = LongNet(env).to(DEVICE)
    with torch.no_grad():
        m.input.weight.mul_(3.0)
    return m


def lr_schedule(steps=STEPS):
    t = np.arange(1, steps + 1, dtype=float)
    a = int(PLATEAU * steps)
    return PEAK_LR * np.minimum(1.0, t / WARMUP) * (
        MIN_FRAC + (1.0 - MIN_FRAC) * 0.5 * (1.0 + np.cos(np.pi * np.maximum(0.0, t - a) / (steps - a)))
    )


def j_sequence(seed, steps=STEPS):
    return np.random.default_rng(uid("longJ_lengths", seed)).choice(JS_SCHEDULE, steps)


class GraphRunner:
    def __init__(self, model, micro, batch=BATCH):
        self.m = model.train()
        self.micro = micro
        self.n = batch // micro
        assert self.n * micro == batch
        self.lr = torch.tensor(0.0, dtype=torch.float32, device=DEVICE)
        self.pool = {}
        self.mem_pool = torch.cuda.graph_pool_handle()
        grp = [[], []]
        for k, p in self.m.named_parameters():
            if not p.requires_grad:
                continue
            grp[int(k == "pos" or k.endswith(".bias") or p.ndim < 2)].append(p)
        self.opt = torch.optim.AdamW(
            [{"params": grp[0], "weight_decay": DECAY}, {"params": grp[1], "weight_decay": 0.0}],
            lr=self.lr, fused=True, capturable=True, betas=BETAS,
        )

    def update(self, j):
        self.opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(self.n):
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                v = self.m.trainloss(self.micro, j) / self.n
            v.backward()
            tot = tot + v.detach()
        gn = torch.nn.utils.clip_grad_norm_(self.m.parameters(), CLIP, foreach=True)
        self.opt.step()
        return torch.stack((tot, gn))

    def init(self):
        self.lr.fill_(0.0)
        for _ in range(2):
            self.update(8)
        for st in self.opt.state.values():
            for v in st.values():
                if torch.is_tensor(v):
                    v.zero_()
        self.lr.fill_(PEAK_LR)
        torch.cuda.synchronize()

    def step(self, j):
        if j not in self.pool:
            stream = torch.cuda.current_stream()
            g = torch.cuda.CUDAGraph()
            self.opt.zero_grad(set_to_none=True)
            with torch.cuda.graph(g, pool=self.mem_pool, stream=stream):
                out = self.update(j)
            self.pool[j] = (g, out)
        g, out = self.pool[j]
        g.replay()
        return out


def setup_stream():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    torch.cuda.set_stream(s)


def bench(micro=64):
    setup_stream()
    m = make_model("cont", 137)
    r = GraphRunner(m, micro=micro, batch=BATCH)
    r.init()
    print(f"Benchmarking micro={micro} (accum={BATCH//micro}):", flush=True)
    total_ms = 0.0
    counts = {j: JS_SCHEDULE.count(j) for j in sorted(set(JS_SCHEDULE))}
    for j in sorted(counts):
        torch.cuda.reset_peak_memory_stats()
        for _ in range(4):
            r.step(j)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_it = 20
        for _ in range(n_it):
            r.step(j)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / n_it
        mem_gb = torch.cuda.max_memory_allocated() / 1e9
        wt = counts[j] / len(JS_SCHEDULE)
        total_ms += ms * wt
        print(f"  J={j:2d} (tok={j*5+4:3d}, wt={wt:.3f}): {ms:6.2f} ms/step, peak_alloc={mem_gb:.2f} GB", flush=True)
    est_one_min = total_ms * STEPS / 1000 / 60
    print(f"Weighted avg: {total_ms:.2f} ms/step -> 1 model (12k steps) ≈ {est_one_min:.1f} min, 6 models ≈ {est_one_min*6:.1f} min", flush=True)


def train_one(env, seed, micro=64):
    out_dir = ART / f"{env}-{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = out_dir / "last.pt"
    prog = out_dir / "progress.json"
    if ck.exists() and prog.exists():
        pr = json.loads(prog.read_text(encoding="utf-8"))
        if pr.get("step", 0) >= STEPS:
            print(f"[skip] {env}-{seed} already done ({STEPS} steps)", flush=True)
            return

    torch.cuda.empty_cache()
    m = make_model(env, seed)
    r = GraphRunner(m, micro=micro, batch=BATCH)
    r.init()
    rates = lr_schedule(STEPS)
    lengths = j_sequence(seed, STEPS)
    # Lightweight validation at J=60 (and J=8) to verify both short and long-J converge cleanly
    vh8, vy8, vt8, _ = task.sample(env, 1024, 8, ("valid_longJ", env, 8))
    vb8 = float(task.loss(task.ref(vh8, vy8, env), vt8).mean())
    vh60, vy60, vt60, _ = task.sample(env, 1024, 60, ("valid_longJ", env, 60))
    vb60 = float(task.loss(task.ref(vh60, vy60, env), vt60).mean())

    t0 = time.perf_counter()
    hist = []
    trace = torch.empty(1000, 2, device=DEVICE)
    cnt = 0
    for i in range(STEPS):
        j = int(lengths[i])
        r.lr.fill_(float(rates[i]))
        trace[cnt].copy_(r.step(j))
        cnt += 1
        step = i + 1
        if step % 1000 != 0 and step != STEPS:
            continue
        torch.cuda.synchronize()
        tr = trace[:cnt].cpu().numpy()
        m.eval()
        o8 = predict(m, vh8, vy8, bs=128)
        o60 = predict(m, vh60, vy60, bs=64)
        m.train()
        m8 = float(task.loss(o8, vt8).mean())
        m60 = float(task.loss(o60, vt60).mean())
        row = {
            "step": step,
            "lr": float(rates[i]),
            "train_loss": float(tr[:, 0].mean()),
            "grad_mean": float(tr[:, 1].mean()),
            "val_mse_j8": m8,
            "ref_mse_j8": vb8,
            "val_mse_j60": m60,
            "ref_mse_j60": vb60,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        hist.append(row)
        print(f"longJ {env}-{seed} {step:5d}/{STEPS} | J8={m8:.4f} (ref {vb8:.4f}) | J60={m60:.4f} (ref {vb60:.4f}) | lr={rates[i]:.2e} | t={row['elapsed_s']:.0f}s", flush=True)
        cnt = 0

    elapsed = time.perf_counter() - t0
    state = {
        "env": env,
        "seed": seed,
        "max_len": MAX_LEN,
        "step": STEPS,
        "params": sum(p.numel() for p in m.parameters()),
        "schedule": JS_SCHEDULE,
        "history": hist,
        "seconds": elapsed,
        "net": m.state_dict(),
    }
    tmp = ck.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, ck)
    prog.write_text(json.dumps({k: v for k, v in state.items() if k != "net"}, indent=2), encoding="utf-8")
    with open(ROOT / "device_time.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"label": f"longJ_{env}-{seed}", "seconds": elapsed, "end": time.time()}) + "\n")
    print(f"DONE {env}-{seed} in {elapsed/60:.2f} min", flush=True)


def load_long(env, seed):
    ck = torch.load(ART / f"{env}-{seed}/last.pt", map_location="cpu", weights_only=False)
    m = LongNet(env, max_len=ck["max_len"]).to(DEVICE)
    m.load_state_dict(ck["net"])
    return m.eval()


def eval_all():
    print("\n=== Evaluating Long-J models (J=0..60) ===", flush=True)
    models = {env: [load_long(env, s) for s in SEEDS] for env in ("cont", "bank")}
    out = {"id_mse": {}, "ood_mse": {}, "k4_45": {}, "s135": {}, "eval_js": EVAL_JS, "probe_js": PROBE_JS}

    # ID & OOD MSE curves
    for dom, key in (("cont", "id_mse"), ("ood", "ood_mse")):
        for j in EVAL_JS:
            n = 4096 if j == 8 else 2048 if j <= 32 else 1024
            h, y, t, phi = task.sample(dom, n, j, ("longJ_eval", dom, j))
            s_stat = task.sufficient(h)
            row = {
                "n": n,
                "ref_cont": float(task.loss(task.A * task.rot(y, task.mean_dir(s_stat, "cont")), t).mean()),
                "ref_wide": float(task.loss(task.A * task.rot(y, task.mean_dir(s_stat, "wide")), t).mean()),
                "ref_known": float(task.loss(task.A * task.rot(y, task.direction(phi)), t).mean()),
            }
            for env in ("cont", "bank"):
                ms = [float(task.loss(predict(m, h, y, bs=64 if j >= 48 else 128), t).mean()) for m in models[env]]
                row[env] = float(np.mean(ms))
                row[f"{env}_seeds"] = ms
            out[key][str(j)] = row
            print(f"  [{dom:4s} J={j:2d}] cont={row['cont']:.4f} bank={row['bank']:.4f} seen_opt={row['ref_cont']:.4f} unbiased={row['ref_wide']:.4f}", flush=True)

    # Probes: K4@45 and S135@135
    for lbl, ang, delta, out_key in (("K4", 45.0, 45.0, "k4_45"), ("S135", 135.0, 30.0, "s135")):
        cap = float(task.A * np.cos(np.deg2rad(delta)))
        for j in PROBE_JS:
            n = 2048 if j <= 32 else 1024
            h, _, _, ph = task.sample(ang, n, j, ("longJ_probe", lbl, j))
            y = task.direction(ph)
            s_stat = task.sufficient(h)
            row = {
                "n": n,
                "cap": cap,
                "ref_cont": float((task.A * task.rot(y, task.mean_dir(s_stat, "cont"))[:, 0]).mean()),
                "ref_wide": float((task.A * task.rot(y, task.mean_dir(s_stat, "wide"))[:, 0]).mean()),
            }
            for env in ("cont", "bank"):
                arrs = [predict(m, h, y, bs=64 if j >= 48 else 128)[:, 0] for m in models[env]]
                pooled = np.mean(arrs, axis=0)
                row[env] = {
                    "mean_pred": float(pooled.mean()),
                    "exceed_rate": float((pooled > cap + 1e-4).mean()),
                    "seed_means": [float(a.mean()) for a in arrs],
                    "seed_exceed": [float((a > cap + 1e-4).mean()) for a in arrs],
                }
            out[out_key][str(j)] = row
            print(f"  [{lbl:4s} J={j:2d}] cap={cap:.3f} | cont={row['cont']['mean_pred']:.4f} (exc {row['cont']['exceed_rate']:.3f}) | bank={row['bank']['mean_pred']:.4f} (exc {row['bank']['exceed_rate']:.3f}) | ref_cont={row['ref_cont']:.4f} ref_wide={row['ref_wide']:.4f}", flush=True)

    p = RES / "longJ_summary.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bench", "train", "eval", "all"], required=True)
    ap.add_argument("--micro", type=int, default=64)
    ap.add_argument("--envs", nargs="+", default=["cont", "bank"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = ap.parse_args()
    if args.mode == "bench":
        bench(args.micro)
    elif args.mode in ("train", "all"):
        setup_stream()
        for env in args.envs:
            for sd in args.seeds:
                train_one(env, sd, micro=args.micro)
        if args.mode == "all":
            eval_all()
    elif args.mode == "eval":
        eval_all()


if __name__ == "__main__":
    main()
