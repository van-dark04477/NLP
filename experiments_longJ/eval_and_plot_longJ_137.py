"""Evaluate Long-J cont-137 (J=0..60) and draw minimalist Figure 2-style plots (EN + ZH)."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments_longJ"))
sys.path.insert(0, str(REPO / "experiments_phase1/src"))

import train_eval_longJ as lj
import task

BASE_OUT = REPO / "rerun_outputs/实验2_长历史_seed137"

BLUE = "#1F77B4"
ORANGE = "#E67E22"
RED = "#C85A64"
TEAL = "#2A9D8F"
GRAY = "#666666"
DARK = "#1A1A1A"

EVAL_JS = [0, 1, 4, 8, 16, 32, 48, 60]
PROBE_JS = [8, 16, 32, 48, 60]


def run_eval(force=False):
    p = lj.RES / "cont137_longJ_summary.json"
    if p.exists() and not force:
        print(f"Loading existing eval: {p}")
        return json.loads(p.read_text(encoding="utf-8"))

    m = lj.load_long("cont", 137)
    out = {"id_mse": {}, "ood_mse": {}, "k4_45": {}, "s135": {}, "eval_js": EVAL_JS, "probe_js": PROBE_JS, "seed": 137}

    for dom, key in (("cont", "id_mse"), ("ood", "ood_mse")):
        for j in EVAL_JS:
            n = 4096 if j == 8 else (2048 if j <= 32 else 1024)
            h, y, t, phi = task.sample(dom, n, j, ("longJ_eval", dom, j))
            s = task.sufficient(h)
            pred = lj.predict(m, h, y, bs=64 if j >= 48 else 128)
            row = {
                "cont": float(task.loss(pred, t).mean()),
                "ref_cont": float(task.loss(task.A * task.rot(y, task.mean_dir(s, "cont")), t).mean()),
                "ref_wide": float(task.loss(task.A * task.rot(y, task.mean_dir(s, "wide")), t).mean()),
                "ref_known": float(task.loss(task.A * task.rot(y, task.direction(phi)), t).mean()),
            }
            out[key][str(j)] = row
            print(f"[{dom:4s} J={j:2d}] cont={row['cont']:.4f} seen_opt={row['ref_cont']:.4f} unbiased={row['ref_wide']:.4f}", flush=True)

    for lbl, ang, delta, out_key in (("K4", 45.0, 45.0, "k4_45"), ("S135", 135.0, 30.0, "s135")):
        cap = float(task.A * np.cos(np.deg2rad(delta)))
        for j in PROBE_JS:
            n = 2048 if j <= 32 else 1024
            h, _, _, ph = task.sample(ang, n, j, ("longJ_probe", lbl, j))
            y = task.direction(ph)
            s = task.sufficient(h)
            pred = lj.predict(m, h, y, bs=64 if j >= 48 else 128)[:, 0]
            row = {
                "cap": cap,
                "cont": float(pred.mean()),
                "exceed_rate": float((pred > cap + 1e-4).mean()),
                "ref_cont": float((task.A * task.rot(y, task.mean_dir(s, "cont"))[:, 0]).mean()),
                "ref_wide": float((task.A * task.rot(y, task.mean_dir(s, "wide"))[:, 0]).mean()),
            }
            out[out_key][str(j)] = row
            print(f"[{lbl:4s} J={j:2d}] cont={row['cont']:.4f} (exc {row['exceed_rate']:.3f}) ref_cont={row['ref_cont']:.4f} ref_wide={row['ref_wide']:.4f}", flush=True)

    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved ->", p)
    return out


TEXTS = {
    "en": {
        "subdir": "英文版",
        "suptitle": "Long-History Continuous Rotation (J up to 60, Seed 137)",
        "pa_title": "A  In-Distribution MSE",
        "pa_x": "History Length J",
        "pa_y": "Test MSE",
        "pa_cont": "Cont (J<=60)",
        "pa_tb": "Seen-Range Optimal",
        "pa_oracle": "Oracle Bound",
        "pb_title": "B  Predicted Value at 45°",
        "pb_x": "History Length J",
        "pb_y": "Predicted Value",
        "pb_cont": "Cont (J<=60)",
        "pb_ref": "History Optimal",
        "pb_cap": "4-Bank Cap",
        "pb_opt": "True Value",
        "pc_title": "C  Out-of-Distribution MSE",
        "pc_x": "History Length J",
        "pc_y": "Test MSE",
        "pc_cont": "Cont (J<=60)",
        "pc_tb": "Seen-Range Optimal",
        "pc_wb": "Unbiased Optimal",
        "pd_title": "D  Cap Exceedance Rate",
        "pd_x": "History Length J",
        "pd_y": "Exceedance Rate",
        "pd_seen": "Seen 45° (vs 0.453)",
        "pd_unseen": "Unseen 135° (vs 0.554)",
    },
    "zh": {
        "subdir": "中文版",
        "suptitle": "长历史连续旋转（J 至 60，单种子 137）",
        "pa_title": "A  分布内测试均方误差",
        "pa_x": "历史长度 J",
        "pa_y": "测试均方误差 MSE",
        "pa_cont": "连续模型 (J≤60)",
        "pa_tb": "仅见过范围最优",
        "pa_oracle": "理论下界",
        "pb_title": "B  45° 预测值",
        "pb_x": "历史长度 J",
        "pb_y": "坐标预测值",
        "pb_cont": "连续模型 (J≤60)",
        "pb_ref": "有限历史最优",
        "pb_cap": "四角凸包上界",
        "pb_opt": "真实值",
        "pc_title": "C  未见缺口测试均方误差",
        "pc_x": "历史长度 J",
        "pc_y": "测试均方误差 MSE",
        "pc_cont": "连续模型 (J≤60)",
        "pc_tb": "仅见过范围最优",
        "pc_wb": "全局无偏最优",
        "pd_title": "D  突破上界比例",
        "pd_x": "历史长度 J",
        "pd_y": "越界比例",
        "pd_seen": "见过 45° (相对 0.453)",
        "pd_unseen": "未见 135° (相对 0.554)",
    },
}

PANEL_FILES = {
    "A": "实验2_长历史_A_分布内MSE",
    "B": "实验2_长历史_B_45度预测值",
    "C": "实验2_长历史_C_未见缺口MSE",
    "D": "实验2_长历史_D_突破上界比例",
}


def apply_rc(lang):
    fonts = ["DejaVu Sans", "Arial"] if lang == "en" else ["Microsoft YaHei", "DengXian", "SimHei", "DejaVu Sans"]
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": fonts,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": DARK,
        "axes.linewidth": 0.9,
        "axes.labelsize": 10.4,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 4.2,
        "ytick.major.size": 4.2,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "legend.fontsize": 8.6,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#D0D7DE",
        "legend.framealpha": 0.96,
        "grid.color": "#EAECEF",
        "grid.linewidth": 0.7,
    })


def draw_panel_a(ax, ds, tx):
    L = ds["eval_js"]
    ax.axhline(0.488, color=GRAY, lw=1.1, ls=":", label=tx["pa_oracle"], zorder=1)
    ax.plot(L, [ds["id_mse"][str(j)]["ref_cont"] for j in L], color=TEAL, lw=2.0, ls="-.", marker="^", ms=5.2, label=tx["pa_tb"], zorder=3)
    ax.plot(L, [ds["id_mse"][str(j)]["cont"] for j in L], color=BLUE, lw=2.2, ls="-", marker="o", ms=5.0, label=tx["pa_cont"], zorder=4)
    ax.set_xticks(L)
    ax.set_xlim(-1.5, 62.5)
    ax.set_ylim(0.44, 1.09)
    ax.set_title(tx["pa_title"], loc="left", pad=10)
    ax.set_xlabel(tx["pa_x"])
    ax.set_ylabel(tx["pa_y"])
    ax.grid(True, axis="y", linestyle=":", zorder=0)
    ax.legend(loc="upper right", borderpad=0.48)


def draw_panel_b(ax, ds, tx):
    P = ds["probe_js"]
    x = np.arange(len(P))
    w = 0.34
    cap = ds["k4_45"]["8"]["cap"]
    ax.axhline(cap, color=GRAY, lw=1.3, ls="--", label=f"{tx['pb_cap']} ({cap:.3f})", zorder=2)
    ax.axhline(0.64, color=RED, lw=1.6, ls="--", label=f"{tx['pb_opt']} (0.640)", zorder=2)
    cv = [ds["k4_45"][str(j)]["cont"] for j in P]
    rv = [ds["k4_45"][str(j)]["ref_cont"] for j in P]
    ax.bar(x - w / 2, cv, width=w, color=BLUE, edgecolor=DARK, lw=0.9, label=tx["pb_cont"], zorder=3)
    ax.bar(x + w / 2, rv, width=w, color=TEAL, edgecolor=DARK, lw=0.9, label=tx["pb_ref"], zorder=3)
    for i in range(len(P)):
        ax.text(x[i] - w / 2, cv[i] + 0.008, f"{cv[i]:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=DARK, zorder=5)
        ax.text(x[i] + w / 2, rv[i] + 0.008, f"{rv[i]:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=DARK, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"J={j}" for j in P])
    ax.set_ylim(0.38, 0.72)
    ax.set_title(tx["pb_title"], loc="left", pad=10)
    ax.set_xlabel(tx["pb_x"])
    ax.set_ylabel(tx["pb_y"])
    ax.grid(True, axis="y", linestyle=":", zorder=0)
    ax.legend(loc="upper left", ncol=2, fontsize=8.0, columnspacing=0.9, borderpad=0.4)


def draw_panel_c(ax, ds, tx):
    L = ds["eval_js"]
    ax.plot(L, [ds["ood_mse"][str(j)]["ref_cont"] for j in L], color=RED, lw=2.0, ls="-.", marker="^", ms=5.2, label=tx["pc_tb"], zorder=3)
    ax.plot(L, [ds["ood_mse"][str(j)]["ref_wide"] for j in L], color=TEAL, lw=2.0, ls=":", marker="D", ms=4.8, markerfacecolor="white", markeredgewidth=1.4, label=tx["pc_wb"], zorder=4)
    ax.plot(L, [ds["ood_mse"][str(j)]["cont"] for j in L], color=BLUE, lw=2.2, ls="-", marker="o", ms=5.0, label=tx["pc_cont"], zorder=5)
    ax.set_xticks(L)
    ax.set_xlim(-1.5, 62.5)
    ax.set_ylim(0.45, 1.07)
    ax.set_title(tx["pc_title"], loc="left", pad=10)
    ax.set_xlabel(tx["pc_x"])
    ax.set_ylabel(tx["pc_y"])
    ax.grid(True, axis="y", linestyle=":", zorder=0)
    ax.legend(loc="upper right", borderpad=0.48)


def draw_panel_d(ax, ds, tx):
    P = ds["probe_js"]
    x = np.arange(len(P))
    w = 0.34
    s_seen = [ds["k4_45"][str(j)]["exceed_rate"] for j in P]
    s_unseen = [ds["s135"][str(j)]["exceed_rate"] for j in P]
    ax.bar(x - w / 2, s_seen, width=w, color=BLUE, edgecolor=DARK, lw=0.9, label=tx["pd_seen"], zorder=3)
    ax.bar(x + w / 2, s_unseen, width=w, color=ORANGE, edgecolor=DARK, lw=0.9, label=tx["pd_unseen"], zorder=3)
    for i in range(len(P)):
        ax.text(x[i] - w / 2, s_seen[i] + 0.02, f"{s_seen[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=DARK, zorder=5)
        ax.text(x[i] + w / 2, s_unseen[i] + 0.02, f"{s_unseen[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=DARK, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"J={j}" for j in P])
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title(tx["pd_title"], loc="left", pad=10)
    ax.set_xlabel(tx["pd_x"])
    ax.set_ylabel(tx["pd_y"])
    ax.grid(True, axis="y", linestyle=":", zorder=0)
    ax.legend(loc="upper left", borderpad=0.45, fontsize=8.1)


def render(ds, lang):
    apply_rc(lang)
    tx = TEXTS[lang]
    out_dir = BASE_OUT / tx["subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8), facecolor="white")
    fig.subplots_adjust(left=0.075, right=0.97, top=0.875, bottom=0.085, wspace=0.25, hspace=0.36)
    fig.suptitle(tx["suptitle"], fontsize=14.6, fontweight="bold", color=DARK, y=0.955)
    draw_panel_a(axes[0, 0], ds, tx)
    draw_panel_b(axes[0, 1], ds, tx)
    draw_panel_c(axes[1, 0], ds, tx)
    draw_panel_d(axes[1, 1], ds, tx)
    fig.savefig(out_dir / "实验2_长历史_seed137_总图.png", dpi=300, facecolor="white")
    fig.savefig(out_dir / "实验2_长历史_seed137_总图.pdf", facecolor="white")
    plt.close(fig)

    for letter, fn in (("A", draw_panel_a), ("B", draw_panel_b), ("C", draw_panel_c), ("D", draw_panel_d)):
        sf, sax = plt.subplots(figsize=(6.3, 4.5), facecolor="white")
        sf.subplots_adjust(left=0.14, right=0.96, top=0.88, bottom=0.15)
        fn(sax, ds, tx)
        stem = PANEL_FILES[letter]
        sf.savefig(out_dir / f"{stem}.png", dpi=300, facecolor="white")
        sf.savefig(out_dir / f"{stem}.pdf", facecolor="white")
        plt.close(sf)
    print(f"[longJ-137-{lang}] saved to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-eval", action="store_true", help="Re-run model inference from cont-137/last.pt instead of reading cached summary JSON.")
    args = ap.parse_args()
    ds = run_eval(force=args.force_eval)
    for lang in ("en", "zh"):
        render(ds, lang)


if __name__ == "__main__":
    main()
