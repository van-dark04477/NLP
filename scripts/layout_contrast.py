"""Post-hoc contrast of prefix isolation effects on the shared OOD window.
Run with Python, NumPy and Matplotlib. Use --root REPO --out DIR. Reads only the six
experiments_phase2/results/isolation/*.csv.gz data files and run.json.
The bootstrap conditions on the three frozen checkpoints for each layout.
"""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import argparse

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path.cwd(), help="Path to the NLP repository")
parser.add_argument("--out", type=Path, required=True, help="Destination folder for chart and statistics")
args = parser.parse_args()
folder = args.root / "experiments_phase2/results/isolation"
meta = json.loads((folder / "run.json").read_bytes())
assert meta["groups"] == 1024
seeds = (137, 419, 827)


def effect(layout, seed):
    f = folder / f"{layout}-{seed}.csv.gz"
    if hashlib.sha256(f.read_bytes()).hexdigest() != meta["runs"][f.name]["sha256"]:
        raise ValueError(f"Digest mismatch for {f}")
    with gzip.open(f, "rt", encoding="ascii") as src:
        rows = list(csv.DictReader(src))
    indices = [int(r["group"]) for r in rows]
    if indices != list(range(meta["groups"])):
        raise ValueError(f"Unmatched groups for {f}")
    keys = ("mse", "direction", "scale", "residual")
    a = np.array([[float(r["turned.private." + k]) - float(r["turned.full." + k]) for k in keys] for r in rows])
    np.testing.assert_allclose(a[:, 0], a[:, 1:].sum(axis=1), atol=1.e-7)
    return a


wide = np.stack([effect("cont", s) for s in seeds])
narrow = np.stack([effect("alt", s) for s in seeds])
# Each row corresponds to one history group, shared by layouts, masks and seeds.
points = np.stack([wide, narrow, wide - narrow], axis=2)
# seeds x history groups x (wide, narrow, contrast) x 4 measures
data = points.mean(axis=0)
by_seed = points.mean(axis=1)
pooled = data.mean(axis=0)
n = len(data)
rng = np.random.Generator(np.random.PCG64(927041))
samples = []
for begin in range(0, 5000, 128):
    ix = rng.integers(0, n, size=(min(128, 5000 - begin), n))
    samples.append(data[ix].mean(axis=1))
low, high = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
print("Shared OOD window, private minus full. Unadjusted paired 95% intervals.")
for i, label in enumerate(("wide", "narrow", "wide effect minus narrow effect")):
    print(f"{label}: {pooled[i,0]:+.7f} [{low[i,0]:+.7f}, {high[i,0]:+.7f}]")
for s, d in zip(seeds, by_seed[:, 2, 0]):
    print(f"seed {s}: {d:+.7f}")

# Write a compact table, including the exact seed estimates used by the figure.
out = args.out
out.mkdir(exist_ok=True, parents=True)
with (out / "layout_contrast.csv").open("w", encoding="utf-8", newline="") as fp:
    tab = csv.writer(fp, lineterminator="\n")
    tab.writerow(["layout", "metric", "estimate", "lower95", "upper95", "seed137", "seed419", "seed827"])
    for l, label in enumerate(("wide", "narrow", "wide_minus_narrow")):
        for k, metric in enumerate(("delta_mse", "delta_direction", "delta_scale", "delta_residual")):
            tab.writerow([label, metric, pooled[l,k], low[l,k], high[l,k], *by_seed[:,l,k]])

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.1, "pdf.fonttype": 42,
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.spines.left": False, "axes.edgecolor":"#BBC7CD",
                     "axes.titlesize": 9.15, "text.color":"#192632",
                     "xtick.color":"#354658", "ytick.color":"#253543"})
fig, (ax,bx) = plt.subplots(1, 2, figsize=(6.48,2.25))
fig.subplots_adjust(left=.154,right=.986,bottom=.285,top=.808,wspace=.65)
colors = ["#1869A3", "#00836E", "#353B48"]
marks = ["o", "s", "D"]
def interval(a,x,y,lo,hi,c,m):
    a.errorbar(x,y,xerr=[[x-lo],[hi-x]],color=c,fmt=m,markersize=4.2,
               capsize=3.1, elinewidth=1.4, capthick=1.1, zorder=6)

for a in [ax,bx]:
    a.axvline(0, lw=.9, color="#677483", zorder=1)
    a.grid(axis="x",color="#DFE5E9",lw=.55,zorder=0)
    a.tick_params(axis="y", length=0,pad=4)
    a.tick_params(axis="x", length=2.2,labelsize=7.6)
    a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: "0" if abs(x)<1e-5 else f"{x:.2f}".replace("-", "−")))
    a.set_ylim(-.49,2.53)
    a.set_yticks([2,1,0])
ax.set_xlim(-.104,.086)
ax.set_xticks([-.08,-.04,0,.04,.08])
ax.set_yticklabels(["Cont-Wide","Cont-Narrow","Wide − narrow"])
ax.set_title("(a)  Effect of isolation on MSE",loc="left",x=-.43,pad=11,fontweight="bold")
ax.axhline(.50, lw=.75, color="#ABBAC5",ls="--")
for i in range(3):
    y=2-i
    ax.scatter(by_seed[:,i,0], np.full(3,y-.15), s=14, linewidths=.9, marker="o",
               edgecolor=colors[i], facecolor="white",zorder=3)
    interval(ax, pooled[i,0], y+.10, low[i,0], high[i,0], colors[i], marks[i])
    label=f"{pooled[i,0]:+.4f}".replace("-","−")
    ax.text(pooled[i,0]+(.007 if i==2 else -.007), y+.10, label,
            va="center", ha="left" if i==2 else "right", fontsize=7.35,color=colors[i],
            bbox=dict(boxstyle="square,pad=0.04",fc="white",ec="none"))
bx.set_xlim(-.079,.049)
bx.set_xticks([-.06,-.03,0,.03])
bx.set_yticklabels(["Direction","Scale","Intercept +\nnonlinearity"])
bx.set_title("(b)  Change in error components",loc="left",x=-.46,pad=11,fontweight="bold")
for i in range(2):
    for k in range(1,4):
        y = 3-k+(.152 if i==0 else -.152)
        v = pooled[i,k]
        interval(bx, v,y,low[i,k],high[i,k],colors[i],marks[i])
        right = v < -.045 or 0 < v < .010
        xp = high[i,k]+.0028 if right else low[i,k]-.0028
        bx.text(xp, y, f"{v:+.4f}".replace("-","−"), ha="left" if right else "right",
                va="center", color=colors[i], fontsize=7.1,
                bbox=dict(boxstyle="square,pad=0.04", fc="white",ec="none"))
legend=[Line2D([],[],ls="",marker=marks[i],color=colors[i],ms=4.7,label=t)
        for i,t in enumerate(["Cont-Wide","Cont-Narrow","Paired contrast"])]
legend.append(Line2D([],[],marker="o",ls="",mfc="white",mec="#546671",ms=4.3,label="Single seed (a)"))
fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.5,-.006),ncol=4,
           frameon=False,columnspacing=1.6,handlelength=1,handletextpad=.35,fontsize=7.8)
for suffix in ("png","pdf"):
    fig.savefig(out / ("layout_contrast."+suffix),dpi=350,facecolor="white")
plt.close(fig)
