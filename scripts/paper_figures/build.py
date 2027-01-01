"""Build the paper figures and all numeric tables from the pinned experimental outputs."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge, Rectangle, Patch
from matplotlib.ticker import PercentFormatter
import numpy as np

import data as d
from tables import tables

BLUE, TEAL, ORANGE, INK = "#1869A3", "#00836E", "#B45315", "#263748"
GRID = "#dce4e9"
J = [0, 1, 4, 8, 16]
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.3, "pdf.fonttype": 42,
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.spines.left": False, "axes.edgecolor": "#BBC7CD",
                     "axes.titlesize": 9, "axes.titleweight": "bold", "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
                     "legend.frameon": False, "axes.titlepad": 8})


def save(fig, name, out):
    fig.savefig(out / (name + ".pdf"), facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


def style(ax, title, grid="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid, lw=.55, color=GRID)
    ax.tick_params(length=0, pad=3)
    ax.set_title(title, loc="left")


def legend(fig, entries, columns):
    fig.legend(handles=entries, loc="lower center", bbox_to_anchor=(.5, -.006),
               ncol=columns, columnspacing=1.8, handlelength=1.6, handletextpad=.5, fontsize=8.2)


def setup(out):
    """Masks at task resolution and the support of the two training priors."""
    from ast import parse, Assign, Name, literal_eval
    src = parse((d.I / "src/task.py").read_text(encoding="utf8"))
    arcs = next(literal_eval(a.value) for a in src.body if isinstance(a, Assign)
                and isinstance(a.targets[0], Name) and a.targets[0].id == "arcs")
    fig = plt.figure(figsize=(6.48, 1.97))
    for k, title in enumerate(["Native", "Isolated"]):
        a = fig.add_axes([.054+k*.20, .267, .175, .57])
        a.set_title(title)
        a.set(xlim=(0, 6), ylim=(6, 0), aspect="equal")
        a.axis("off")
        for i in range(6):
            for j in range(6):
                color = "#f0f3f6"
                if j <= i:
                    if i == 5:
                        color = ORANGE
                    elif j == i:
                        color = INK
                    elif k == 0:
                        color = "#94BADA"
                a.add_patch(Rectangle((j, i), 1, 1, fc=color, ec="white", lw=.8))
        if k == 0:
            for y, label in ((1.95, "Tasks"), (4.5, "End"), (5.5, "Test")):
                a.text(-.19, y, label, ha="right", va="center", fontsize=7.25)
    for idx, (env, title, c) in enumerate([("cont", "Cont-Wide", BLUE), ("alt", "Cont-Narrow", TEAL)]):
        a = fig.add_axes([.465+idx*.266, .20, .249, .685])
        a.axis("off")
        a.set(aspect="equal", xlim=(-1.22,1.22), ylim=(-1.22,1.22))
        a.set_title(title, pad=2)
        a.add_patch(Wedge((0,0), .91, 0, 360, width=.20, fc="#e1e7ec"))
        for p, q in arcs[env]:
            a.add_patch(Wedge((0,0), .91, -q, -p, width=.20, fc=c))
        for p, q in arcs["ood"]:
            a.add_patch(Wedge((0,0), 1.07, -q, -p, width=.12, fc=ORANGE))
        for angle, name in ((135,"135°"),(315,"315°"),(0,"0°")):
            theta = -np.deg2rad(angle)
            cs = np.array([np.cos(theta), np.sin(theta)])
            a.plot(*np.outer(cs,[0,.96 if angle else .72]),ls=":",color="#657889",lw=.75)
            offset = .52 if angle else .41
            a.text(*(cs*offset), name, fontsize=7.5, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=.2))
    fig.text(.239,.092,"Query rows  /  key columns", ha="center", fontsize=8)
    fig.text(.72,.092,"Shared test arcs", color=ORANGE, ha="center", weight="bold", fontsize=8)
    save(fig, "setup", out)


def generalization(out):
    fig, axes = plt.subplots(1, 3, figsize=(6.48, 2.32))
    fig.subplots_adjust(left=.065, right=.986, top=.82, bottom=.33, wspace=.4)
    series = [("cont", "Cont-Wide", BLUE, "o","-"), ("bank", "Four-angle", ORANGE,"s","-"),
              ("ref_train", "Training prior", INK,"","--"), ("ref_wide", "Full circle", TEAL,"",":")]
    for ax, domain, title in zip(axes[:2], ("cont","ood"), ("(a)  ID risk", "(b)  OOD risk")):
        style(ax, title)
        for key, name, color, marker, ls in series:
            y = [d.risk["j_curves"][domain][str(j)][key] for j in J]
            ax.plot(J,y,ls=ls,marker=marker,lw=1.4,ms=3.8,label=name,color=color)
        ax.set(xticks=[0,4,8,12,16], ylim=(.45,1.085), yticks=[.5,.7,.9,1.1], xlabel="History length")
    a = axes[2]
    style(a, "(c)  45° probe")
    for i,(key, name, color, *_) in enumerate(series[:2]):
        values = [d.risk["probe_results"][f"K4_{j}"]["models"][key]["pointwise"]["exceed"][0] for j in (8,16)]
        a.bar(np.arange(2)+(i-.5)*.36,values,.33,color=color)
    a.set(xticks=[0,1], xticklabels=[8,16], xlabel="History length", ylim=(0,1.04), yticks=[0,.5,1])
    a.yaxis.set_major_formatter(PercentFormatter(1))
    legend(fig, axes[0].lines, 4)
    save(fig, "generalization", out)


def interval(a, x, y, color, marker):
    value, lo, hi = x
    a.errorbar(value, y, xerr=[[value-lo],[hi-value]], fmt=marker, ms=3.9,
               lw=1.15, capsize=2.3, color=color, zorder=4)


def transfer(out):
    fig, ax = plt.subplots(figsize=(3.12, 2.06))
    fig.subplots_adjust(left=.38, right=.93, top=.955, bottom=.295)
    labels = [("selected", "Layers 1–3"), ("all_hidden", "All outcomes"), ("layer", "Layer 1"),
              ("last_coord", "Final outcome"), ("random_layer", "Random layer"), ("end", "End only")]
    ax.set(yticks=range(len(labels)), yticklabels=[v for _,v in labels], xticks=[0,.5,1],
           xlim=(-.03,1.04), ylim=(5.5,-.5))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", color=GRID, lw=.65)
    ax.tick_params(length=0)
    for i,(key, _) in enumerate(labels):
        for j,(dom, color, marker) in enumerate([("cont",BLUE,"o"),("ood",ORANGE,"s")]):
            interval(ax, d.recovery(dom,key), i+(.16 if j else -.16), color, marker)
    legend(fig, [Line2D([],[],color=c,marker=m,label=n,ms=4,lw=1.3)
                 for n,c,m in (("ID donor",BLUE,"o"),("OOD donor",ORANGE,"s"))],2)
    save(fig, "transfer", out)


def attribution(out):
    fig, axes = plt.subplots(1,3,figsize=(6.48,2.45))
    fig.subplots_adjust(left=.062,right=.995,bottom=.34,top=.83,wspace=.4)
    for ax, title in zip(axes, ["(a)  OOD excess risk", "(b)  OOD total risk", "(c)  Direction term"]):
        style(ax,title)
    x=np.arange(5)
    for key, color in [("info", "#93b4cd"), ("bias", ORANGE)]:
        ys = [d.error("ood",j,key) for j in J]
        axes[0].bar(x,ys,.64,color=color,bottom=0 if key=="info" else info)
        if key=="info":
            info=ys
    axes[0].set(xticks=x,xticklabels=J,ylim=(0,.57),yticks=[0,.2,.4])
    for key, c, ls, marker in [("obs_model",BLUE,"-","o"),("obs_train",INK,"--",""),("obs_wide",TEAL,":","s")]:
        axes[1].plot(J,[d.error("ood",j,key) for j in J],color=c,ls=ls,marker=marker,ms=3.5,lw=1.4)
    axes[1].set(xticks=[0,4,8,12,16],yticks=[.5,.7,.9],ylim=(.46,1.05))
    for i, (env,c) in enumerate([("cont",BLUE), ("alt",TEAL)]):
        intervals = [d.layout["windows"][w]["ci"][env+"_direction"]
                     for w in ["full_common","central_10deg","outer_20deg"]]
        y,lo,hi = np.array(intervals).T
        axes[2].bar(np.arange(3)+.18*(2*i-1), y, .34, color=c, yerr=[y-lo,hi-y],
                    error_kw={"ecolor":INK, "elinewidth":.85, "capsize":2})
    axes[2].set(xticks=[0,1,2],xticklabels=["All","Core","Outer"],ylim=(0,.165),yticks=[0,.07,.14])
    axes[2].tick_params(axis="x", labelsize=7.5)
    for ax, lab in zip(axes, ["History length", "History length", "Window"]):
        ax.set_xlabel(lab)
    for bar in axes[2].patches[:3]:
        bar.set_edgecolor("white")
        bar.set_linewidth(.1)
        bar.set_hatch("///")
    legend(fig, [Patch(fc="#93b4cd",label="Info loss"),Patch(fc=ORANGE,label="Bias"),
                 Line2D([],[],marker="o",color=BLUE,label="Wide",ms=3.5),
                 Line2D([],[],ls="--",color=INK,label="Train"),
                 Line2D([],[],ls=":",marker="s",color=TEAL,label="Full circle",ms=3.5),
                 Patch(fc=TEAL,label="Narrow")], 6)
    save(fig, "attribution", out)


def paths(out):
    fig = plt.figure(figsize=(6.48,2.12))
    pale = "#E7EEF3"
    for k, title in enumerate(["(a)  Local combination","(b)  Forward relay"]):
        a=fig.add_axes([.064+.285*k,.22,.256,.59])
        a.axis("off")
        a.set(xlim=(0,2),ylim=(0,2))
        a.set_title(title,pad=9,fontsize=8.65)
        for i in range(2):
            for j in range(2):
                if not k:
                    label=[["Fixed","Fixed"],["First $i$","Last $j$"]][i][j]
                    col=BLUE if i else pale
                else:
                    label=[["Fixed","Last + End"],["Fixed","Fixed"]][i][j]
                    col=ORANGE if not i and j else pale
                a.add_patch(Rectangle((j,1-i),1,1,fc=col,ec="white",lw=2))
                a.text(j+.5,1.5-i,label,ha="center",va="center",
                       fontsize=7.8,color=INK if col==pale else "white")
        fig.text(.192+.285*k,.087,"First half        Last half",ha="center",fontsize=7.6)
    fig.text(.056,.663,"L2–5",ha="right",va="center",fontsize=7.5)
    fig.text(.056,.367,"L1",ha="right",va="center",fontsize=7.5)
    a=fig.add_axes([.726,.25,.255,.56])
    style(a,"",grid="x")
    a.set(yticks=[0,1,2],yticklabels=["Relay","End","Broken"],xticks=[0,.15,.3],ylim=(2.52,-.52),xlim=(-.06,.344))
    for i, key in enumerate(["relay","end","relay_broken"]):
        for j,(dom,col,m) in enumerate([("cont",BLUE,"o"),("ood",ORANGE,"s")]):
            z=d.main[dom,key+".first.slope"]
            interval(a,[z[s] for s in ("estimate","low95","high95")],i+(.15 if j else -.15),col,m)
    fig.text(.642,.875,"(c)  Relay projection",weight="bold",fontsize=8.65)
    fig.text(.826,.038,"●  ID",ha="center",color=BLUE,fontsize=7.8)
    fig.text(.928,.038,"■  OOD",ha="center",color=ORANGE,fontsize=7.8)
    save(fig,"paths",out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=d.ROOT / "build/paper")
    out = p.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    d.check()
    tables(out)
    for render in (setup, generalization, transfer, attribution, paths):
        render(out)
    subprocess.run([sys.executable, "-B", str(d.ROOT/"scripts/layout_contrast.py"),
                    "--root", str(d.ROOT), "--out", str(out)], check=True)
    print(f"Built six figures and five tables in {out}")
