"""Project plot defaults based on Phase I, report_e4.py. No global rcParams edits."""
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ORANGE, OCHRE, MAUVE, TEAL = "#ca602c", "#9f7620", "#9a5689", "#00826d"
PALETTE = (ORANGE, OCHRE, MAUVE, TEAL, "#205986", "#627089")
# Reference canvas at 384 dpi. PDF and SVG retain the vector primitives.
DPI = 384
SIZE = (1872 / DPI, 1557 / DPI)
WIDTH = .38


@contextmanager
def paper_style():
    with mpl.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.titleweight":"normal", "axes.labelsize":10, "axes.linewidth":.8,
        "axes.spines.right":False, "axes.spines.top":False,
        "axes.grid":True, "axes.axisbelow":True, "grid.alpha":.22, "grid.color":"#b0b0b0",
        "grid.linewidth":.8, "axes.prop_cycle":mpl.cycler(color=PALETTE),
        "figure.facecolor":"white", "axes.facecolor":"white", "savefig.facecolor":"white",
        "axes.labelcolor":"black", "text.color":"black", "xtick.color":"black", "ytick.color":"black",
        "xtick.major.size":3.5, "ytick.major.size":3.5, "xtick.major.width":.8,
        "ytick.major.width":.8, "hatch.linewidth":1.0, "legend.fontsize":7.2,
        "legend.frameon":True, "legend.framealpha":.86, "legend.edgecolor":"#cfcfcf",
        "legend.fancybox":True, "pdf.fonttype":42, "ps.fonttype":42, "svg.fonttype":"none",
        "svg.hashsalt":"ICL-paper", "savefig.transparent":False,
    }):
        yield


def canvas(ncols=1, nrows=1):
    """One or more reference-sized axes with fixed, equal plot areas."""
    fig=Figure(figsize=(SIZE[0]*ncols,SIZE[1]*nrows),dpi=128)
    for row in range(nrows):
        for col in range(ncols):
            fig.add_axes([(col+.128)/ncols, (nrows-1-row+.133)/nrows, .811/ncols, .792/nrows])
    return fig


def grouped(ax, title, xlabel, ticks, groups, labels, colors, series=("Base", "Instruct"),
            ylabel="Accuracy (%)", top=126, reference=50, two_lines=False):
    """Pairs of genuinely additive bars. Each group lists left and right data dicts.

    Heights, limits and interval endpoints use the same units. The whiskers refer
    to the total, never to the sum of intervals fitted on individual components.
    """
    assert len(groups)==len(ticks) and len(colors)==len(labels)
    x=np.arange(len(ticks))
    ax.set_title(title,pad=6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x,ticks)
    margin=WIDTH+.05*(len(ticks)-1+2*WIDTH)
    ax.set_xlim(-margin,len(ticks)-1+margin)
    ax.set_ylim(0,top)
    ax.set_yticks(np.arange(0, min(100,top-3)+1,20))
    if two_lines:
        # Retain the same overall canvas, reserving a line for the second part of each tick.
        bounds=ax.get_position()
        delta=.041*bounds.height/.792
        ax.set_position([bounds.x0,bounds.y0+delta,bounds.width,bounds.height-delta])
        ax.tick_params(axis="x",labelsize=8.5)
    if reference is not None:
        ax.axhline(reference,ls=(0,(4,3)),lw=.75,color="#535353",alpha=.80,zorder=2.2)
    handles=[]
    for i, (name, marker) in enumerate(zip(series,("_","o"))):
        buckets=[v[i] for v in groups]
        values=np.array([v["parts"] for v in buckets])
        total,lo,hi=np.array([v["interval"] for v in buckets]).T
        assert values.shape==(len(ticks),len(colors)) and values.min()>=-1e-9
        assert np.allclose(values.sum(axis=1),total,rtol=0,atol=1e-9)
        assert np.all((lo>=0)&(hi<=100)&(lo<=total)&(total<=hi))
        at=x+(i-.5)*WIDTH
        bottom=np.zeros_like(total)
        for part,color in zip(values.T,colors):
            ax.bar(at,part,width=WIDTH,bottom=bottom,color=color,hatch="//" if i else "",
                   edgecolor="white" if i else "none",linewidth=.35 if i else 0,
                   alpha=.78 if i else .90,zorder=2)
            bottom+=part
        ax.errorbar(at,total,yerr=[total-lo,hi-total],fmt="none",ecolor="black",
                    elinewidth=.57,capthick=.57,capsize=1.9,zorder=3)
        ms=5 if i==0 else 4
        ax.plot(at,total,marker=marker,linestyle="none",ms=ms,mew=1.05,color="black",zorder=4)
        handles.append(Line2D([],[],linestyle="none",color="black",marker=marker,
                              markersize=ms,markeredgewidth=1.05,
                              label=name+(" (hatched)" if i else " (left)")))
    parts=[Patch(facecolor=c,alpha=.9,edgecolor="none",label=l) for l,c in zip(labels,colors)]
    # Keep the black symbols together and the stacked components in bottom-up order.
    leg=ax.legend(handles=parts+handles if len(parts)>2 else handles+parts,ncol=2,
                  loc="upper right",handletextpad=.65,columnspacing=1.28,borderaxespad=.55)
    return leg


def save(fig, stem):
    stem=Path(stem)
    stem.parent.mkdir(exist_ok=True,parents=True)
    for kind in ("png","pdf","svg"):
        meta={"Creator":"ICL / Matplotlib"}
        if kind=="pdf":
            meta["CreationDate"]=None
        if kind=="svg":
            meta["Date"]=None
        fig.savefig(stem.with_suffix("."+kind),dpi=DPI,metadata=meta)
