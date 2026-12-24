"""Replot the 5B single-review results as lines using the measured history lengths."""
import json
from pathlib import Path

import numpy as np

from figure_style import ORANGE, TEAL, canvas, paper_style, save

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = [1, 5, 10, 20]


def single_figure():
    models = json.loads((ROOT/"results/history/analysis.json").read_bytes())["single"]["models"]
    with paper_style():
        fig = canvas()
        ax = fig.axes[0]
        ax.set(title="Single-review classification", xlabel="History length J (reviews)",
               ylabel="Accuracy (%)", xlim=(-.35,21.55), ylim=(40,107))
        ax.set_xticks(LENGTHS)
        ax.set_yticks(range(40,101,10))
        baseline = ax.axhline(50,ls=(0,(4,3)),lw=.85,color="#777777",label="Chance (50%)")
        handles = []
        for name,color,style,marker,size in [
            ("Base",ORANGE,"-","o",6.2), ("Instruct",TEAL,(0,(4,2)),"D",4.2)
        ]:
            obs = [models[name.lower()]["conditions"][f"clean_{j}"] for j in LENGTHS]
            y,lo,hi = np.array([r["acc"] for r in obs]).T * 100
            assert all(np.isclose(y[i],100*r["correct"]/r["n"]) for i,r in enumerate(obs))
            ax.errorbar(LENGTHS,y,yerr=[y-lo,hi-y],fmt="none",ecolor=color,elinewidth=.9,
                        capsize=3,capthick=.9,zorder=2)
            line, = ax.plot(LENGTHS,y,color=color,ls=style,lw=1.6,marker=marker,ms=size,
                            mfc="white" if name=="Base" else color, mec=color if name=="Base" else "white",
                            mew=1.25 if name=="Base" else .65,label=name,zorder=3)
            handles.append(line)
            for x,v,l,u in zip(LENGTHS,y,lo,hi):
                above = (name=="Instruct") != (x==20)
                dx = -5 if (x==1 and above) else 5 if (x==5 and not above) else 0
                ax.annotate(f"{v:.2f}",(x,u if above else l),xytext=(dx,5 if above else -5),
                            textcoords="offset points",ha="center",va="bottom" if above else "top",
                            fontsize=7.6,color="#006e5b" if name=="Instruct" else "#ae4618")
        ax.legend(handles=handles+[baseline],loc="lower right",bbox_to_anchor=(.986,.205),
                  borderpad=.6,handlelength=2.4,fontsize=8)
        return fig


def plot():
    with paper_style():
        save(single_figure(), ROOT/"reports/history_figures/single_line")


if __name__=="__main__":
    plot()
