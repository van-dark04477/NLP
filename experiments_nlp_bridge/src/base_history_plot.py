"""Render the Qwen Base controls from checked predictions, without running inference."""
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
import numpy as np

from base_history_stats import DEST, LENGTHS, compile_table, write_table
from figure_style import paper_style, save, ORANGE, OCHRE, MAUVE, TEAL

BLUE = "#23577e"
ARMS = ["fixed_letters", "fixed_reviews","paired"]
SERIES = {
    "fixed_letters": ("0", "20", "40", "60", "100"),
    "fixed_reviews": ("0", "last", "40", "60", "100"),
    "paired": ("forward","reverse","both")
}
STYLE = {
    "0": ("All consistent",ORANGE,"o","-",6.4),
    "20": ("20% opposite",OCHRE,"s",(0,(4,1.7)),4.7),
    "last": ("Last only",OCHRE,"s",(0,(4,1.7)),4.7),
    "40": ("40% opposite",TEAL,"^","-",5.9),
    "60": ("60% opposite",MAUVE,"D",(0,(5,1.5,1.2,1.5)),4.9),
    "100": ("All opposite",BLUE,"v",(0,(3,1.45)),5.9),
    "forward": ("Forward",OCHRE,"^",(0,(4,1.6)),6.0),
    "reverse": ("Reverse",MAUVE,"D",(0,(4,1.4,1.1,1.4)),5.3),
    "both": ("Both correct",ORANGE,"o","-",5.9)
}
TITLES = {
    "fixed_letters": "Fixed A/B sequence, varying reviews",
    "fixed_reviews": "Fixed reviews, varying A/B labels",
    "paired": "Fixed A/B sequence, both mappings"
}


def render(table, arms):
    fig = Figure(figsize=(6.8*len(arms),4.88),dpi=128)
    for j,arm in enumerate(arms):
        paired = arm == "paired"
        ax = fig.add_axes([(j+.101)/len(arms),.173,.863/len(arms),.635])
        ax.set_title("Qwen2.5-1.5B Base  ·  "+TITLES[arm], fontsize=13.3, pad=44)
        ax.set_xticks(LENGTHS)
        ax.set_xlim(0,21)
        ax.set_xlabel("History length J (reviews)", labelpad=3.9, fontsize=11.1)
        ax.set_yticks(range(0,101,20))
        ax.set_ylim(0,105)
        ax.set_ylabel("Success rate (%)" if paired else "Agreement with original mapping (%)",fontsize=11.1)
        if not paired:
            ax.axhline(50,color="#696969",ls=(0,(4,3)),lw=.85,zorder=1)
        for i,code in enumerate(SERIES[arm]):
            name,color,marker,ls,size = STYLE[code]
            x = [k for k in LENGTHS if (arm,code,k) in table]
            q = [table[arm,code,k] for k in x]
            y,lo,hi = np.array([[v[c] for c in ("estimate_pct","lower95_pct","upper95_pct")] for v in q]).T
            ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt="none",ecolor=color,elinewidth=.9,
                        capsize=2.65,capthick=.85,alpha=.88,zorder=2)
            hollow = code in ("0","forward","100")
            ax.plot(x,y,ls=ls,lw=1.75,marker=marker,ms=size,mfc="white" if hollow else color,
                    mec=color if hollow else "white",mew=1.28 if hollow else .64,
                    color=color,zorder=3+i*.1,label=name,clip_on=False)
            if not paired:
                # Label the common ten-review condition, the length in the original noise test.
                val = y[x.index(10)]
                below = code in ("last","20")
                ax.annotate(f"{val:.1f}%", (10,val), xytext=(9, -4.4 if below else 4.4),
                            textcoords="offset points", va="top" if below else "bottom",
                            fontsize=8.5, color=color, ha="left",
                            bbox=dict(boxstyle="square,pad=0.10",fc="white",ec="none",alpha=.90))
        ax.legend(loc="lower center",bbox_to_anchor=(.5,1.025),borderaxespad=0,framealpha=.98,
                  borderpad=.56,fontsize=8.5 if paired else 8.0,handlelength=2.1,
                  handletextpad=.48,columnspacing=1.08,ncol=len(SERIES[arm]))
        if paired:
            note = "160 matched pairs per length. Each mapping is scored against its own answer."
        elif arm == "fixed_letters":
            note = "320 decisions per point. A/B labels and the test review stay fixed within each comparison."
        else:
            note = "320 decisions per point. At one review, “Last only” and “All opposite” coincide."
        second = "Whiskers show 95% bootstrap intervals over 40 groups, stratified by domain."
        fig.text((j+.5325)/len(arms),.047,note,ha="center",va="center",fontsize=8,color="#494949")
        fig.text((j+.5325)/len(arms),.018,second,ha="center",va="center",fontsize=8,color="#494949")
    return fig


def main():
    table = compile_table()
    write_table(table)
    with paper_style(), PdfPages(DEST/"base_history_all.pdf",
              metadata={"Title":"Qwen Base | History controls", "CreationDate":None}) as pdf:
        for arm in ARMS:
            fig = render(table, [arm])
            save(fig,DEST/("base_history_"+arm))
            pdf.savefig(fig)
        save(render(table, ARMS[:2]),DEST/"base_history_controls")


if __name__ == "__main__":
    main()
