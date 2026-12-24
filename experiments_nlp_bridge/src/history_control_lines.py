"""5B line charts, with checks against the individual model decisions."""
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import csv
import json
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from figure_style import ORANGE, TEAL, canvas, paper_style, save
from history_analysis import OUT, ROOT, load, REPS, SEED
from history_line import LENGTHS, single_figure

DEST = ROOT / "reports/history_figures"
MODELS = ("Base","Instruct")
CLEAN = [f"clean_{k}" for k in LENGTHS]
ERRORS = ["clean_10", "last_wrong_10", "mixed4_10", "mixed6_10"]
TICKS = ["None", "Last\nonly", "4 of first 9", "6 of first 9"]
PARTS = ["Both correct", "Forward only", "Reverse only"]


def data_table():
    rows,scores,_=load(["base","instruct"])
    rows=[r for r in rows if r["task"]=="single"]
    stats=json.loads((OUT/"analysis.json").read_bytes())["single"]["models"]
    # Match the domain-stratified resampling plan in history_analysis.evaluate.
    domains={r["group"]:r["domain"] for r in rows}
    rng=np.random.default_rng(SEED)
    draws=np.hstack([rng.choice([i for i in range(40) if domains[i]==d],size=(REPS,5))
                     for d in sorted(set(domains.values()))])
    plots=defaultdict(dict)
    for experiment,cells in [("fixed",CLEAN),("noise",ERRORS)]:
        for model in MODELS:
            results=[]
            for key in cells:
                obs=stats[model.lower()]["conditions"][key]
                picked=[r for r in rows if f"{r['condition']}_{r['shots']}"==key]
                ix={(r["group"],r["order"],r["s"],r["target"]):r for r in picked}
                assert len(picked)==len(ix)==320
                parts=np.zeros((40,3))
                for (g,o,s,t),r in ix.items():
                    if s!=1:
                        continue
                    twin=ix[g,1-o if experiment=="fixed" else o,-1,t]
                    assert r["gold"]==-twin["gold"]
                    a,b=r["prompt"].splitlines(),twin["prompt"].splitlines()
                    assert a[-1]==b[-1]
                    if experiment=="fixed":
                        assert [v[-1] for v in a]==[v[-1] for v in b]
                    else:
                        assert all(p[:-1]==q[:-1] and p[-1]!=q[-1] for p,q in zip(a[:-1],b[:-1]))
                    first=scores[model.lower()][r["id"]]["ok"]
                    second=scores[model.lower()][twin["id"]]["ok"]
                    # One block has four pairs, or eight individual decisions.
                    parts[g]+=np.array([2*(first and second),first and not second,second and not first])/8
                all_values=np.column_stack([parts.sum(axis=1),parts])
                estimates=all_values.mean(axis=0)
                ci=np.quantile(all_values[draws].mean(1),[.025,.975],axis=0)
                table=np.column_stack([estimates,ci.T])
                both="fixed_letters_both" if experiment=="fixed" else "relabel_both"
                assert np.allclose(table[:2],[obs["acc"],obs[both]])
                assert int(round(320*estimates[0]))==obs["correct"]
                assert np.isclose(estimates[1]+2*estimates[2],obs["code_positive"][0])
                assert np.isclose(estimates[1]+2*estimates[3],obs["code_negative"][0])
                results.append(100*table)
            plots[experiment][model]=np.asarray(results)
    return plots


def draw(ax,table,experiment,metric,detail=False):
    fixed=experiment=="fixed"
    x=LENGTHS if fixed else list(range(4))
    ax.set_xlim((-.6,21.7) if fixed else (-.34,3.34))
    if detail:
        ax.set_title(PARTS[metric-1],pad=6)
        ax.set_ylabel("Contribution to accuracy (pp)")
    else:
        ax.set_title("Fixed label sequence" if fixed else "Label errors in ten examples",pad=6)
        ax.set_ylabel("Both predictions correct (%)" if fixed else "Accuracy vs. original labels (%)")
    if fixed:
        ax.set_xticks(x)
        ax.set_xlabel("History length J (reviews)")
    else:
        ax.set_xticks(x,TICKS,fontsize=8.4)
        ax.set_xlabel("Mislabeled examples")
        box=ax.get_position()
        ax.set_position([box.x0,box.y0+.040,box.width,box.height-.040])
    ax.set_ylim(0,110 if metric<2 else 32)
    ax.set_yticks(range(0,101,20) if metric<2 else range(0,31,5))
    if not fixed and metric==0:
        ax.axhline(50,ls=(0,(4,3)),lw=.85,color="#777777",zorder=1)
    for m,(color,ls,marker,ms) in zip(MODELS,[(ORANGE,"-","o",6.3),(TEAL,(0,(4,2)),"D",4.4)]):
        y,lo,hi=table[experiment][m][:,metric,:].T
        ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt="none",ecolor=color,elinewidth=.9,
                    capsize=3,capthick=.9,zorder=2)
        base=m=="Base"
        ax.plot(x,y,color=color,ls=ls,lw=1.65,marker=marker,ms=ms,
                mfc="white" if base else color,mec=color if base else "white",
                mew=1.25 if base else .6,label=m,zorder=3)
        if detail:
            continue
        # Label both series at the true x position, even for overlapping intervals.
        for i,(xi,v,l,u) in enumerate(zip(x,y,lo,hi)):
            above=(not base) != (i==3)
            dx,dy,ha=0,4.6 if above else -4.6,"center"
            ordinate=u if above else l
            if fixed and i==0:
                if base:
                    dx,dy,ha,ordinate=7,0,"left",v
                else:
                    dx=-6
            if fixed and i==1 and base:
                dx=7
            if not fixed and i==2:
                dx=7 if above else -9
            if not fixed and i==3 and base:
                dx=7
            text=str(Decimal(str(float(v))).quantize(Decimal(".01"),rounding=ROUND_HALF_UP))
            ax.annotate(text,(xi,ordinate),xytext=(dx,dy),textcoords="offset points",
                        ha=ha,va="center" if dy==0 else ("bottom" if above else "top"),
                        fontsize=7.5,color="#ad4516" if base else "#006b59")
    loc=("lower right" if fixed else "lower left") if metric<2 else "upper right"
    ax.legend(loc=loc,fontsize=8,borderpad=.60,handlelength=2.6,borderaxespad=.8)


def plot():
    table=data_table()
    DEST.mkdir(exist_ok=True,parents=True)
    with paper_style(),PdfPages(DEST/"5B_lines.pdf",metadata={"Title":"5B | Single-review classification",
                                                               "CreationDate":None}) as book:
        main=single_figure()
        save(main,DEST/"single_line")
        book.savefig(main)
        dual=canvas(ncols=2)
        for i,(exp,metric,stem) in enumerate([("fixed",1,"fixed_letters_line"),("noise",0,"label_noise_line")]):
            fig=canvas()
            draw(fig.axes[0],table,exp,metric)
            draw(dual.axes[i],table,exp,metric)
            save(fig,DEST/stem)
            book.savefig(fig)
        save(dual,DEST/"controls_line")
        for exp,stem in [("fixed","fixed_components_line"),("noise","noise_components_line")]:
            fig=canvas(ncols=3)
            for i,ax in enumerate(fig.axes,1):
                draw(ax,table,exp,i,detail=True)
            title="Fixed label sequence" if exp=="fixed" else "Label errors in ten examples"
            fig.set_size_inches(fig.get_figwidth(),fig.get_figheight()+.36)
            for ax in fig.axes:
                b=ax.get_position()
                factor=(fig.get_figheight()-.36)/fig.get_figheight()
                ax.set_position([b.x0,b.y0*factor,b.width,b.height*factor])
            fig.suptitle(title,y=.982,fontsize=13)
            save(fig,DEST/stem)
            book.savefig(fig)
    with (DEST/"5B_lines.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["control","condition","model","measure","unit","estimate","lower95","upper95",
                    "decisions","matched_pairs","blocks"])
        for exp,cells in [("fixed",CLEAN),("noise",ERRORS)]:
            for m in MODELS:
                for key,obs in zip(cells,table[exp][m]):
                    for j,stats in enumerate(obs):
                        w.writerow([exp,key,m,(["Accuracy"]+PARTS)[j],
                                    "%" if j<2 else "pp",*stats,320,160,40])


if __name__=="__main__":
    plot()
