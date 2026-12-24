"""5A paper figures. Rebuild from saved logits and responses, without model access."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from figure_style import paper_style, canvas, grouped, save, ORANGE, OCHRE, MAUVE, TEAL, DPI, SIZE
from history_analysis import load, rows, ROOT, OUT, REPS, SEED
from history_alignment import KEYS, DATA as EXTRA
from history_chat import parse

REPORTS=ROOT/"reports"
DIR=REPORTS/"history_figures"
MODELS=("base","instruct")
NAMES=("Base","Instruct")
LEDGER=[]
SOURCES=set()


def read(path):
    SOURCES.add(path)
    return json.loads(path.read_bytes())


def matched(summary, task, cells, metric="relabel"):
    """Each pair has two decisions, so a one-sided success adds half a pair."""
    groups=[]
    for cell in cells:
        bars=[]
        for m in MODELS:
            e=summary[task]["models"][m]["conditions"][cell]
            both=e[metric+"_both"][0]
            forward=(e["code_positive"][0]-both)/2
            reverse=(e["code_negative"][0]-both)/2
            assert np.isclose(2*(forward+reverse), e[metric+"_no_change"][0])
            assert np.isclose(both+forward+reverse,e["correct"]/e["n"])
            parts=np.array([both,forward,reverse])
            assert np.allclose(parts*e["n"],np.round(parts*e["n"]))
            bars.append(dict(parts=100*parts,interval=100*np.array(e["acc"]),
                             n=e["n"],blocks=summary[task]["blocks"],condition=cell))
        groups.append(bars)
    return groups


def alignment(data,scores):
    """Reconstruct contributions by the required operation on the target anchor."""
    summary=read(OUT/"alignment.json")["models"]
    subset=[r for r in data if r["task"]=="pair" and r["shots"]==5 and r["condition"]=="clean"]
    extra=rows(EXTRA)
    SOURCES.add(EXTRA)
    by_model={}
    for m in MODELS:
        path=OUT/(KEYS[m]+".jsonl")
        SOURCES.add(path)
        assert sha256(path.read_bytes()).hexdigest()==read(OUT/(KEYS[m]+"_run.json"))["output_sha256"]
        vals={}
        for r,v in zip(extra,rows(path),strict=True):
            assert r["id"]==v["id"] and sha256(r["prompt"].encode()).hexdigest()==v["prompt_sha256"]
            if r["condition"]=="aligned":
                vals[r["source"]]=1 if v["logit_a"]>=v["logit_b"] else -1
        assert len(vals)==len(subset)==384
        by_model[m]=vals
    groups=[]
    for sign, suffix in [(1,"positive"),(-1,"negative")]:
        cases=[r for r in subset if r["s"]==sign]
        for key in ("original","aligned"):
            cond=key+"_"+suffix
            bars=[]
            for m in MODELS:
                counts=np.zeros(2)
                for r in cases:
                    anchor=int(r["target"].split("_")[0])
                    ans=(scores[m][r["id"]]["pred"] if key=="original"
                         else by_model[m][r["id"]])
                    counts[int(anchor!=r["gold"])]+=int(ans==r["gold"])
                assert len(cases)==192 and counts.sum()==round(192*summary[m][cond][0])
                bars.append(dict(parts=100*counts/len(cases),interval=100*np.array(summary[m][cond]),
                                 n=len(cases),blocks=24,condition=cond))
            groups.append(bars)
    return groups


def chat(data,scores,summary):
    """Compare two evaluation methods on the same Instruct chat inputs."""
    path=OUT/"chat_replies.jsonl"
    SOURCES.add(path)
    assert sha256(path.read_bytes()).hexdigest()==read(OUT/"chat_replies_run.json")["output_sha256"]
    replies={r["id"]:r for r in rows(path)}
    ref=read(OUT/"chat_generation.json")
    select=[r for r in data if r["task"]=="single" and r["condition"]=="clean"]
    domains={r["group"]:r["domain"] for r in select}
    rng=np.random.default_rng(SEED)
    picks=np.hstack([rng.choice([i for i in range(40) if domains[i]==d], size=(REPS,5))
                     for d in sorted(set(domains.values()))])
    groups=[]
    for k in (1,5,10,20):
        cases=[r for r in select if r["shots"]==k]
        bars=[]
        for method in ("first","reply"):
            # Totals use the same denominator, including answers outside A/B.
            counts=np.zeros((40,2))
            for r in cases:
                v=replies[r["id"]]
                assert v["prompt_sha256"]==sha256(r["prompt"].encode()).hexdigest()
                ans=(scores["instruct_chat"][r["id"]]["pred"] if method=="first" else parse(r,v["answer"]))
                counts[r["group"],int(r["s"]<0)]+=int(ans==r["gold"])
            rates=counts.sum(axis=1)/8
            ci=np.r_[rates.mean(),np.quantile(rates[picks].mean(axis=1),[.025,.975])]
            if method=="first":
                assert np.allclose(ci,summary["single"]["models"]["instruct_chat"]["conditions"][f"clean_{k}"]["acc"])
            else:
                assert counts.sum()==ref[f"single_{k}"]["correct"]
            bars.append(dict(parts=100*counts.sum(axis=0)/len(cases),interval=100*ci,n=len(cases),
                             blocks=40,condition=f"clean_{k}"))
        groups.append(bars)
    return groups


def build():
    summary=read(OUT/"analysis.json")
    data,scores,_=load(("base","instruct","instruct_chat"))
    SOURCES.add(ROOT/"data/history.jsonl")
    for m in scores:
        SOURCES.add(OUT/(m+".jsonl"))
    for task in ("single","pair"):
        for m in MODELS:
            for k,v in summary[task]["models"][m]["conditions"].items():
                if k=="mixed_10":
                    continue
                rs=[r for r in data if r["task"]==task and f"{r['condition']}_{r['shots']}"==k]
                idx={(r["group"],r["target"],r["s"],r["order"]):scores[m][r["id"]]["ok"] for r in rs}
                assert len(idx)==v["n"] and sum(idx.values())==v["correct"]
                for flip,metric in ((0,"relabel_both"),(1,"fixed_letters_both")):
                    both=sum(ok and idx[g,t,-s,o^flip] for (g,t,s,o),ok in idx.items() if s==1)
                    assert both==round(v[metric][0]*len(rs)/2)
                for direction,name in ((1,"code_positive"),(-1,"code_negative")):
                    assert sum(ok for (_,_,s,_),ok in idx.items() if s==direction)==round(v[name][0]*len(rs)/2)

    labels=("Both correct","Forward only","Reverse only")
    common=dict(labels=labels,colors=(ORANGE,OCHRE,MAUVE),series=NAMES)
    lengths=[1,5,10,20]
    cells=[f"clean_{k}" for k in lengths]
    single="History length J (reviews)"
    return {
        "single":dict(title="Single-review classification",xlabel=single,ticks=lengths,
                      groups=matched(summary,"single",cells),**common),
        "paired":dict(title="Paired-review classification",xlabel="History length J (pairs)",ticks=lengths[:3],
                      groups=matched(summary,"pair",cells[:3]),**common),
        "fixed_letters":dict(title="Fixed label sequence",xlabel=single,ticks=lengths,
                             groups=matched(summary,"single",cells,"fixed_letters"),**common),
        "label_noise":dict(title="Label errors in ten examples",xlabel="Mislabeled examples",two_lines=True,
                           ticks=["None","Last\nonly","Four\nearlier","Six\nearlier"],
                           groups=matched(summary,"single",["clean_10","last_wrong_10","mixed4_10","mixed6_10"]),
                           **common),
        "alignment":dict(title="Label consistency across five pairs",xlabel="First label and within-pair rule",
                         ticks=["Random\nforward","Shared\nforward","Random\nreverse","Shared\nreverse"],
                         labels=("Keep label","Switch label"),colors=(ORANGE,TEAL),
                         groups=alignment(data,scores),series=NAMES,two_lines=True),
        "chat":dict(title="Instruct chat: scoring methods",xlabel=single,ticks=lengths,
                    labels=("Forward","Reverse"),colors=(OCHRE,TEAL),reference=None,
                    groups=chat(data,scores,summary),series=("A/B","Reply")),
    }


def render(specs):
    fig=canvas(ncols=len(specs))
    for ax,spec in zip(fig.axes,specs):
        grouped(ax,**spec)
    return fig


def log_values(name,spec):
    for tick,bars in zip(spec["ticks"],spec["groups"]):
        for series,bar in zip(spec["series"],bars):
            total,low,high=bar["interval"]
            for label,amount in zip(spec["labels"],bar["parts"]):
                LEDGER.append(dict(panel=name,category=str(tick).replace("\n"," "),condition=bar["condition"],
                    series=series,component=label,contribution_pp=amount,accuracy_pct=total,
                    lower95_pct=low,upper95_pct=high,decisions=bar["n"],material_blocks=bar["blocks"]))


def plot():
    specs=build()
    DIR.mkdir(exist_ok=True)
    LEDGER.clear()
    with paper_style(),PdfPages(REPORTS/"history_figures.pdf",
                                metadata={"Title":"Qwen2.5-1.5B | Experiment 5A","CreationDate":None}) as book:
        for name,spec in specs.items():
            fig=render([spec])
            save(fig,DIR/name)
            book.savefig(fig)
            log_values(name,spec)
        save(render([specs["single"],specs["paired"]]),REPORTS/"history")
        save(render([specs["fixed_letters"],specs["label_noise"]]),DIR/"controls")
    with (DIR/"values.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=LEDGER[0])
        writer.writeheader()
        writer.writerows(LEDGER)
    for name in ("history_plot.py","figure_style.py","history_analysis.py","history_chat.py"):
        SOURCES.add(ROOT/"src"/name)
    meta=dict(python=sys.version.split()[0],matplotlib=mpl.__version__,numpy=np.__version__,dpi=DPI,
              panel_pixels=[round(v*DPI) for v in SIZE],order=list(specs),
              source_sha256={p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCES)},
              intervals="Total accuracy, 95% percentile bootstrap stratified by domain, resampling material blocks.",
              draws=REPS,seed=SEED,parts="Add contribution_pp once per component. Total and intervals repeat per bar.")
    (DIR/"manifest.json").write_bytes((json.dumps(meta,indent=2)+"\n").encode())
    print("Exported",len(specs),"panels and",len(LEDGER),"contributions.")


if __name__=="__main__":
    plot()
