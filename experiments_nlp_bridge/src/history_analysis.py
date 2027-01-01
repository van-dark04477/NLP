"""Paired analysis of historical examples. No model access. Python 3.12, NumPy."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/history"
MODELS = ["base","instruct","instruct_chat"]
SEED, REPS = 251205, 10000


def rows(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def digest(x):
    return sha256(x).hexdigest()


def load(keys):
    freeze = json.loads((ROOT/"configs/history_freeze.json").read_bytes())
    for name,h in freeze["sha256"].items():
        assert digest((ROOT/name).read_bytes()) == h, name
    data = rows(ROOT/"data/history.jsonl")
    meta, scores, replay = {}, {}, {}
    assert len(data) == freeze["rows"] == len({x["id"] for x in data})
    for m in keys:
        info = meta[m] = json.loads((OUT/f"{m}_run.json").read_bytes())
        assert info["dataset_sha256"] == freeze["sha256"]["data/history.jsonl"]
        assert info["code_sha256"] == freeze["sha256"]["src/history_run.py"]
        path = OUT/f"{m}.jsonl"
        assert info["output_sha256"] == digest(path.read_bytes())
        original = {x["id"]:x for x in rows(ROOT/f"results/{m}.jsonl") if x["condition"]=="clean"}
        comparisons, hashes = [], {}
        scores[m] = {}
        for r,v in zip(data,rows(path),strict=True):
            h = digest(r["prompt"].encode())
            assert v["id"] == r["id"] and h == v["prompt_sha256"]
            pred = 1 if v["logit_a"] >= v["logit_b"] else -1
            g = v["logit_a"] - v["logit_b"]
            assert np.isfinite(g) and 0 <= v["ab_mass"] <= 1.00001
            payload = (g,v["top"],v["ntokens"],v["ab_mass"])
            assert hashes.setdefault(h,payload) == payload
            if v["top"] in (32,33):
                assert pred == (1 if v["top"]==32 else -1)
            scores[m][r["id"]] = dict(v,pred=pred,g=g,ok=pred==r["gold"],
                                     strict=v["top"]==(32 if r["gold"]==1 else 33))
            if r["condition"] == "preface":
                o = original[r["original_id"]]
                assert h == o["prompt_sha256"] and r["gold"] == o["gold"]
                comparisons.append(((o["g"]>=0) == (g>=0), abs(g-o["g"])))
        assert len(comparisons)==384 and len(hashes)==freeze["unique"]
        replay[m] = dict(old_same_decision=sum(x for x,y in comparisons),n=len(comparisons),
                         max_abs_gap_change=max(y for x,y in comparisons))
    if "base" in keys and "instruct" in keys:
        assert meta["base"]["token_ids_sha256"] == meta["instruct"]["token_ids_sha256"]
    return data,scores,replay


def block_metrics(rs,score):
    def stat(r):
        return score[r["id"]]
    def mean(xs):
        v = list(xs)
        assert len(v)>0
        return float(np.mean(v))
    single = rs[0]["task"]=="single"
    m = {}
    m["acc"] = mean(stat(r)["ok"] for r in rs)
    m["greedy"] = mean(stat(r)["strict"] for r in rs)
    m["ab_coverage"] = mean(stat(r)["top"] in (32,33) for r in rs)
    m["ab_mass"] = mean(stat(r)["ab_mass"] for r in rs)
    m["nll"] = mean(np.logaddexp(0,-r["gold"]*stat(r)["g"]) for r in rs)
    m["A_rate"] = mean(stat(r)["pred"]==1 for r in rs)
    m["near_tie"] = mean(abs(stat(r)["g"])<=0.1 for r in rs)
    for s,tag in [(1,"positive"),(-1,"negative")]:
        m["code_"+tag] = mean(stat(r)["ok"] for r in rs if r["s"]==s)
    if rs[0]["shots"]:
        def last(r):
            return 1 if r["prompt"].splitlines()[-(2 if single else 4)][-1]=="A" else -1
        m["copy_last"] = mean(stat(r)["pred"]==last(r) for r in rs)
        m["last_matches_gold"] = mean(last(r)==r["gold"] for r in rs)
        assert m["last_matches_gold"]==0.5
    if not single:
        def anchor(r):
            return int(r["target"].split("_")[0])
        m["copy_anchor"] = mean(stat(r)["pred"]==anchor(r) for r in rs)
        m["need_same"] = mean(stat(r)["ok"] for r in rs if r["gold"]==anchor(r))
        m["need_change"] = mean(stat(r)["ok"] for r in rs if r["gold"]!=anchor(r))
    idx = {(r["order"],r["s"],r["target"]):stat(r) for r in rs}
    assert len(idx)==len(rs)==(8 if single else 16)
    targets = sorted({r["target"] for r in rs})
    for flip,tag in [(False,"relabel"),(True,"fixed_letters")]:
        pairs = [(idx[o,1,t],idx[o^int(flip),-1,t]) for o in (0,1) for t in targets]
        m[tag+"_both"] = mean(x["ok"] and y["ok"] for x,y in pairs)
        m[tag+"_neither"] = mean(not x["ok"] and not y["ok"] for x,y in pairs)
        m[tag+"_no_change"] = mean(x["pred"]==y["pred"] for x,y in pairs)
        assert abs(m["acc"]-m[tag+"_both"]-0.5*m[tag+"_no_change"])<1e-12
    m["all_targets"] = mean(all(idx[o,s,t]["ok"] for t in targets) for o in (0,1) for s in (-1,1))
    m["all_crossed"] = mean(all(idx[o,s,t]["ok"] for t in targets for s in (-1,1)) for o in (0,1))
    return m


def evaluate(data,scores,replay):
    rng = np.random.default_rng(SEED)
    report = dict(meta=dict(draws=REPS,seed=SEED,CI="estimate, 2.5 and 97.5 percentiles, paired by domain and block",
                  acc="A vs B",greedy="unconstrained first token exactly the expected letter",
                  relabel="same reviews, opposite assignment",fixed_letters="mirror reviews and opposite assignment",
                  all_targets="correct on every query under one history",all_crossed="correct on every query under both assignments",
                  nll="binary natural log loss",mixed="equal average of mixed4 and mixed6"),replay=replay)
    blocks_out=[]
    for task in ("single","pair"):
        ds = {r["group"]:r["domain"] for r in data if r["task"]==task}
        ids = sorted(ds)
        resample=np.hstack([rng.choice([i for i in ids if ds[i]==d],size=(REPS,sum(v==d for v in ds.values())))
                            for d in sorted(set(ds.values()))])
        assert ids==list(range(40 if task=="single" else 24))
        def ci(v):
            return [float(np.mean(v)), *np.quantile(v[resample].mean(1),[.025,.975]).tolist()]
        grouped = defaultdict(lambda:defaultdict(list))
        for r in data:
            if r["task"]==task:
                grouped[f"{r['condition']}_{r['shots']}"][r["group"]].append(r)
        results = report[task] = dict(blocks=len(ids),models={},comparisons={})
        arrays={}
        for m,sc in scores.items():
            table = arrays[m] = {}
            dest = results["models"][m] = dict(conditions={},contrasts={})
            for name,group in grouped.items():
                assert set(group)==set(ids)
                block = [block_metrics(group[i],sc) for i in ids]
                table[name] = {k:np.array([b[k] for b in block]) for k in block[0]}
                for i,b in enumerate(block):
                    blocks_out.append(dict(model=m,task=task,condition=name,group=i,domain=ds[i],**b))
            if task=="single":
                table["mixed_10"] = {k:(v+table["mixed6_10"][k])/2 for k,v in table["mixed4_10"].items()}
            for name,metrics in table.items():
                n = len(ids)*(8 if task=="single" else 16)*(2 if name=="mixed_10" else 1)
                dest["conditions"][name] = dict(n=n,correct=round(n*metrics["acc"].mean()),
                                                **{k:ci(v) for k,v in metrics.items()})
            comparisons = [("clean_5","clean_1"),("clean_10","clean_5")]
            if task=="single":
                comparisons += [("clean_20","clean_10"),("clean_20","clean_5"),
                                ("clean_10","mixed_10"),("clean_10","last_wrong_10")]
            else:
                comparisons += [("clean_5","preface_5")]
            for a,b in comparisons:
                dest["contrasts"][f"{a}_minus_{b}"]={k:ci(table[a][k]-table[b][k])
                    for k in ("acc","greedy","relabel_both","fixed_letters_both","all_crossed")}
        for a,b in (("instruct","base"),("instruct_chat","instruct")):
            if a in scores and b in scores:
                results["comparisons"][f"{a}_minus_{b}"]={name:ci(v["acc"]-arrays[b][name]["acc"])
                                                           for name,v in arrays[a].items()}
    return report,blocks_out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--preview",nargs="+",choices=MODELS,help="no writes, print available subsets")
    args=ap.parse_args()
    results,blocks=evaluate(*load(args.preview or MODELS))
    print(results["replay"])
    for task in ("single","pair"):
        for m,tbl in results[task]["models"].items():
            print(task,m,"correct, n, acc, greedy, AB coverage, paired, same letters, crossed, last, anchor")
            for k,row in tbl["conditions"].items():
                print(k,row["correct"],row["n"],*(round(row[f][0]*100,2) if f in row else "-"
                    for f in ("acc","greedy","ab_coverage","relabel_both","fixed_letters_both","all_crossed","copy_last","copy_anchor")))
    if not args.preview:
        (OUT/"analysis.json").write_bytes((json.dumps(results,indent=2,ensure_ascii=False)+"\n").encode())
        fields=list(dict.fromkeys(k for row in blocks for k in row))
        with (OUT/"blocks.csv").open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(blocks)


if __name__ == "__main__":
    main()
