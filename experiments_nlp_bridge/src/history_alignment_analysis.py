"""Compare identical five-pair materials under different anchor codes."""
import json
from collections import defaultdict
import numpy as np
from history_alignment import DATA, FREEZE, KEYS, design, digest
from history_analysis import ROOT, OUT, rows, load, REPS, SEED


def analyze():
    freeze = json.loads(FREEZE.read_bytes())
    for name,h in freeze["sha256"].items():
        assert digest((ROOT/name).read_bytes())==h
    extra,raw=design()
    assert DATA.read_bytes()==raw
    data,scores,_=load(KEYS)
    base = {x["id"]:x for x in data if x["task"]=="pair" and x["condition"]=="clean" and x["shots"]==5}
    assert len(base)==384
    domains = {x["group"]:x["domain"] for x in base.values()}
    rng=np.random.default_rng(SEED)
    picks=np.hstack([rng.choice([i for i in range(24) if domains[i]==d],size=(REPS,3))
                      for d in sorted(set(domains.values()))])
    def ci(v):
        assert v.shape==(24,)
        return [float(v.mean()),*np.quantile(v[picks].mean(1),[.025,.975]).tolist()]
    results=dict(n_per_condition=384,blocks=24,draws=REPS,
                 note="Score against the within-pair key. Opposed prompts have a competing, opposite global key.",
                 models={},numeric_checks={})
    tokenhashes={}
    for key,alias in KEYS.items():
        meta=json.loads((OUT/f"{alias}_run.json").read_bytes())
        path=OUT/f"{alias}.jsonl"
        tokenhashes[key]=meta["token_ids_sha256"]
        assert digest(path.read_bytes())==meta["output_sha256"] and digest(raw)==meta["dataset_sha256"]
        assert meta["code_sha256"]==freeze["sha256"]["src/history_run.py"]
        pred={("original",i):s["pred"] for i,s in scores[key].items() if i in base}
        greedy={("original",i):s["strict"] for i,s in scores[key].items() if i in base}
        byhash={s["prompt_sha256"]:s for i,s in scores[key].items() if i in base}
        checks=results["numeric_checks"][key]=dict(repeats=0,changed=[],accuracy_if_reusing_original={})
        reused=defaultdict(list)
        for r,v in zip(extra,rows(path),strict=True):
            ref=base[r["source"]]
            assert v["id"]==r["id"] and digest(r["prompt"].encode())==v["prompt_sha256"]
            assert r["gold"]==ref["gold"] and r["prompt"].split("\n\n")[-1]==ref["prompt"].split("\n\n")[-1]
            assert v["ntokens"]==scores[key][r["source"]]["ntokens"]
            pred[r["condition"],r["source"]]=1 if v["logit_a"]>=v["logit_b"] else -1
            greedy[r["condition"],r["source"]]=v["top"]==(32 if r["gold"]==1 else 33)
            choice=pred[r["condition"],r["source"]]
            if v["prompt_sha256"] in byhash:
                checks["repeats"]+=1
                first=byhash[v["prompt_sha256"]]
                if choice!=first["pred"]:
                    checks["changed"].append(dict(id=r["id"],first=first["g"],repeat=v["logit_a"]-v["logit_b"]))
                choice=first["pred"]
            reused[r["condition"]].append(int(choice==r["gold"]))
        assert checks["repeats"]==16
        checks["accuracy_if_reusing_original"]={k:float(np.mean(v)) for k,v in reused.items()}
        idx={(r["group"],r["order"],r["s"],r["target"]):i for i,r in base.items()}
        assert len(pred)==1152 and len(idx)==384
        block=defaultdict(lambda:[[] for _ in range(24)])
        for i,r in base.items():
            g=r["group"]
            j=idx[g,r["order"],r["s"],str(-int(r["target"].split("_")[0]))+"_"+r["target"].split("_")[1]]
            assert base[j]["gold"]==-r["gold"]
            for c in ("original","aligned","opposed"):
                ok=pred[c,i]==r["gold"]
                block[c][g].append(ok)
                block[c+"_greedy"][g].append(greedy[c,i])
                block[c+("_positive" if r["s"]==1 else "_negative")][g].append(ok)
            block["opposed_global"][g].append(pred["opposed",i]!=r["gold"])
            block["changed_history_flips_answer"][g].append(pred["aligned",i]!=pred["opposed",i])
            block["changed_anchor_flips_answer"][g].append(pred["aligned",i]!=pred["opposed",j])
            block["both_follow_local"][g].append(pred["aligned",i]==r["gold"] and pred["opposed",j]==base[j]["gold"])
            block["both_follow_global"][g].append(pred["aligned",i]==r["gold"] and pred["opposed",j]==r["gold"])
            block["original_anchor_flip"][g].append(pred["original",i]!=pred["original",j])
        arr={k:np.mean(b,axis=1) for k,b in block.items()}
        arr["aligned_minus_original"]=arr["aligned"]-arr["original"]
        arr["aligned_minus_opposed"]=arr["aligned"]-arr["opposed"]
        results["models"][key]={k:ci(v) for k,v in arr.items()}
    assert tokenhashes["base"]==tokenhashes["instruct"]
    return results


if __name__=="__main__":
    summary=analyze()
    (OUT/"alignment.json").write_bytes((json.dumps(summary,indent=2)+"\n").encode())
    for k,v in summary["models"].items():
        print(k)
        for metric,ci in v.items():
            print(metric,*(round(100*z,2) for z in ci))
