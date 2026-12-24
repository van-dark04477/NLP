"""Exploratory paired ablation on the same five-pair prompts. Run after history_design.py."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from history_design import ROOT, read, letter, write_once

OUT = ROOT/"results/history"
DATA = ROOT/"data/history_alignment.jsonl"
FREEZE = ROOT/"configs/history_alignment.json"
KEYS = dict(base="base_aligned",instruct="instruct_aligned",instruct_chat="instruct_aligned_chat")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def design():
    pol = {t:p for vals in read("data/reviews.json").values()
           for key,p in (("pos",1),("neg",-1)) for t in vals[key]}
    data = list(map(json.loads,(ROOT/"data/history.jsonl").read_bytes().splitlines()))
    records = []
    for r in data:
        if (r["task"],r["condition"],r["shots"])!=("pair","clean",5):
            continue
        a,rel=map(int,r["target"].split("_"))
        pairs = r["prompt"].split("\n\n")
        target = pairs[-1]
        def parse(line):
            return re.fullmatch(r"[甲乙]：(.+)，标签：([AB]?)",line).groups()
        (first,lab),(second,blank)=map(parse,target.splitlines())
        assert lab==letter(a) and not blank and pol[first]*pol[second]==rel
        assert r["gold"]==a*rel*r["s"]
        for c,sign in (("aligned",1),("opposed",-1)):
            code = a*pol[first]*sign
            prefix=[]
            for pair in pairs[:-1]:
                u,v=pair.splitlines()
                (x,la),(y,lb)=parse(u),parse(v)
                ua,vb=letter(code*pol[x]),letter(code*r["s"]*pol[y])
                assert (ua==la)==(vb==lb)
                prefix.append(u[:-1]+ua+"\n"+v[:-1]+vb)
            prompt="\n\n".join(prefix+[target])
            assert re.sub("[AB]","",prompt)==re.sub("[AB]","",r["prompt"])
            assert code*r["s"]*pol[second]==sign*r["gold"]
            records.append(dict(r,id=c+"-"+r["id"],source=r["id"],condition=c,prompt=prompt))
    assert len(records)==len({x["prompt"] for x in records})==768
    ix={(x["group"],x["order"],x["s"],x["condition"],x["target"]):x for x in records}
    for (g,m,s,c,t),r in ix.items():
        if c=="aligned":
            a,b=map(int,t.split("_"))
            other=ix[g,m,s,"opposed",f"{-a}_{b}"]
            assert r["gold"]==-other["gold"]
            assert r["prompt"].split("\n\n")[:-1]==other["prompt"].split("\n\n")[:-1]
            assert sum(x!=y for x,y in zip(r["prompt"],other["prompt"]))==1
    raw="".join(json.dumps(x,ensure_ascii=False)+"\n" for x in records).encode()
    return records,raw


def freeze():
    records,raw=design()
    write_once(DATA,raw)
    sources=["configs/history_alignment.md","src/history_alignment.py","src/history_design.py",
             "src/history_run.py","src/run.py","data/reviews.json","data/history.jsonl",
             "data/history_alignment.jsonl"]
    spec=dict(prompts=len(records),sha256={k:digest((ROOT/k).read_bytes()) for k in sources})
    write_once(FREEZE,(json.dumps(spec,indent=2)+"\n").encode())
    print(spec,flush=True)
    return records,digest(raw)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--key",nargs="+",choices=list(KEYS),default=list(KEYS))
    p.add_argument("--after-main",action="store_true",help="wait for the ongoing main run to release the GPU")
    args=p.parse_args()
    records,digest_data=freeze()
    if args.models:
        import time
        import torch
        from history_run import score, read_data
        read_data()
        if args.after_main:
            for i in range(360):
                if (OUT/"instruct_chat_run.json").exists():
                    break
                time.sleep(5)
            else:
                raise RuntimeError("main run did not finish within 30 minutes")
        torch.set_num_threads(3)
        torch.manual_seed(251205)
        for key in args.key:
            score(args,KEYS[key],records,digest_data)
            torch.cuda.empty_cache()
