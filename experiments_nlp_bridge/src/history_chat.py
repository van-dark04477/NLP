"""Exploratory greedy chat continuation. Parse an explicit answer to the actual query only."""
import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path
import re
import time

from history_analysis import ROOT, OUT, rows, digest


def sample():
    return [r for r in rows(ROOT/"data/history.jsonl") if r["condition"]=="clean"
            and r["shots"] in ((1,5,10,20) if r["task"]=="single" else (5,10))]


def generate(args):
    import torch
    import transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig
    from history_run import read_data,verify
    _,data_hash=read_data()
    path=args.models/"Qwen2.5-1.5B-Instruct"
    info=verify(path,"instruct")
    torch.set_num_threads(3)
    torch.manual_seed(251205)
    data=sample()
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side="left")
    inputs=[tok.apply_chat_template([dict(role="user",content=r["prompt"])],tokenize=False,
                                     add_generation_prompt=True) for r in data]
    lengths=[len(v.ids) for v in tok.backend_tokenizer.encode_batch(inputs,add_special_tokens=False)]
    order=sorted(range(len(inputs)),key=lengths.__getitem__,reverse=True)
    meta=dict(dataset_sha256=data_hash,revision=info["revision"],pytorch=torch.__version__,
              transformers=transformers.__version__,batch=args.batch,n=len(data),max_new_tokens=40,
              do_sample=False,penalty=1.0,code_sha256=digest(Path(__file__).read_bytes()))
    if args.after_alignment:
        for i in range(360):
            if (OUT/"instruct_aligned_chat_run.json").exists():
                break
            time.sleep(5)
        else:
            raise RuntimeError("previous job did not finish")
    print("Starting chat generation",meta,flush=True)
    model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,attn_implementation="sdpa",
            local_files_only=True,use_safetensors=True).to("cuda").eval()
    cfg=GenerationConfig(do_sample=False,max_new_tokens=40,pad_token_id=tok.pad_token_id,
                         eos_token_id=model.generation_config.eos_token_id,use_cache=True)
    cache=args.models.parent/"scores"/("free-"+digest(json.dumps(meta).encode())+".jsonl")
    pred={x["id"]:x for x in rows(cache)} if cache.exists() else {}
    remain=[i for i in order if data[i]["id"] not in pred]
    with torch.inference_mode(),cache.open("a",encoding="utf8") as f:
        for start in range(0,len(remain),args.batch):
            batch=remain[start:start+args.batch]
            encoded=tok([inputs[i] for i in batch],padding=True,add_special_tokens=False,
                        return_tensors="pt").to("cuda")
            y=model.generate(**encoded,generation_config=cfg)[:,encoded.input_ids.shape[1]:]
            for i,seq in zip(batch,y.tolist()):
                end=next((j for j,v in enumerate(seq) if v in cfg.eos_token_id),len(seq))
                x=dict(id=data[i]["id"],prompt_sha256=digest(data[i]["prompt"].encode()),
                       answer=tok.decode(seq[:end],skip_special_tokens=False),truncated=end==len(seq))
                pred[x["id"]]=x
                f.write(json.dumps(x,ensure_ascii=False)+"\n")
            f.flush()
            if start%(args.batch*10)==0:
                print("chat",len(pred),"/",len(data),flush=True)
    raw="".join(json.dumps(pred[x["id"]],ensure_ascii=False)+"\n" for x in data).encode()
    (OUT/"chat_replies.jsonl").write_bytes(raw)
    meta["output_sha256"]=digest(raw)
    (OUT/"chat_replies_run.json").write_bytes((json.dumps(meta,indent=2)+"\n").encode())


def parse(r,text):
    # Accept direct answers and exact repeats of the target. Ignore continuations
    # only after a full answer line. Do not take an answer to an invented review.
    q=r["prompt"].splitlines()[-1].split("：",1)[1].split("，标签")[0]
    line=text.strip().split("\n",1)[0].strip()
    pattern=r"(?:(?:评论|乙)\s*[:：]\s*)?"+re.escape(q)+r"\s*[,，]?\s*"
    short=r"(?:标签\s*[:：]\s*)?([AB])\s*[。.!！]?"
    match=re.fullmatch(short,line) or re.fullmatch(pattern+short,line)
    if not match:
        return 0
    return 1 if match[1]=="A" else -1


def analyze():
    meta=json.loads((OUT/"chat_replies_run.json").read_bytes())
    assert digest((ROOT/"data/history.jsonl").read_bytes())==meta["dataset_sha256"]
    path=OUT/"chat_replies.jsonl"
    assert digest(path.read_bytes())==meta["output_sha256"]
    summary=defaultdict(Counter)
    for r,x in zip(sample(),rows(path),strict=True):
        assert r["id"]==x["id"] and digest(r["prompt"].encode())==x["prompt_sha256"]
        pred=parse(r,x["answer"])
        z=summary[f"{r['task']}_{r['shots']}"]
        z.update(n=1,parsed=int(pred!=0),correct=int(pred==r["gold"]),truncated=int(x["truncated"]))
    raw=json.dumps(summary,ensure_ascii=False,indent=2)+"\n"
    (OUT/"chat_generation.json").write_bytes(raw.encode())
    print(raw)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--after-alignment",action="store_true")
    args=p.parse_args()
    if args.models:
        generate(args)
    analyze()
