"""Exploratory checks specified in configs/supplement.md. Do not use for gating."""
import argparse
import json
import hashlib
import time
from pathlib import Path
import numpy as np
from analyze import weights, intervals, mean, pred, load

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results'
KEYS=['base','instruct','instruct_chat']

def ab(v):
    return 'A' if v==1 else 'B'

def tasks():
    groups=json.loads((ROOT/'data/groups.json').read_bytes())
    rows=[]
    for b in groups:
        for i,item in enumerate(b["text"]):
            for kind in ['first','same','opposite']:
                pol=item['first_pol']*(-1 if kind=='opposite' else 1)
                for sign in [1,-1]:
                    uid=f"{b['group']}-{i}-{kind}-{sign}"
                    prompt=(f"判断这条评论的情感倾向。正面选{ab(sign)}，负面选{ab(-sign)}。只填A或B。\n"
                            f"评论：{item[kind]}\n答案：")
                    rows.append(dict(id=uid,group=b['group'],domain=b['domain'],condition='single',
                                     orientation=sign,gold=sign*pol,prompt=prompt))
    for line in (ROOT/'data/eval.jsonl').read_bytes().splitlines():
        x=json.loads(line)
        if x["condition"]!="explicit": continue
        header,pair=x['prompt'].split('\n\n')
        rel="相同" if x['r']==1 else "不同"
        op="相同" if x['a']==x['gold'] else "不同"
        prompts={"given_relation":header+f"\n已知这两条评论的情感{rel}。\n\n"+pair,
                 "given_action":f"第二条评论的标签必须与第一条的标签{op}。请补全最后一个标签，只填A或B。\n\n"+pair}
        for task,prompt in prompts.items():
            rows.append(dict(id=task+'-'+x['id'],group=x['group'],domain=x['domain'],condition=task,
                             orientation=x['a'],gold=x['gold'],prompt=prompt))
    assert len({r['id'] for r in rows})==len(rows)==1248
    return rows

def sha(b):return hashlib.sha256(b).hexdigest()

def score(models):
    import torch, transformers
    from run import encode, REVISIONS, dump, load_data
    load_data()
    torch.manual_seed(20261224)
    torch.set_num_threads(3)
    rows=tasks()
    inputs=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode()
    (ROOT/'data/supplement.jsonl').write_bytes(inputs)
    for ckpt in ('base','instruct'):
        src=models/('Qwen2.5-1.5B'+('-Instruct' if ckpt=='instruct' else ''))
        meta=json.loads((src/'manifest.json').read_bytes())
        assert meta['revision']==REVISIONS[ckpt]
        print('Loading',ckpt,flush=True)
        model=transformers.AutoModelForCausalLM.from_pretrained(src,dtype=torch.bfloat16,local_files_only=True,
            trust_remote_code=False,use_safetensors=True,attn_implementation="sdpa").to('cuda').eval()
        with torch.inference_mode():
            for key in ([ckpt] if ckpt=='base' else [ckpt,ckpt+'_chat']):
                start=time.perf_counter()
                tokens,pad,th=encode(src,[x['prompt'] for x in rows],key.endswith('_chat'))
                order=sorted(range(len(rows)),key=lambda i:len(tokens[i]))
                w=model.lm_head.weight[[32,33]].float()
                out=[None]*len(rows)
                for offset in range(0,len(rows),24):
                    indices=order[offset:offset+24]
                    lengths=[len(tokens[i]) for i in indices]
                    ids=torch.tensor([tokens[i]+[pad]*(max(lengths)-len(tokens[i])) for i in indices],device='cuda')
                    h=model.model(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
                    last=h[torch.arange(len(lengths),device='cuda'),torch.tensor(lengths,device='cuda')-1]
                    logits=torch.nn.functional.linear(last.float(),w).cpu().tolist()
                    del h, last
                    for i,(a,b) in zip(indices,logits):
                        out[i]=dict(id=rows[i]['id'],logit_a=a,logit_b=b,g=a-b)
                output=''.join(json.dumps(x,allow_nan=False)+'\n' for x in out).encode()
                (RESULTS/(key+'_supplement.jsonl')).write_bytes(output)
                dump(RESULTS/(key+'_supplement_run.json'),dict(key=key,revision=meta['revision'],tokens_sha256=th,
                    prompts=len(rows),input_sha256=sha(inputs),output_sha256=sha(output),torch=torch.__version__,
                    transformers=transformers.__version__,code_sha256=sha(Path(__file__).read_bytes()),
                    specification_sha256=sha((ROOT/'configs/supplement.md').read_bytes()),seconds=time.perf_counter()-start))
                print('Completed',key,len(out),flush=True)
        del model
        torch.cuda.empty_cache()

def analyze():
    rows=tasks()
    assert rows==list(map(json.loads,(ROOT/'data/supplement.jsonl').read_bytes().splitlines()))
    groups=json.loads((ROOT/'data/groups.json').read_bytes())
    strata={d:[b['group'] for b in groups if b['domain']==d] for d in sorted({b['domain'] for b in groups})}
    w=weights(strata,len(groups))
    mats={}
    for key in KEYS:
        source=(RESULTS/(key+'_supplement.jsonl')).read_bytes()
        meta=json.loads((RESULTS/(key+'_supplement_run.json')).read_bytes())
        assert sha(source)==meta['output_sha256']
        assert sha((ROOT/'data/supplement.jsonl').read_bytes())==meta['input_sha256']
        scored=list(map(json.loads,source.splitlines()))
        assert len(scored)==len(rows) and all(r['id']==x['id'] for r,x in zip(rows,scored))
        combined=[dict(r,**x) for r,x in zip(rows,scored)]
        primary=load(RESULTS/(key+'.jsonl'))
        combined+=[dict(x,orientation=x['a']) for x in primary.values() if x['condition']=='explicit']
        by_group=[]
        for b in groups:
            group_rows=[x for x in combined if x['group']==b['group']]
            scores={}
            for c in ['single','given_relation','given_action','explicit']:
                sub=[x for x in group_rows if x['condition']==c]
                sub.sort(key=lambda r:r['orientation'],reverse=True)
                n=len(sub)//2
                pairs=list(zip(sub[:n],sub[n:]))
                assert n in [4,18] and all(x['gold']==-y['gold'] for x,y in pairs)
                scores[c+'.accuracy']=mean(pred(x)==x['gold'] for x in sub)
                scores[c+'.both_correct']=mean(pred(x)==x['gold'] and pred(y)==y['gold'] for x,y in pairs)
                scores[c+'.p_A']=mean(pred(x)==1 for x in sub)
                if c=='single':
                    for s in [1,-1]:
                        scores[c+'.positive_'+ab(s)]=mean(pred(x)==x['gold'] for x in sub if x['orientation']==s)
                else:
                    for s in [1,-1]:
                        scores[c+('.copy' if s==1 else '.invert')]=mean(pred(x)==x['gold'] for x in sub if x['orientation']*x['gold']==s)
            scores['relation_minus_explicit']=scores['given_relation.accuracy']-scores['explicit.accuracy']
            scores['action_minus_relation']=scores['given_action.accuracy']-scores['given_relation.accuracy']
            by_group.append(scores)
        fields=sorted(by_group[0])
        mats[key]=np.array([[r[k] for k in fields] for r in by_group])
    mats['instruct_minus_base']=mats['instruct']-mats['base']
    mats['chat_minus_instruct']=mats['instruct_chat']-mats['instruct']
    out={key:dict(zip(fields,intervals(mat,w))) for key,mat in mats.items()}
    (RESULTS/'supplement.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
    print({k:{f:round(v[0],4) for f,v in d.items() if f.endswith('accuracy')} for k,d in out.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,help='Score first. Omit to analyze saved predictions only.')
    a=p.parse_args()
    if a.models:score(a.models)
    analyze()
