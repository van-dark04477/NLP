"""Exploratory diagnostic tables. Keep the frozen primary gate unchanged."""
import json
import hashlib
from pathlib import Path
import numpy as np
from analyze import (load, validate, summarize_group, weights, intervals, mean,
                     pred, insert, aggregate)

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT / "results"
def digest(name):
    return hashlib.sha256(name.read_bytes()).hexdigest()

def extra(rows, groups):
    tab = {}
    for key in ('semantic','explicit','clean','conflict','nohist','masked','broken'):
        block = [r for r in rows if r['condition']==key]
        def put(k,v):
            tab[(key,k)]=v
        def acc(sub):
            return mean(pred(x)==x['gold'] for x in sub)
        if key=='semantic':
            # 6 triples ordered by slot, 4 rows per triple. Verify the split.
            target=groups[block[0]['group']]['text'][-1]
            assert all((target['first'] in row["prompt"]) == (i>=20) for i,row in enumerate(block))
            for label,sub in [('target',block[20:]), ('history',block[:20]), ('all',block)]:
                put(label+'_acc',acc(sub))
                for m in [0,1]:
                    put(label+('_same_A' if m==0 else '_same_B'),acc([x for x in sub if x['mirror']==m]))
                pairs=list(zip(sub[::2],sub[1::2]))
                assert all(x['gold']==-y['gold'] and x['r']==y['r'] and x['mirror']==0 and
                           x['prompt'].splitlines()[1:]==y['prompt'].splitlines()[1:] for x,y in pairs)
                put(label+'_both_correct',mean(pred(x)==x['gold'] and pred(y)==y['gold'] for x,y in pairs))
                put(label+'_unchanged',mean(pred(x)==pred(y) for x,y in pairs))
                put(label+'_answer_same',mean(pred(x)==1-2*x['mirror'] for x in sub))
            continue
        put("copy",mean(pred(x)==x['a'] for x in block))
        put("intercept",mean(x['g'] for x in block))
        put("copy_logit",mean(x['a']*x['g'] for x in block))
        put("abs_g",mean(abs(x['g']) for x in block))
        put("near_zero_010",mean(abs(x['g'])<=.1 for x in block))
        put("same_sentiment_copy",mean(pred(x)==x['a'] for x in block if x['r']==1))
        put("opposite_sentiment_copy",mean(pred(x)==x['a'] for x in block if x['r']==-1))
        if key!='nohist':
            for sign,label in [(1,"pos"),(-1,"neg")]:
                for rel,relname in [(1,"same"),(-1,"opposite")]:
                    sub=[x for x in block if x["r"]==rel and x["s"]==sign]
                    put(label+'_'+relname+'_acc',acc(sub))
            # threshold-free directional check vs a target demo flip
            cells={(x['votes'],x['mirror'],x['r'],x['s'],x['a']):x for x in block}
            signed=[(x['g']-cells[k[:-1]+(-1,)]['g'])*x['gold'] for k,x in cells.items() if x['a']==1]
            put('demo_response_direction',mean(float(v>0)+.5*(v==0) for v in signed))
    return tab

def describe(values):
    return dict(mean=float(values.mean()),sd=float(values.std(ddof=1)),median=float(np.median(values)),
                minimum=float(values.min()),maximum=float(values.max()),
                positive=int((values>1e-12).sum()),zero=int((abs(values)<=1e-12).sum()),
                negative=int((values < -1e-12).sum()))

def main():
    groups=json.loads((ROOT/'data/groups.json').read_bytes())
    dataset=ROOT/'data/eval.jsonl'
    original={x['id']:x for x in map(json.loads,dataset.read_bytes().splitlines())}
    keys=['base','instruct']
    if (folder/'instruct_chat_run.json').exists():
        keys.append('instruct_chat')
    raw={}
    metadata={}
    for key in keys:
        path=folder/(key+'.jsonl')
        raw[key]=load(path)
        metadata[key]=m=json.loads((folder/(key+'_run.json')).read_bytes())
        assert digest(path)==m['output_sha256'] and digest(dataset)==m['dataset_sha256']
        assert digest(ROOT/'src/run.py')==m['code_sha256']
        assert set(original)==set(raw[key])
        uniq={}
        for uid,z in raw[key].items():
            x=original[uid]
            assert all(z[k]==v for k,v in x.items() if k!='prompt')
            assert z['g']==z['logit_a']-z['logit_b']
            assert z['prompt_sha256']==hashlib.sha256(x['prompt'].encode()).hexdigest()
            assert uniq.setdefault(z['prompt_sha256'],z['g'])==z['g']
            z['prompt']=x['prompt']
        assert len(uniq)==m['unique']
        pairs,domains,conds=validate(raw['base'],raw[key])
    assert metadata['base']['token_ids_sha256']==metadata['instruct']['token_ids_sha256']
    ids=sorted(domains)
    strata={d:[i for i,g in enumerate(ids) if domains[g]==d] for d in sorted(set(domains.values()))}
    w=weights(strata,len(ids))
    out={'meta':{'fields':'exploratory point estimate, unadjusted 95% lower and upper. Same stratified bootstrap as main analysis. copy means predicting the given target label. same_A means A encodes agreement. Demo response direction checks signed logit changes without a decision threshold. Descriptives use raw block means.',
                 'source':{k:m['output_sha256'] for k,m in metadata.items()}}}
    main_mats,ext_mats={},{}
    for key in keys:
        rows=raw[key]
        primary=[summarize_group(rows,pairs[g],conds) for g in ids]
        extras=[extra([rows[i] for c in conds for i in pairs[g][c]],groups) for g in ids]
        paths=sorted(primary[0])
        fields=sorted(extras[0])
        main_mats[key]=np.array([[r[p] for p in paths] for r in primary])
        ext_mats[key]=np.array([[r[p] for p in fields] for r in extras])
    diffs={'instruct_minus_base':('instruct','base')}
    if 'instruct_chat' in raw:
        diffs['chat_minus_instruct']=('instruct_chat','instruct')
    for k,(a,b) in diffs.items():
        for mats in (main_mats,ext_mats):
            mats[k]=mats[a]-mats[b]
    for k,mat in main_mats.items():
        out[k]={}
        if k in ['instruct_chat','chat_minus_instruct']:
            # A supplementary format contrast does not belong to the primary test family.
            out[k]['supplementary']=aggregate(mat,paths,strata,w,difference=True)
        for path,value in zip(fields,intervals(ext_mats[k],w)):
            insert(out[k],('diagnostics',)+path,value)
        for i,path in enumerate(paths):
            if (len(path)==3 and path[0]=='conditions' and path[2] in ('acc','strength','D_pos','D_neg','nll')) or path[:2]==('gate','tests'):
                insert(out[k],('groups',)+path,describe(mat[:,i]))
    (folder/'diagnostics.json').write_bytes((json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode())
    print("All prompt hashes, duplicate predictions, paired IDs, raw margins and token identity validated.",keys)

if __name__=='__main__':main()
