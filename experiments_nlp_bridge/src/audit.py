"""Reconstruct votes and score the two-orientation semantic subset. Descriptive only."""
import json
import hashlib
from collections import Counter
from pathlib import Path
from analyze import load, pred, mean, validate

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results'

def both(rows):
    return all(pred(x)==x['gold'] for x in rows)

def evaluate():
    groups=json.loads((ROOT/'data/groups.json').read_bytes())
    reviews=json.loads((ROOT/'data/reviews.json').read_bytes())
    polarity={s:(1 if label=='pos' else -1) for domain in reviews.values()
              for label,items in domain.items() for s in items}
    original={x['id']:x for x in map(json.loads,(ROOT/'data/eval.jsonl').read_bytes().splitlines())}
    raw={k:load(RESULTS/(k+'.jsonl')) for k in ('base','instruct')}
    pairs,domains,_=validate(raw['base'],raw['instruct'])
    out={'meta':{'semantic':'Both raw checkpoints correct under both option orders. Descriptive selection only.',
        'precision':'Accuracy endpoints if all decisions with absolute g <= 0.1 are treated as wrong or as right. A hypothetical perturbation, not a numerical error bound.'}}
    matched=set()
    counts=Counter()
    for g in sorted(domains):
        ids=pairs[g]['semantic']
        for i in range(0,len(ids),2):
            z=original[ids[i]]
            item=(g,i//4,z['r'])
            passed=[all(pred(data[uid])==original[uid]['gold'] for uid in ids[i:i+2]) for data in raw.values()]
            for name,ok in zip(('base','instruct','joint'),passed+[all(passed)]):
                if ok:counts[name+('_target' if item[1]==5 else '_history')]+=1
            if all(passed): matched.add(item)
    out['passing_pairs']=dict(counts)
    def eligible(x):
        g=x['group']
        return ((g,5,x['r']) in matched, all((g,i,r*(-1 if x['mirror'] else 1)) in matched
                                              for i,r in enumerate(groups[g]['relation'])))
    # Reconstruct the votes from visible text and letters without reading the design's answer.
    def parse(line):
        text,letter=line[2:].split('，标签：')
        return polarity[text],{'A':1,'B':-1,'':0}[letter]
    for c in ('clean','conflict'):
        rows=[x for x in original.values() if x['condition']==c]
        for x in rows:
            parts=x['prompt'].split('\n\n')[1:]
            parsed=[[parse(ln) for ln in pair.splitlines()] for pair in parts]
            votes=[r*a*t*b for (r,a),(t,b) in parsed[:-1]]
            (r,a),(t,_)=parsed[-1]
            assert x['votes']==''.join('+' if v==1 else '-' for v in votes)
            assert x['gold']==(1 if sum(votes)>0 else -1)*r*t*a
        subsets={'all':rows,'dual_target':[x for x in rows if eligible(x)[0]],
                 'dual_all_six':[x for x in rows if all(eligible(x))]}
        out[c]={}
        for name,sub in subsets.items():
            cell={'rows':len(sub),'groups':len({x['group'] for x in sub})}
            for k,data in raw.items():
                z=[data[x['id']] for x in sub]
                if z:
                    cell[k]=dict(acc=mean(pred(x)==x['gold'] for x in z),
                                 strength=mean(x['gold']*x['g'] for x in z),
                                 precision=[mean(x['gold']*x['g']>.1 for x in z),mean(x['gold']*x['g']>=-.1 for x in z)])
            out[c][name]=cell
    out['patterns']={'history_relations':len({tuple(v*s for v in b['relation']) for b in groups for s in (1,-1)}),
                     'initial_label_patterns':len({tuple(b['initial']) for b in groups})}
    for key in ('base','instruct','instruct_chat'):
        path=RESULTS/(key+'_run.json')
        if not path.exists(): continue
        meta=json.loads(path.read_bytes())
        ref=meta['check']
        margins=lambda logits:[a-b for a,b in logits]
        u,v,w=[margins(ref[k]) for k in ('mixed_logits','single_logits','full_bf16_head_logits')]
        out[key]={'max_check_batch_margin_gap':max(abs(x-y) for x,y in zip(u,v)),
                  'max_check_projection_margin_gap':max(abs(x-y) for x,y in zip(v,w)),
                  'three_way_decision_agreements':sum((x>=0)==(y>=0)==(z>=0) for x,y,z in zip(u,v,w))}
    (RESULTS/'audit.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
    print(json.dumps(out,indent=2))

if __name__=='__main__':evaluate()
