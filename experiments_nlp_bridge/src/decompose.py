"""Post-hoc upper-level control: predicted sentiments, then explicit symbolic composition.
No inference, tuning or use of true sentiments to create these predictions.
"""
import json
from pathlib import Path
import numpy as np
from analyze import weights, intervals, pred, mean, load, insert
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
def lines(p):return list(map(json.loads,p.read_bytes().splitlines()))
def textpair(part):
    def parse(line):
        content,last=line[2:].split('，标签：')
        return content,{'A':1,'B':-1,'':0}[last]
    return [parse(line) for line in part.splitlines()]
def compose(pairs,fn):
    votes=[]
    for (t,a),(u,b) in pairs[:-1]:
        votes.append(a*b*fn(t,u))
    (t,a),(u,b)=pairs[-1]
    assert b==0 and len(votes)==5
    return (1 if sum(votes)>0 else -1)*a*fn(t,u)
def main():
    tasks=lines(ROOT/'data/eval.jsonl')
    extra=lines(ROOT/'data/supplement.jsonl')
    groups=json.loads((ROOT/'data/groups.json').read_bytes())
    strata={d:[b['group'] for b in groups if b['domain']==d] for d in sorted({b['domain'] for b in groups})}
    w=weights(strata,len(groups))
    parsed=[(x,[textpair(pair) for pair in x['prompt'].split('\n\n')[1:]]) for x in tasks
            if x['condition'] in ('clean','conflict')]
    assert all(len(t)==6 for x,t in parsed)
    out={'definition':'Exploratory composite system. Single: infer each sentiment from its individual score, then compare labels, vote and map by code. Pair: infer the relation from the semantic control, then vote and map by code. Same response mapping for all six pairs per trial. Average both mappings equally, with no selection. 95% unadjusted domain-stratified material group intervals.'}
    for key in ['base','instruct','instruct_chat']:
        model=load(R/(key+'.jsonl'))
        single={r['id']:r for r in lines(R/(key+'_supplement.jsonl'))}
        rows=[]
        for orientation in (1,-1):
            # Orientation controls label semantics. The equality comparison cancels it for single texts.
            pol={x['prompt'].splitlines()[1].removeprefix('评论：'):pred(single[x['id']])*orientation
                 for x in extra if x['condition']=='single' and x['orientation']==orientation}
            relation={(x['prompt'].splitlines()[1][2:],x['prompt'].splitlines()[2][2:]):pred(model[x['id']])*orientation
                      for x in tasks if x['condition']=='semantic' and 1-2*x['mirror']==orientation}
            assert len(pol)==432 and len(relation)==288
            correct={'single':lambda t,u:pol[t]*pol[u],'pair':lambda t,u:relation[(t,u)]}
            for group in groups:
                gid=group['group']
                metrics={}
                for c in ['clean','conflict']:
                    subset=[(x,t) for x,t in parsed if x['condition']==c and x['group']==gid]
                    direct=mean(pred(model[x['id']])==x['gold'] for x,t in subset)
                    for name,fn in correct.items():
                        acc=mean(compose(t,fn)==x['gold'] for x,t in subset)
                        metrics[c,name]=acc
                        metrics[c,name+'_minus_direct']=acc-direct
                rows.append(metrics)
        fields=sorted(rows[0])
        mat=np.array([[row[k] for k in fields] for row in rows]).reshape(2,len(groups),-1)
        for tag,v in [('option_A',mat[0]),('option_B',mat[1]),('average',mat.mean(axis=0))]:
            for f,i in zip(fields,intervals(v,w)):
                insert(out,(key,tag)+f,i)
        print(key,{c:{n:[round(a,4) for a in v] for n,v in d.items() if 'minus' not in n} for c,d in out[key]['average'].items()})
    (R/'decomposition.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
if __name__=='__main__':main()
