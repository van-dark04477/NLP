"""Post-hoc, within-prompt comparison of visible label operations and semantic votes."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from analyze import load, pred, mean, validate, weights, intervals

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
modes=['base','instruct','instruct_chat']
def changed(p):
    pairs=p.split('\n\n')[1:-1]
    return tuple(int(x.splitlines()[0][-1]!=x.splitlines()[1][-1]) for x in pairs)

def evaluate():
    prompts={x['id']:x['prompt'] for x in map(json.loads,(ROOT/'data/eval.jsonl').read_bytes().splitlines())
             if x['condition']=='conflict'}
    counts={k:changed(v) for k,v in prompts.items()}
    data={k:load(R/(k+'.jsonl')) for k in modes}
    mats={}
    out={'definition':'Exploratory paired analysis. Only conflict trials. Each edge starts at positive majority and changes one positive vote. Label alignment reorients the edge so that an equal-letter example becomes unequal. Semantic alignment reorients the edge so the correct target changes from keep to switch. All vs fixed_last overlap. Intervals are point, 95% lower and upper using the same 24 material groups.'}
    for mode,z in data.items():
        pairs,domains,_=validate(data['base'],z)
        ids=sorted(domains)
        strata={d:[i for i,g in enumerate(ids) if domains[g]==d] for d in sorted(set(domains.values()))}
        w=weights(strata,len(ids))
        table=[]
        for n in range(6):
            sub=[z[i] for i,v in counts.items() if sum(v)==n]
            table.append({'different':n,'N':len(sub),'switch':sum(pred(x)!=x['a'] for x in sub),
                          'gold_switch':sum(x['gold']!=x['a'] for x in sub)})
            assert table[-1]['gold_switch']*2==len(sub)
        out[mode]={'counts':table}
        stats=[]
        for g in ids:
            rows=[z[uid] for uid in pairs[g]['conflict']]
            lookup={(x['votes'],x['mirror'],x['r'],x['a']):x for x in rows}
            cells=defaultdict(list)
            for (v,m,r,a),x in lookup.items():
                if x['s']!=1:continue
                for j,b in enumerate(v):
                    if b!='+':continue
                    y=lookup[(v[:j]+'-'+v[j+1:],m,r,a)]
                    delta=int(pred(y)!=a)-int(pred(x)!=a)
                    orient=counts[y['id']][j]-counts[x['id']][j]
                    assert abs(orient)==1 and y['gold']==-x['gold']
                    correct=1 if x['gold']==a else -1
                    assert sum(t!=s for t,s in zip(prompts[x['id']],prompts[y['id']]))==1
                    if j!=4:
                        case='agree' if orient==correct else 'oppose'
                        cells['fixed_last_'+case+'_semantic'].append(correct*delta)
                        cells['fixed_last_letters_forward'].append(int(orient*delta==1))
                        cells['fixed_last_letters_reverse'].append(int(orient*delta==-1))
                    for typ,direction in [('letters',orient),('semantic',correct)]:
                        for bucket in ['all']+(['fixed_last'] if j!=4 else ['last']):
                            cells[bucket+'_'+typ+'_choice'].append(direction*delta)
                            cells[bucket+'_'+typ+'_margin'].append(direction*a*(x['g']-y['g']))
            assert len(cells['fixed_last_letters_choice'])==192
            assert len(cells['fixed_last_agree_semantic'])==len(cells['fixed_last_oppose_semantic'])==96
            stats.append({k:mean(v) for k,v in cells.items()})
        keys=sorted(stats[0])
        mats[mode]=np.array([[x[k] for k in keys] for x in stats])
        out[mode]['fixed_last_counts']={k:int(round(v*4608)) for k,v in zip(keys,mats[mode].mean(0)) if k.startswith('fixed_last') and k.endswith('choice')}
    mats['instruct_minus_base']=mats['instruct']-mats['base']
    for k,mat in mats.items():
        out.setdefault(k,{})['intervals']=dict(zip(keys,intervals(mat,w)))
    (R/'letter_effect.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
    for k in mats:
        print(k,[str(v['switch'])+'/'+str(v['N']) for v in out[k].get('counts',[])])
        print({f:[round(x,5) for x in a] for f,a in out[k]['intervals'].items() if 'fixed_last' in f})

if __name__=='__main__':evaluate()
