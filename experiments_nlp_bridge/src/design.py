"""Deterministic paired materials. No model access. Python 3.12."""
import random
import hashlib
import itertools
import json
import argparse
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SEED=2026122405
INSTRUCTION=("每组有两条评论。第一条的标签随机指定，第二条的标签取决于第一条的标签和两条评论的情感是否相同。"
             "各组遵循同一个规律，少数例子可能有误。请根据前面的例子补全最后一个标签，只填A或B。")
CLEAN=['+++++','-----']
CONFLICT=[''.join(v) for v in itertools.product('+-',repeat=5) if v.count('+') in (2,3)]
def ab(sign):
    assert sign in (1,-1)
    return 'A' if sign==1 else 'B'
def reverse(votes):
    return votes.translate(str.maketrans('+-','-+'))
def direction(votes):
    return 1 if votes.count('+')>votes.count('-') else -1
def pair(p,a,q,b=None):
    return f'甲：{p}，标签：{ab(a)}\n乙：{q}，标签：'+(ab(b) if b else '')
def dump(f,x):
    f.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def materials(source):
    reviews=json.loads(source.read_text(encoding='utf-8-sig'))
    domains=sorted(reviews)
    rng=random.Random(SEED)
    corpus=[s for d in domains for c in ('pos','neg') for s in reviews[d][c]]
    assert len(domains)==8 and len(corpus)==len(set(corpus))==512
    assert all(s.strip()==s and not set('AB\n：')&set(s) for s in corpus)
    # Three cyclic schedules. Each domain occurs in 18 blocks, 9 anchors of each sign.
    slots=[]
    for rep in range(3):
        ds=domains[:]
        rng.shuffle(ds)
        for i in range(8):
            h=[ds[(i+j)%8] for j in range(1,6)]
            rng.shuffle(h)
            slots.append(h+[ds[i]])
    first={}
    for d in domains:
        first[d]=[1,-1]*9
        rng.shuffle(first[d])
        for c in ('pos','neg'):
            rng.shuffle(reviews[d][c])
    def take(d,x):
        return reviews[d]['pos' if x==1 else 'neg'].pop()
    blocks=[]
    for ix,slot in enumerate(slots):
        text=[]
        for d in slot:
            pol=first[d].pop()
            text.append(dict(domain=d,first_pol=pol,first=take(d,pol),
                             same=take(d,pol),opposite=take(d,-pol)))
        blocks.append(dict(group=ix,domain=slot[5],text=text))
    assert all(len(reviews[d][c])==5 for d in domains for c in ('pos','neg'))
    used=[p[k] for b in blocks for p in b['text'] for k in ('first','same','opposite')]
    assert len(used)==len(set(used))==432
    # Position-wise label balance, independent schedules for orientation and label.
    for key in ('initial','relation'):
        for b in blocks:b[key]=[]
        for j in range(5):
            vec=[1,-1]*12
            rng.shuffle(vec)
            for b,v in zip(blocks,vec): b[key].append(v)
    # Destroy the original mapping by changing 2 or 3 votes, balanced over blocks.
    corrupted=CONFLICT[:]
    extra=['++---','+-+-+']
    corrupted+=extra+[reverse(v) for v in extra]
    rng.shuffle(corrupted)
    for b,c in zip(blocks,corrupted):b['corrupted']=c
    return blocks

def query(p,r):
    return p['same' if r==1 else 'opposite']
def history(b,mirror,votes,condition):
    parts=[]
    for i,v in enumerate(votes):
        p=b['text'][i]
        a=b['initial'][i]
        r=b['relation'][i]*(-1 if mirror else 1)
        vote=1 if v=='+' else -1
        if condition=='broken': vote*=1 if b['corrupted'][i]=='+' else -1
        u,q=p['first'],query(p,r)
        if condition=='masked':u=q='（已隐去）'
        parts.append(pair(u,a,q,a*r*vote))
    return INSTRUCTION+'\n\n'+'\n\n'.join(parts)+'\n\n'
def rows_for(b):
    raw=[]
    def record(condition,votes,s,mirror,r,a,gold,prompt):
        rid=f"g{b['group']:02d}-{len(raw):03d}"
        raw.append(dict(id=rid,group=b['group'],domain=b['domain'],condition=condition,
                        votes=votes,s=s,mirror=mirror,r=r,a=a,gold=gold,prompt=prompt))
    target=b['text'][5]
    signed=(1,-1)
    for condition in ['clean','conflict','broken','masked']:
        for votes in CONFLICT if condition=='conflict' else CLEAN:
            s=direction(votes)
            for m in range(2):
                prefix=history(b,m,votes,condition)
                for r,a in itertools.product(signed,repeat=2):
                    record(condition,votes,s,m,r,a,s*r*a,prefix+pair(target['first'],a,query(target,r)))
    for r,a in itertools.product(signed,repeat=2):
        tail=pair(target['first'],a,query(target,r))
        record('nohist','',0,0,r,a,0,INSTRUCTION+'\n\n'+tail)
        for s in signed:
            how='相同' if s==1 else '不同'
            other='不同' if s==1 else '相同'
            explicit=(f'两条评论的情感相同时，标签{how}；情感不同时，标签{other}。'
                      '请根据这条规律补全最后一个标签，只填A或B。')
            record('explicit','',s,0,r,a,s*r*a,explicit+'\n\n'+tail)
    for p in b['text']:
        for r,orientation in itertools.product(signed,repeat=2):
            sem=(f'判断两条评论的情感倾向是否相同。相同选{ab(orientation)}，不同选{ab(-orientation)}。只填A或B。\n'
                 f"甲：{p['first']}\n乙：{query(p,r)}\n答案：")
            record('semantic','',0,int(orientation<0),r,0,r*orientation,sem)
    assert len(raw)==244
    # All primary response stimuli and their fixed-label, opposite-history twins.
    index={(row['condition'],row['votes'],row['mirror'],row['r'],row['a']):row for row in raw if row['votes']}
    for (c,v,m,r,a),row in index.items():
        twin=index[c,reverse(v),1-m,r,a]
        assert row['gold']==-twin['gold']
        assert row['prompt'].split('\n\n')[-1]==twin['prompt'].split('\n\n')[-1]
        letters=lambda z:[line[-1] for line in z['prompt'].splitlines() if '，标签：' in line]
        assert len(letters(row))==12 and letters(row)==letters(twin)
        if c=='masked':assert row['prompt']==twin['prompt']
        if c=='conflict' and row['s']==1:
            for i,vi in enumerate(v):
                if vi!='+':continue
                flip=index[c,v[:i]+'-'+v[i+1:],m,r,a]
                assert len(row['prompt'])==len(flip['prompt'])
                assert sum(l!=k for l,k in zip(row['prompt'],flip['prompt']))==1
                if i<4:assert row['prompt'].split('\n\n')[-2:]==flip['prompt'].split('\n\n')[-2:]
    return raw

def main():
    source=ROOT/'data/reviews.json'
    blocks=materials(source)
    dataset=ROOT/'data/eval.jsonl'
    rows=[row for b in blocks for row in rows_for(b)]
    assert len(set(r['id'] for r in rows))==len(rows)
    assert Counter(b['domain'] for b in blocks)=={d:3 for d in set(b['domain'] for b in blocks)}
    content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
    if dataset.exists() and dataset.read_bytes()!=content.encode('utf8'):
        raise RuntimeError('Existing evaluation file differs; use a separate run directory.')
    dataset.write_bytes(content.encode('utf8'))
    dump(ROOT/'data/groups.json',blocks)
    summary=dict(seed=SEED,groups=len(blocks),used_texts=432,held_back=80,
                 counts=dict(Counter(r['condition'] for r in rows)),prompts=len(rows),
                 unique_prompts=len(set(r['prompt'] for r in rows)),sha256={str(f.relative_to(ROOT)):digest(f) for f in
                     (source,ROOT/'data/groups.json',dataset,Path(__file__),ROOT/'configs/protocol.md')})
    dump(ROOT/'configs/freeze.json',summary)
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
