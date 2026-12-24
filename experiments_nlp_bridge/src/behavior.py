"""Explore the alternative explanation that the model simply switches letters."""
from pathlib import Path
import json
import numpy as np
from analyze import load, weights, intervals, mean, pred, validate, insert
from plot import style, INK, NOTE
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
MODES={'base':('Base','#10598D','o'),'instruct':('Instruct','#AE4318','D'),
       'instruct_chat':('Instruct 对话模板','#17745A','s')}
def metrics(rows):
    stats={}
    for c in ('explicit','clean','conflict'):
        sub=[x for x in rows if x['condition']==c]
        for sign,action in [(1,'keep'),(-1,'switch')]:
            subset=[x for x in sub if x['gold']*x['a']==sign]
            stats[c,action]=mean(pred(x)==x['gold'] for x in subset)
            stats[c,action+'_margin']=mean(x['gold']*x['g'] for x in subset)
        stats[c,'switch_minus_keep']=stats[c,'switch']-stats[c,'keep']
        stats[c,'abs_margin']=mean(abs(x['g']) for x in sub)
        # Keep the entire text pair and target first label fixed, negate rule evidence.
        trans=str.maketrans('+-','-+')
        lut={(x['s'],x['votes'],x['mirror'],x['a'],x['r']):x for x in sub}
        pairs=[(x,lut[-1,v.translate(trans),m,a,r]) for (s,v,m,a,r),x in lut.items() if s==1]
        stats[c,'same_text_flip']=mean(pred(x)!=pred(y) for x,y in pairs)
        stats[c,'same_text_both_correct']=mean(pred(x)==x['gold'] and pred(y)==y['gold'] for x,y in pairs)
    return stats

def generate():
    raw={m:load(R/(m+'.jsonl')) for m in MODES}
    values={}
    for m,data in raw.items():
        pairs,domains,_=validate(raw['base'],data)
        ids=sorted(domains)
        strata={d:[i for i,g in enumerate(ids) if domains[g]==d] for d in sorted(set(domains.values()))}
        w=weights(strata,len(ids))
        stats=[metrics([data[i] for c in pairs[g] for i in pairs[g][c]]) for g in ids]
        fields=sorted(stats[0])
        values[m]=np.asarray([[s[k] for k in fields] for s in stats])
    values['instruct_minus_base']=values['instruct']-values['base']
    values['chat_minus_instruct']=values['instruct_chat']-values['instruct']
    out={}
    for name,mat in values.items():
        for field,v in zip(fields,intervals(mat,w)):
            insert(out,(name,)+field,v)
    (R/'behavior.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
    return out

def draw(out):
    fig=Figure(figsize=(12.5,6.25))
    fig.text(.04,.916,"答案应与首标签相同或相反时，模型各答对多少？",fontsize=19,weight='bold')
    fig.text(.04,.85,"每种条件中，两类正确答案各占一半。分开统计可以看出模型是否偏好某一种操作。",color=NOTE,fontsize=12)
    for i,(label,color,mark) in enumerate(MODES.values()):
        x=[.045,.175,.332][i]
        fig.add_artist(Line2D([x],[.78],transform=fig.transFigure,linestyle='none',marker=mark,
                              markersize=8,color=color))
        fig.text(x+.015,.78,label,va='center',color=color,fontsize=12,weight='bold')
    for j,(action,title) in enumerate([('keep','应沿用首标签'),('switch','应换成另一个标签')]):
        x=.155+j*.435
        ax=fig.add_axes([x,.188,.318,.47])
        fig.text(x,.694,title,weight='bold',fontsize=13)
        ax.set_xlim(-.02,1.02)
        ax.set_ylim(2.47,-.47)
        ax.set_xticks([0,.25,.5,.75,1])
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_yticks([])
        ax.tick_params(axis='x',length=0,pad=6,labelsize=10)
        ax.grid(axis='x',color='#E2E9EE',lw=1,zorder=0)
        ax.axvline(.5,color='#8797A4',lw=1,ls='--')
        ax.spines[:].set_visible(False)
        for i,(c,name) in enumerate([('explicit','明示规则'),('clean','五票一致'),('conflict','三比二冲突')]):
            if j==0:ax.text(-.064,i,name,va='center',ha='right',transform=ax.get_yaxis_transform(),fontsize=12,weight='bold')
            if i:ax.axhline(i-.5,color='#D5DFE7',lw=.9)
            for h,(mode,(_,color,mark)) in enumerate(MODES.items()):
                p,lo,hi=out[mode][c][action]
                y=i+(h-1)*.255
                ax.plot([lo,hi],[y,y],color=color,lw=2.5,zorder=3)
                ax.plot(p,y,marker=mark,ms=8,color=color,markeredgecolor='white',markeredgewidth=.7,zorder=4)
                ax.text(1.21,y,f'{p:.1%}',transform=ax.get_yaxis_transform(),va='center',
                        ha='right',color=color,weight='bold',fontsize=11.2)
    fig.text(.04,.052,'Qwen2.5-1.5B  ·  横线为按目标领域分层的 95% 材料组区间。绿色为补充对照，蓝色和橙色对应相同的原始提示。',fontsize=10.6,color=NOTE)
    dest=ROOT/'reports'
    dest.mkdir(exist_ok=True)
    for suffix in ('png','pdf'):
        fig.savefig(dest/('behavior.'+suffix),dpi=190,metadata={'Title':'实验 5A · 依应执行的标签操作拆分准确率'})
if __name__=='__main__':
    with style(): draw(generate())
