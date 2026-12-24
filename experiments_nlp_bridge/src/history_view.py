"""Self-contained, offline example viewer. The destination file can live outside the repo."""
import argparse
import json
from pathlib import Path
from history_analysis import load, MODELS, OUT, rows as read_rows
from history_alignment import DATA, KEYS
from history_alignment_analysis import analyze

PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>5B · 只看示例</title>
<style>
*{box-sizing:border-box}body{background:#f4f6f8;color:#183446;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;margin:0}
main{max-width:1120px;padding:32px 22px;margin:auto}h1{font-size:clamp(23px,4vw,32px);line-height:1.4;margin:6px 0}
p{margin:5px 0;color:#4c6374}header{letter-spacing:.1em;font-weight:700;color:#146c66;font-size:13px}
article{background:white;border:1px solid #dae4ea;border-radius:12px;padding:18px;margin-top:16px}
.row{display:flex;gap:14px;flex-wrap:wrap;align-items:center}.row>label{flex:1;min-width:138px;color:#526a7d;font-size:13px}
select,button{display:block;background:white;color:#183446;border:1px solid #bcced8;border-radius:7px;padding:9px;font:inherit;cursor:pointer}
select{font-size:15px;width:100%;margin-top:3px}button[aria-pressed=true]{background:#164e59;color:white;border-color:#164e59}
button:hover,select:hover{border-color:#0c625e}nav{display:flex;gap:9px;flex-wrap:wrap;margin:16px 0 4px}
h2{font-size:17px;margin:0 0 8px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}pre{margin:16px 0 0;font:14px/1.8 "Microsoft YaHei",sans-serif;white-space:pre-wrap;border-top:1px solid #dde6eb;padding-top:12px}
strong{font-weight:700}b{color:#1a577c}em{font-style:normal;color:#a34d15}.ok{color:#08715a}.bad{color:#af4728}
td,th{padding:5px 4px;text-align:left;font-weight:500}th{font-size:12px;color:#526a7d;border-bottom:1px solid #dde6eb}
table{border-collapse:collapse;width:100%}footer{font-size:13px;color:#465f70;margin-top:14px}
@media(max-width:820px){.grid{grid-template-columns:1fr;gap:0}main{padding:18px 10px}article{padding:12px}table{font-size:13px}}
</style>
<main><header>QWEN2.5-1.5B　 /　实验 5B</header>
<h1>同一道题，换一组历史标签</h1>
<p>左右两栏展示同一批评论，正确标签相反。切换示例数量，观察模型能否跟着历史改变答案。模型看不到栏标题和评分答案。</p>
<article><div class="row">
<label>任务<select id="task"><option value="single">单句分类</option><option value="pair">原版双句题</option></select></label>
<label>材料组<select id="group"></select></label><label>测试题<select id="target"></select></label>
<label>历史版本<select id="version"><option value="0">原始</option><option value="1">镜像</option></select></label></div>
<nav id="choices"></nav><p id="total"></p></article>
<div class="grid"><article id="one"></article><article id="two"></article></div>
<footer>分数来自已保存的推理。表中“首词”指全词表最高分的首个 token，“其他”可包含解释性文字。底部是实际补全文本，对话版另外套用默认聊天模板。
无历史时两侧输入相同，无法确定映射。错标对照按原始映射评分。镜像版按位置更换示例的情感方向，双句任务只更换乙的评论。“历史统一”让历史甲都沿用同一套标法，“目标相反”让目标甲采用相反标法，按题内甲乙关系评分。单道题仅供理解，顶部正确率使用该条件的全部记录。</footer>
</main>
<script>
const DATA=__DATA__, totals=__TOTALS__, by=id=>document.getElementById(id);
const tasks={single:{clean_1:"1 条",clean_5:"5 条",clean_10:"10 条",clean_20:"20 条",last_wrong_10:"10 条 · 末条错标",mixed4_10:"10 条 · 4 条错标",mixed6_10:"10 条 · 6 条错标",clean_0:"无历史"},
pair:{clean_1:"1 对",clean_5:"5 对",clean_10:"10 对",preface_5:"5 对 · 原前言",aligned_5:"5 对 · 历史统一",opposed_5:"5 对 · 目标相反",clean_0:"无历史"}};
const models=["Base","Instruct","Instruct 对话"];
let condition="clean_5";
function fill(el,options){el.replaceChildren(...options.map(([k,v])=>new Option(v,k)))}
function init(){
  condition="clean_5";
  const t=by("task").value, d=DATA[t];
  fill(by("group"),Object.entries(d).map(([i,g])=>[i,(+i+1)+" · "+g.name]));
  fill(by("target"),t==="single"?[["1","正面评论"],["-1","负面评论"]]:
    [["1_1","甲 A · 同情感"],["1_-1","甲 A · 异情感"],["-1_1","甲 B · 同情感"],["-1_-1","甲 B · 异情感"]]);
  by("choices").replaceChildren(...Object.entries(tasks[t]).map(([k,label])=>{
    const b=document.createElement("button"); b.textContent=label; b.value=k;
    b.onclick=()=>{condition=k;render()};return b;
  }));
  render()
}
function render(){
  const t=by("task").value, g=DATA[t][by("group").value], a=by("target").value, ord=by("version").value;
  for(const b of by("choices").children)b.setAttribute("aria-pressed",b.value===condition);
  const z=totals[t][condition];
  by("total").textContent="全部 "+z.n+" 题的二选一正确率　"+models.map((m,i)=>m+" "+z.acc[i]+"%").join("　");
  for(const [i,el] of ["one","two"].entries()){
    const [gold,prompt,answers,reply]=g[condition+"|"+ord+"|"+a+"|"+(i?-1:1)];
    const title=t==="single"?(i?"正面标 B":"正面标 A"):(i?"同情感用不同标签":"同情感用相同标签");
    by(el).innerHTML="<h2>"+title+"　·　评分答案 "+gold+"</h2><table><tr><th>模型</th><th>二选一</th><th>首词</th></tr>"+
      answers.map(([pred,top],j)=>'<tr><td>'+models[j]+'</td><td class="'+(pred===gold?'ok':'bad')+'">'+pred+(pred===gold?'　对':'　错')+'</td><td>'+top+'</td></tr>').join("")+"</table><p>实际输入</p><pre></pre>";
    by(el).querySelector("pre").textContent=prompt;
    if(reply!==null){
      const p=document.createElement("p");
      p.textContent="对话版实际续写（最多 40 个 token）　"+(reply||"空回复");
      by(el).appendChild(p)
    }
  }
}
by("task").onchange=init;
for(const name of ["group","target","version"])by(name).onchange=render;
init();
</script></html>"""


def make():
    rows, scores, _ = load(MODELS)
    analyze()
    replies={r["id"]:r["answer"] for r in read_rows(OUT/"chat_replies.jsonl")}
    extra=read_rows(DATA)
    for m,key in KEYS.items():
        for r,s in zip(extra,read_rows(OUT/f"{key}.jsonl"),strict=True):
            pred=1 if s["logit_a"]>=s["logit_b"] else -1
            scores[m][r["id"]]=dict(s,pred=pred,ok=pred==r["gold"])
    rows.extend(extra)
    data, totals = {}, {}
    for r in rows:
        t = r["task"]
        k = f'{r["condition"]}_{r["shots"]}'
        g = data.setdefault(t,{}).setdefault(r["group"],{"name":r["domain"]})
        a = totals.setdefault(t,{}).setdefault(k,dict(n=0,acc=[0,0,0]))
        a["n"]+=1
        vals=[]
        for j,m in enumerate(MODELS):
            s=scores[m][r["id"]]
            a["acc"][j]+=s["ok"]
            vals.append(["A" if s["pred"]==1 else "B",{32:"A",33:"B"}.get(s["top"],"其他")])
        key=f'{k}|{r["order"]}|{r["target"]}|{r["s"]}'
        assert key not in g
        g[key]=["A" if r["gold"]==1 else "B",r["prompt"],vals,replies.get(r["id"])]
    for conditions in totals.values():
        for a in conditions.values():
            a["acc"]=[f'{100*n/a["n"]:.2f}' for n in a["acc"]]
    encode=lambda v:json.dumps(v,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    return PAGE.replace("__DATA__",encode(data)).replace("__TOTALS__",encode(totals))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    args.output.write_bytes(make().encode("utf8"))
