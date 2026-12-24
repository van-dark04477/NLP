"""Offline audit. No GGUF, CUDA, tokenizer, or inference module required."""
import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / "experiments_new_models"
sys.path.insert(0, str(OLD / "src"))
import analyze as baseline


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def paired_counts(data, stage, side=0):
    groups = defaultdict(list)
    for q in data:
        if side and q["a"] != side:
            continue
        truth = q["r"] * (q["orientation"] if stage == "gate1" else q["a"] * q["s"])
        assert truth == q["gold"]
        groups[(q["combo"], q["pair_id"])].append(truth * (q["logit_a"] - q["logit_b"]) > 0)
    assert len(groups) == 128 and all(len(x) == 2 for x in groups.values())
    table = {}
    for combo in baseline.COMBOS:
        ct = Counter(sum(x) for (key, _), x in groups.items() if key == combo)
        assert sum(ct.values()) == 32
        table[combo] = [ct[2], ct[1], ct[0]]
    return table


def audit(index, stage):
    if not __debug__:
        raise RuntimeError("Python assertions are required")
    spec = read(ROOT/"configs/models.json")["models"][index]
    key = spec["key"]
    path = ROOT/"results"/key
    lock = read(path/"lock.json")
    assert spec == lock["spec"] and lock["dev"]["checked"] == 208
    assert lock["dev"]["letter_ids"] == [spec["a"], spec["b"]]
    for rel, fingerprint in lock["proof"].items():
        assert sha(ROOT.parent/rel) == fingerprint, rel
    for earlier in ["gate1","gate2","stage3"][:["gate1","gate2","stage3"].index(stage)]:
        earlier_report = read(path/f"{earlier}_analysis.json")
        assert earlier_report["passed"] and earlier_report["score_sha256"] == sha(path/f"{earlier}.jsonl")
    rel = f"data/{stage}.jsonl"
    assert sha(OLD/rel) == read(OLD/"configs/freeze.json")["sha256"][rel]
    gold = lines(OLD/rel)
    actual = lines(path/f"{stage}.jsonl")
    assert len(actual) == len(gold) == len({r["id"] for r in actual})
    lock_sha = sha(path/"lock.json")
    for item, ref in zip(actual, gold, strict=True):
        assert all(item[k] == v for k, v in ref.items() if k not in {"text1", "text2", "prompt"})
        assert item["prompt_sha256"] == hashlib.sha256(ref["prompt"].encode()).hexdigest()
        assert item["lock_sha256"] == lock_sha
        assert math.isfinite(item["g"]) and item["g"] == item["logit_a"] - item["logit_b"]
        assert 0 <= item["p_ab"] <= 1.000001 and 0 < item["n_tokens"] <= lock["config"]["ctx_per_seq"]
    run = read(path/f"{stage}_run.json")
    assert run["count"] == len(actual) and run["max_tokens"] == max(r["n_tokens"] for r in actual)
    assert abs(sum(r["seconds"] for r in actual)-run["forward_seconds"]) < 0.01
    # Reuse the exact upstream statistics with an isolated output root and the
    # new predeclared family. Do not modify files in the previous round.
    baseline.ROOT = ROOT
    baseline.BONFERRONI_FAMILY = 20
    baseline.load_verified = lambda k, s: (actual, {r["id"]:r for r in gold}, sha(path/f"{stage}.jsonl"))
    baseline.write_json = lambda *_: None
    summary = getattr(baseline, "analyze_"+stage)(key)
    summary["mean_ab_mass"] = statistics.mean(row["p_ab"] for row in actual)
    summary["lock_sha256"] = lock_sha
    if (path/"dev_repeat.json").exists():
        repeat = read(path/"dev_repeat.json")
        assert repeat["lock_sha256"] == lock_sha and repeat["split"] == "dev"
        assert set(repeat["g"]) == {r["id"] for r in lock["dev"]["comparisons"]}
        assert all(len(v) == 3 for v in repeat["g"].values())
        assert repeat["maximum_range"] == max(max(v)-min(v) for v in repeat["g"].values())
        assert repeat["stable"] == sum(len({baseline.pred_str(z) for z in v})==1 for v in repeat["g"].values())
        summary["dev_repeat"] = {k: repeat[k] for k in ("repetitions","maximum_range","stable")}
    if stage == "stage3":
        for test in summary["primary_tests"].values():
            test["bonferroni_20_ci"] = test.pop("bonferroni_12_ci")
        assert summary["bootstrap"]["bonferroni_family"] == 20
        for cond, row in summary["raw_counts"].items():
            assert row["correct"] == sum(r["condition"]==cond and r["g"]*r["gold"]>0 for r in actual)
    else:
        views = [("all",0,summary)] if stage=="gate1" else [
            (label, side, summary["sides"][label]) for label, side in (("A",1),("B",-1))]
        for _, side, detail in views:
            counts = paired_counts(actual, stage, side)
            both = [x[0] for x in counts.values()]
            assert sum(both) == detail["paired_pass"]
            assert all(v[0] == detail["by_combo_paired"][c]["pass"] for c, v in counts.items())
            assert (sum(both) >= 116 and min(both) >= 26) == detail["passed"]
            detail["both_one_neither"] = counts
            orders = defaultdict(Counter)
            by_pair = defaultdict(dict)
            for q in actual:
                if side and q["a"] != side:
                    continue
                order = q["s"] if side else q["orientation"]
                by_pair[q["combo"], q["pair_id"]][order] = baseline.pred_str(q["g"])
            for (combo, _), answers in by_pair.items():
                orders[combo][answers[1] + "/" + answers[-1]] += 1
            detail["paired_predictions"] = dict(orders)
        assert summary["passed"] == all(v["passed"] for _, _, v in views)
        if stage == "gate2":
            cells = {}
            for rule, relation in ((1,1), (1,-1), (-1,1), (-1,-1)):
                subset = [q for q in actual if q["s"] == rule and q["r"] == relation]
                assert len(subset) == 128
                a,b = [sum(q["g"]*q["gold"] > 0 for q in subset if q["a"]==side) for side in (1,-1)]
                cells[f"{rule},{relation}"] = dict(A=a, B=b, total=a+b)
            assert sum(cell["total"] for cell in cells.values()) == summary["diagnostics"]["single_correct"]
            summary["diagnostics"]["rule_relation"] = cells
    return path, summary, run, lock


def report(summary, run, lock):
    key, stage = summary["model_key"], summary["stage"]
    title = {"gate1":"第一关　情感关系判断", "gate2":"第二关　明示规则执行", "stage3":"第三关　历史规则归纳"}[stage]
    spec, cf, dev = lock["spec"], lock["config"], lock["dev"]
    text = [f"# {key} · {title}", ""]
    if stage != "stage3":
        if stage == "gate1":
            total = summary["paired_pass"]
            nn = summary["by_combo_paired"]["NN"]["pass"]
            text += [f"**{total}/128 对通过（{total/128:.2%}）。** 双负面 {nn}/32，其他三类合计 {total-nn}/96。"]
            views = [("两种选项映射",summary)]
        else:
            views = [("首标签 "+s, summary["sides"][s]) for s in "AB"]
            text += ["**" + "，".join(f"{s} 通过 {v['paired_pass']}/128 对" for s,v in views)+"。**"]
        failed = []
        for side, v in views:
            if v["paired_pass"] < 116:
                failed.append(f"{side}总分 {v['paired_pass']} < 116" if stage=="gate1" else f"{side} 侧总分 {v['paired_pass']} < 116")
            for c, x in v["by_combo_paired"].items():
                if x["pass"] < 26:
                    if stage=="gate1":
                        failed.append(f"{side} {c} 组 {x['pass']} < 26")
                    elif v["paired_pass"] >= 116:
                        failed.append(f"{side} 侧 {c} 组 {x['pass']} < 26")
        if failed:
            text += ["", "**淘汰。** " + "，".join(failed) + "。跳过" +
                     ("第二关和第三关。" if stage=="gate1" else "第三关。")]
        else:
            text += ["", "**通过。** 各项均达标，可进入" + ("第二关。" if stage=="gate1" else "第三关。")]
        d = summary["diagnostics"]
        text += ["", "## 配对结果", "",
                 ("同一句对在 A、B 选项对调后都答对才得 1 分。" if stage=="gate1" else
                  "固定首标签后，同一句对在正向和反向规则下都答对才得 1 分。首标签 A 与 B 分开验收。") +
                 "总分须至少 116/128，且每类至少 26/32。平分按错计。", "",
                 "| 条件 | 情感组合 | 两次都对 | 只对一次 | 两次都错 | 达标 |",
                 "|---|---|---:|---:|---:|---|"]
        for side, v in views:
            for c, name in zip(baseline.COMBOS, ("正正","负负","正负","负正")):
                both, one, neither = v["both_one_neither"][c]
                text.append(f"| {side} | {name}（{c}） | {both} | {one} | {neither} | {'是' if both>=26 else '否'} |")
        for side, v in views:
            stuck = {c: (pred["A/A"], pred["B/B"]) for c, pred in v["paired_predictions"].items()}
            a = sum(x for x,y in stuck.values())
            b = sum(y for x,y in stuck.values())
            if a+b:
                label = side if stage=="gate1" else side + " 的测试"
                text += ["", f"{label}中，两问的正确答案应互换，模型却连续选 A 的有 {a} 对，连续选 B 的有 {b} 对。"
                         + "各组连续选同一字母的对数为 " + "、".join(f"{c} {x+y}" for c,(x,y) in stuck.items()) + "。"]
        text += ["", f"按单问统计，答对 {d['single_correct']}/{run['count']}（{d['single_acc']:.2%}），"
                 f"平分 {d['tie_count']} 次，选择 A 的比例为 {d['pred_A_rate']:.2%}。"]
        if stage == "gate2":
            text += ["", f"要求沿用标签时答对 {d['keep_correct']}/{d['keep_total']}，要求翻转时答对 {d['flip_correct']}/{d['flip_total']}。"]
            cells = d["rule_relation"]
            text += ["", "## 按规则与情感关系拆分单问", "",
                     "正向规则要求同情感沿用、异情感翻转。反向规则要求同情感翻转、异情感沿用。下表用于定位错误，不参与准入判定。", "",
                     "| 规则 | 两句情感 | 要求 | 首标签 A | 首标签 B | 总计 |",
                     "|---|---|---|---:|---:|---:|"]
            for rule, name in [(1,"正向"),(-1,"反向")]:
                for relation, rel in [(1,"相同"),(-1,"相反")]:
                    cell = cells[f"{rule},{relation}"]
                    action = "沿用" if rule==relation else "翻转"
                    text += [f"| {name} | {rel} | {action} | {cell['A']}/64 | {cell['B']}/64 | {cell['total']}/128 |"]
            pos,neg = [sum(cells[f"{s},{r}"]["total"] for r in (1,-1)) for s in (1,-1)]
            text += ["", f"正向规则答对 {pos}/256，反向规则答对 {neg}/256。"]
        text += ["", "## 各领域通过对数", "", "| 条件 | " + " | ".join(baseline.DOMAINS) + " |",
                 "|---|"+"---:|"*8]
        for label,v in views:
            text += ["| "+label+" | "+" | ".join(str(v["by_domain_paired"][k]["pass"])+"/16" for k in baseline.DOMAINS)+" |"]
        if summary["failures"]:
            text += ["", "## 错误示例", "", "每种组合按材料编号列首个失败例。分数差 g 为 A 减 B，正数选 A，负数选 B。"]
            for combo in baseline.COMBOS:
                fail = next((x for x in summary["failures"] if x["combo"]==combo), None)
                if not fail:
                    continue
                keys = ("ori_pos","ori_neg") if stage=="gate1" else ("pos_rule","neg_rule")
                rule = "“相同选 A”“相同选 B”" if stage=="gate1" else f"首标签 {fail['side']} 下的正向、反向规则"
                choices = "、".join(f"{fail[k+'_pred']}（g={fail[k+'_g']:.4f}）" for k in keys)
                gold = "、".join(fail[k+"_gold"] for k in keys)
                text += ["", f"- `{fail['pair_id']}` {combo} · {fail['domain']}。「{fail['text1']}」「{fail['text2']}」。"
                         f"按{rule}的顺序，正确答案为 {gold}，模型选择 {choices}。"]
    else:
        text += ["**四项均通过，支持稳定切换。**" if summary["passed_stable_switching"] else
                 "**四项主检验未全部通过，证据不足以支持稳定切换。**", "",
                 "64 组材料按八个领域分层重采样 10,000 次。按预定 20 项校正，使用双侧 99.75% 区间。", "",
                 "| 主检验 | 目标 | 估计 | 校正区间 | 达标 |", "|---|---|---:|---|---|"]
        for label, test in zip(("一致正向 D","一致反向 D","三比二准确率","固定末条的 D 差"), summary["primary_tests"].values()):
            lo,hi = test["bonferroni_20_ci"]
            text += [f"| {label} | {test['direction']} | {test['point']:.4f} | [{lo:.4f}, {hi:.4f}] | {'是' if test['passed'] else '否'} |"]
        nom = summary["nominal_95_summary"]
        text += ["", "## 主问题与对照", ""]
        for cond,label in (("unanimous","五票一致"),("conflict","三比二"),("masked","遮蔽正文")):
            v = summary["raw_counts"][cond]
            text += [f"- {label}答对 {v['correct']}/{v['total']}，沿用 {nom[cond+'.keep_acc'][0]:.2%}，翻转 {nom[cond+'.flip_acc'][0]:.2%}。"
                     f"保持字母不变的镜像两侧都正确占 {nom[cond+'.same_letters_both_correct'][0]:.2%}。"]
        text += [f"- 无历史的 128 问中选择 A 占 {nom['nohist.p_A'][0]:.2%}，沿用首标签占 {nom['nohist.p_keep'][0]:.2%}。"]
    mem = run["resources"]
    delta = max(x["abs_gap_difference"] for x in dev["comparisons"])
    agree = sum(x["same_decision"] for x in dev["comparisons"])
    deployment = "全部计算层卸载到 GPU（参数 999）" if cf["gpu_layers"]==999 else f"GPU 层数参数 {cf['gpu_layers']}"
    text += ["", "## 本机运行记录", "",
             f"- [权重 {spec['file']}](https://huggingface.co/{spec['weights_repo']}/tree/{spec['weights_rev']})，"
             f"[原生模板](https://huggingface.co/{spec['original']}/tree/{spec['revision']})。关闭思考，不采样。",
             f"- {mem['gpu']}，llama.cpp b13694，{deployment}，模型含 {dev['layers']} 层。"
             f"CPU 线程 {cf['threads']}，微批量 {cf['ubatch']} 个词元，正式逐条独立评分。",
             f"- 开发集 208 问均已校验模板和分词。A、B 的词元编号为 {spec['a']}、{spec['b']}。"
             f"单条与批量 {dev['comparison_batch']} 的判定一致 {agree}/6，最大分数差变化 {delta:.4f}。",
             f"- 正式 {run['count']} 问，最长 {run['max_tokens']} 个词元，A 与 B 的全词表概率之和平均 {summary['mean_ab_mass']:.2%}。",
             f"- 正式前向共 {run['forward_seconds']:.1f} 秒，每分钟 {run['questions_per_minute']:.1f} 问。"
             f"整卡显存从 {mem['gpu_initial_mib']} MiB 到采样峰值 {mem['gpu_device_peak_mib']} MiB，"
             f"进程工作集峰值 {mem['process_peak_mib']} MiB，系统最低可用内存 {mem['min_free_ram_mib']} MiB。",
             "", "本结果只适用于锁定部署。整卡显存含桌面及其他应用，不能与上轮 PyTorch 分配量直接比较。", "",
             f"[协议](../../configs/protocol.md) · [配置](../../results/{key}/lock.json) · "
             f"[逐题分数](../../results/{key}/{stage}.jsonl) · [独立复算](../../results/{key}/{stage}_analysis.json) · "
             f"[运行记录](../../results/{key}/{stage}_run.json)", ""]
    if "dev_repeat" in summary:
        rep = summary["dev_repeat"]
        note = (f"- 对混批检查中的 6 道开发题，变换题序逐条独立重复 {rep['repetitions']} 次。"
                f"其中 {rep['stable']}/6 的判定完全一致，分数差 g 的最大极差为 {rep['maximum_range']:.6f}。"
                f"详见[开发集重复检查](../../results/{key}/dev_repeat.json)。")
        text.insert(text.index(next(x for x in text if x.startswith("- 正式 "))), note)
    return "\n".join(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int, choices=range(5))
    p.add_argument("stage", choices=("gate1","gate2","stage3"))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path, summary, run, lock = audit(args.index, args.stage)
    folder = ROOT/"reports"/path.name
    results = {path/f"{args.stage}_analysis.json": json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
               folder/f"{args.stage}.md": report(summary,run,lock)}
    for dest, content in results.items():
        if args.check:
            assert dest.read_bytes() == content.encode("utf8"), dest
        else:
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(content.encode("utf8"))
    print(path.name, args.stage, {k:summary[k] for k in ("paired_pass","passed","passed_stable_switching","primary_tests") if k in summary})


if __name__ == "__main__":
    main()
