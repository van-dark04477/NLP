# 中文评论实验 · 单句分类与双句关系

[表 1 与附录 C 对照](../docs/PAPER_MAP.md) · [重跑说明](../REPRODUCE.md)

两份固定检查点使用相同的中文补全文本。预测取末位 A/B 的较大 logit，平局选 A。论文只报告原始提示下的强制选择。对话模板分数用于复核历史协议，未把生成回复纳入准确率。

| 条件 | 冻结方案与代码 | 结果 |
|---|---|---|
| 5A，同一目标下明示正反规则 | [协议](configs/protocol.md) · [输入](data/eval.jsonl) · [分析](src/behavior.py) | [按目标配对](results/behavior.json) |
| 5B，单句与双句历史 | [协议](configs/history_protocol.md) · [输入](data/history.jsonl) · [分析](src/history_analysis.py) | [准确率、固定字母与交叉对照](results/history/analysis.json) |
| 5B，五对统一标法 | [设计](configs/history_alignment.md) · [输入](data/history_alignment.jsonl) · [分析](src/history_alignment_analysis.py) | [总体、正反子集与配对差](results/history/alignment.json) |

单句采用 40 个材料组，双句采用 24 组，按领域分层且以组为单位做 10,000 次配对重采样。原提示没有聊天包装。统一标法保留每对内部关系，另提供可跨示例利用的字母映射。它与数值模型中的掩码干预是两个不同操作。

`configs/` 保存模型修订和冻结校验值，`data/` 保存合成短评和提示，`results/` 保存分数、运行清单和汇总。保留 [.gitattributes](.gitattributes) 的换行规则，改动冻结文件会使校验失败。

在仓库根目录运行 `python -B scripts/recompute.py`，可在临时目录从原始分数重建三份论文相关结果，全程无需加载 Qwen。
