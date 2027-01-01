# 论文图表与实验依据

以下编号对应匿名 v6。用 [build.py](../scripts/paper_figures/build.py) 生成图表，表格按 [tables.py](../scripts/paper_figures/tables.py) 的顺序从 [data.py](../scripts/paper_figures/data.py) 读入。把输出文件放进论文工程的 `generated/` 目录即可重编译，论文工程也自带一套预生成文件。

| 位置 | 生成文件 | 代码和数据 | 指标口径 |
|---|---|---|---|
| §2，表 1 | `reviews.tex` | [单句和双句](../experiments_nlp_bridge/results/history/analysis.json) · [统一标法](../experiments_nlp_bridge/results/history/alignment.json) | `clean_5/10`、`aligned` 和两个关系子集。原始输入下 A/B 二选一 |
| §3，图 1 | `setup.pdf` | [任务分布](../experiments_phase1/src/task.py) · [编码](../experiments_phase1/src/net.py) · [隔离掩码](../experiments_phase2/isolation.py) | 按任务示意层 1–5 的可见性。任务内保持因果顺序 |
| §4.1，图 2 | `generalization.pdf` | [报告代码](../experiments_phase1/src/report_e2.py) · [E2](../experiments_phase1/analysis/e2_summary.json) | `j_curves`、`probe_results.K4_*.models.*.pointwise.exceed`。先平均三种子预测，再判断是否越界 |
| §4.2，图 3、表 2 | `transfer.pdf`、`transfer.tex` | [干预](../experiments_phase1/src/transfer_test.py) · [E3](../experiments_phase1/analysis/e3_summary.json) | `results.*.rel_ci` 为去截距的恢复率，`results.cont.ci.*__mse_a` 为未去截距的 ID 供体真值误差 |
| §5，图 4a–b、表 3 | `attribution.pdf`、`risk.tex` | [误差投影](../experiments_phase1/src/attribution.py) · [E4](../experiments_phase1/analysis/e4_summary.json) | `summary.ood.8.direction / bias` 给出 88.2%。观测 MSE 另采 16 个目标 |
| §5.2，图 4c | 同图 | [布局对照](../experiments_phase1/src/eval_branchA.py) · [分窗口汇总](../experiments_phase1/analysis/branchA_summary.json) | `windows.central_10deg` 为 704 条，`full_common` 为 2,048 条。57.5% 只适用于中心带 |
| §6.1，图 5、表 4 | `paths.pdf`、`tests.tex` | [缓存路径](../experiments_phase2/design.py) · [预设检验](../experiments_phase2/protocol.json) · [统计表](../experiments_phase2/results/summary.csv) | `cont` 的 6 个主检验用 `family_low/high`。图 5c 用逐项区间 |
| §6.2，图 6 | `layout_contrast.pdf`、`layout_contrast.csv` | [隔离数据](../experiments_phase2/results/isolation/) · [配对复算](../scripts/layout_contrast.py) · [图中数值](layout_contrast.csv) | `turned` 是共享 OOD 窗口，`private` 是隔离。图中菱形为事后对比，未做多重校正 |
| 附录 A | 公式及角度 | [后验](../experiments_phase1/src/task.py) · [方向](../experiments_phase2/direction.py) · [结果](../experiments_phase2/results/direction/summary.csv) | `turned / 1.0 / degrees` 仅测宽布局。独立于图 6 的样本 |
| 附录 B，表 5 | `seeds.tex` | [E2 逐种子](../experiments_phase1/analysis/e2_summary.json) · [主实验](../experiments_phase2/results/summary.csv) · [隔离](../experiments_phase2/results/isolation/summary.csv) | `risk_by_seed`、`seed137/419/827`，比例指标先合并分子分母 |
| 附录 C | 中文对照和示例 | [原始输入](../experiments_nlp_bridge/data/history.jsonl) · [统一标法](../experiments_nlp_bridge/data/history_alignment.jsonl) · [明示规则](../experiments_nlp_bridge/results/behavior.json) | 原题 `pair-g00-000-5` 和 `aligned-pair-g00-000-5`。另一个 5A 任务按 `explicit.same_text_both_correct` 计分 |

## 读表时要区分的量

- 代码中的 `cont`、`alt`、`bank` 分别代表 Cont-Wide、Cont-Narrow 和 Four-Angle。贝叶斯先验参数 `wide` 表示全圆分布。
- 图 2、表 3 和图 6 的宽布局原生 OOD MSE 分别为 0.6654、0.6561、0.6594。三项分别来自单目标风险流、归因流和配对积分流。
- §5 的方向分量参照评估域有限历史条件均值。§6.2 参照真实角度的条件均值。二者都不等同于附录 A.3 中以度计的角度误差。
- `base` 是 45° / 225° ±15°，仅在宽布局中为 ID。`turned` 是 135° / 315° ±15°。图 6 直接比较后者，两种布局的变化相减。原始隔离表中的 `difference` 还比较两个窗口。
- 运行记录及数据文件保持原实验命名。历史生成脚本写出的内部报告沿用早期编号，论文图表以本索引和统一生成脚本为准。
