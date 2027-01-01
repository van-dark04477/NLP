# 数值实验 I · 从旋转回归到误差分解

训练分布与评估分布见 [task.py](src/task.py)。模型的注意力掩码、输入编码和 KV 接口见 [net.py](src/net.py)。完整运行步骤在[复现说明](../REPRODUCE.md)，参数恢复见[数据包说明](../docs/ARTIFACTS.md)。

| 问题 | 实现 | 冻结结果 |
|---|---|---|
| 连续角度训练和离散训练差异多大 | [样本构造](src/eval_sets.py) · [推理](src/main_eval.py) · [统计](src/report_e2.py) | [风险曲线与凸包探针](analysis/e2_summary.json) |
| 哪些缓存能迁移响应 | [选点](src/freeze_interventions.py) · [移植](src/transfer_test.py) · [统计](src/report_e3.py) | [干预位置](analysis/locations.json) · [恢复率和双侧 MSE](analysis/e3_summary.json) |
| 未见角度的误差来自哪里 | [积分和投影](src/attribution.py) · [统计](src/report_e4.py) | [分项结果](analysis/e4_summary.json) |
| 相同覆盖总量的两种训练布局有何差别 | [独立布局对比](src/eval_branchA.py) | [分窗口结果](analysis/branchA_summary.json) |

## 训练与冻结

[训练配置](configs/roundB.json)固定三组种子、批量和学习率。[训练脚本](src/trainB.py)使用 [roundb.py](src/roundb.py) 中的优化器和采样序列。四维模型在最后一步比较。二维任务先行校准的验证门槛和训练记录用于保留该流程的依据，论文不把该任务单列为结果。

[评估协议](configs/analysis_protocol.json)和[主模型清单](analysis/freeze4.json)用于检查训练预算与数据流。[分支选择](analysis/branch.json)记录开发集诊断。[完整模型清单](analysis/phase1_final_manifest.json)包含六个模型族各三个检查点。模型包仅提供 `last.pt`，原二维校准的 `best.pt` 由训练流程生成。

`src/start.py` 自动切到本目录。历史评测器遇到已有分片会续跑。建议通过 [prepare_run.py](../scripts/prepare_run.py) 在空目录中准备评测。Windows 原始监控器依赖 NVIDIA NVML。论文复算和出图无需训练环境。
