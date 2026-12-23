# 阶段 I 实验记录与复现（已全部完成）

阶段 I 全部单卡核心实验已于 **2026-12-23** 在单张 RTX 5060 Laptop（8 GB）上完成，累计 GPU 耗时约 **1.68 小时**，峰值显存 **2.86 GB**。所有原始方案文件（`ICL_Research_Plan_5_Iterations.md`、`ICL/`、`output/`、`tmp/`）保持只读未改动。

## 核心报告索引

- **总览与结论**：[阶段 I 最终总结报告（PHASE1_FINAL_SUMMARY.md）](reports/PHASE1_FINAL_SUMMARY.md)
- **执行方案与协议**：[PHASE1_PLAN.md](PHASE1_PLAN.md) · [统计预设](configs/analysis_protocol.json) · [Round B 配置](configs/roundB.json) · [全 18 模型 SHA-256 清单](analysis/phase1_final_manifest.json)
- **阶段 0（核验与基准）**：[00a CPU 附录复核](reports/00a_CPU.md) · [00b 数据隔离与防泄露](reports/00b_Isolation.md) · [00c 单卡微基准](reports/00c_Benchmark.md) · [00d 相近工作与边界](reports/00d_Related_Work.md)
- **实验 1（二维配对校准）**：[01 早期熔断记录](reports/01_Validation_HOLD.md) · [01a 方案 B 门槛复核](reports/01a_Optimization.md) · [**01 二维正式测试报告**](reports/01_Paired.md)
- **实验 2（四维旋转与凸包证伪）**：[02a 密库可辨别范围](reports/02a_Probe_Resolution.md) · [02b 模型冻结与分支锁定](reports/02b_Calibration.md) · [**02 四维主实验与凸包报告**](reports/02_Rotation_Probes.md) · [02c `mt` 停滞排查（探索性）](reports/02c_MT_Diagnostic.md)
- **实验 3（跨独立任务因果迁移）**：[**03 内部状态移植正式报告**](reports/03_Causal_Transfer.md)
- **实验 4（误差归因与分支 A 深入）**：[**04 跨 J 精确误差分解报告**](reports/04_Error_Attribution.md) · [**04a 分支 A（2×60° vs 4×30°）报告**](reports/04a_BranchA_GapLayout.md)
- **过程归档**：[后台队列完成汇总](reports/QUEUE_COMPLETION_REPORT.md)

## 运行环境

CPU 脚本使用本机 Anaconda Python（`C:\Users\ZGF\anaconda3\python.exe`），GPU 脚本使用独立 PyTorch 2.8 + CUDA 12.8 环境（`D:\RVC\RVC20240604Nvidia50x0\runtime\python.exe`），统一通过 `src/start.py` 注入 `src/` 与 `deps/` 路径，所有缓存、临时文件与输出均隔离在本目录。

- [CPU 软件版本](configs/runtime_cpu.json) · [GPU 软件版本](configs/runtime_gpu.json) · [显卡与驱动](logs/device.csv) · [单调时钟 GPU 账本](logs/device_time.jsonl)

## 仅从已落盘结果重算全部正式报告（纯 CPU，不调用 GPU）

以下命令不训练模型、不修改任何检查点或测试数据，直接从已保存的 `.npz` / `.json` 重建所有主要报告和图：

```powershell
Set-Location 'd:\NLP\experiments_phase1'
$env:PYTHONPATH = 'd:\NLP\experiments_phase1\deps;d:\NLP\experiments_phase1\src'
$cpu = 'C:\Users\ZGF\anaconda3\python.exe'
& $cpu -B src/check_cpu.py
& $cpu -B src/optimization.py
& $cpu -B src/locks_report.py
& $cpu -B src/report_e2.py
& $cpu -B src/report_e3.py
& $cpu -B src/report_e4.py
& $cpu -B src/eval_branchA.py --mode report
```

## 完整复现流程（训练 + 推理 + 报告）

保留现有 `artifacts/` 与 `analysis/` 时，所有训练和评测脚本均自动检测断点或已验证分片并跳过已完成项；如需从零复现，请将 `src/`、`configs/` 复制至新目录后按顺序运行：

```powershell
$gpu = 'D:\RVC\RVC20240604Nvidia50x0\runtime\python.exe'
$cpu = 'C:\Users\ZGF\anaconda3\python.exe'

# 1. 阶段 0：CPU 校验、防泄露与 GPU 微基准
& $cpu -B src/appendix.py
& $cpu -B src/check_cpu.py
& $gpu -B -u src/start.py smoke.py
& $gpu -B -u src/start.py benchmark.py

# 2. 方案 B 主训练队列（two -> exp1 -> cont -> bank -> fixed -> mt）
& $cpu -B -u src/queueB.py fit --gpu $gpu
& $cpu -B -u src/eval_sets.py
& $cpu -B -u src/freeze_models.py

# 3. 实验 2 正式评测与报告
& $gpu -B -u src/start.py main_eval.py --device cuda
& $cpu -B -u src/report_e2.py

# 4. 实验 3 校准冻结与独立移植测试 + 实验 4 全长度正交归因
& $gpu -B -u src/start.py freeze_interventions.py
& $cpu -B -u src/locks_report.py
& $gpu -B -u src/start.py transfer_test.py --device cuda
& $cpu -B -u src/report_e3.py
& $gpu -B -u src/start.py attribution.py --device cuda --cells 0 1 4 8 16
& $cpu -B -u src/report_e4.py

# 5. 分支 A（4x30deg 等测度缺口布局对比）
& $gpu -B -u src/start.py trainB.py alt
& $gpu -B -u src/start.py eval_branchA.py --mode infer --device cuda
& $cpu -B -u src/eval_branchA.py --mode report

# 6. 可选：探索性 MT 停滞排查（独立保存在 artifacts/mt_diag/）
& $gpu -B -u src/start.py diag_mt.py
```
