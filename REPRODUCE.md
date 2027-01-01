# 复现实验

所有命令均从检出的仓库根目录执行。建议先走第 1 节。统计复核、模型前向、从头训练可以分开完成。默认校验没有网络请求，也不会写回冻结的统计文件。

## 1. 离线复算与论文图表

使用独立 Python 3.11–3.13 环境。正式检查时保持 Python 断言启用。

```bash
python -B scripts/verify_results.py --quick
python -m pip install -r requirements/analysis.txt
python -B scripts/verify_results.py
python -B scripts/recompute.py
python -B scripts/paper_figures/build.py
```

| 入口 | 实际做的检查 |
|---|---|
| `verify_results.py --quick` | 验证论文关键数字、阶段 I 配置与检查点清单、中文输入和 9 份分数文件的 SHA-256。若本地有检查点也比对权重哈希 |
| `verify_results.py` | 另从压缩的逐组统计重算阶段 II 的点估计及区间，按 190、574、36 行验证 |
| `recompute.py` | 从原始分数重算中文明示规则、历史示例和统一标法。写入临时副本，对比所有结果字段 |
| `paper_figures/build.py` | 输出至 `build/paper/`。可传 `--out PATH`。包含 6 份 PDF、5 份 TeX 表体、布局对照 PNG 与 CSV |

[论文索引](docs/PAPER_MAP.md)给出图注口径、源文件和编号。只重算图 6 用 `python -B scripts/layout_contrast.py --root . --out build/contrast`。作图使用 Matplotlib 的非交互后端，无需 GPU 或中文字体。

## 2. 从阶段 I 预测重建四份汇总

按[下载说明](docs/ARTIFACTS.md)将 `phase1-analysis-v1.zip` 保存到 `downloads/`，保持压缩状态。

```bash
python -B scripts/recompute.py --analysis downloads/phase1-analysis-v1.zip
```

解包前检查总哈希和逐文件清单。脚本先复算中文结果，再运行 E2、E3、E4 和布局对照原始报告程序。全部写入系统临时目录，结束后清除。数值比较用 `rel_tol=1e-5`、`abs_tol=2e-6`，忽略运行耗时 `elapsed_s`。建议预留 1 GB 临时磁盘。此项不执行网络前向。

## 3. 检查数值模型及阶段 II

使用独立 PyTorch 环境。原始运行版本和硬件见[运行记录](experiments_phase2/results/run.json)。在合适的 Python 和 CUDA 环境安装 PyTorch 后，可用 `requirements/numerical.txt` 补齐依赖。实际检查使用 Python 3.9、NumPy 1.23.5、SciPy 1.9.3、PyTorch 2.8.0.dev20250318+cu128。稳定版范围供重新建环境时参考，算子和浮点结果可能变化。

```bash
python -B experiments_phase2/test_paths.py
python -B scripts/restore.py downloads/phase1-cont.zip downloads/phase1-alt.zip
python -B scripts/check_predictions.py --analysis downloads/phase1-analysis-v1.zip
```

首行在小型随机模型上执行 6 项 CPU 单元测试。后两行先恢复检查点，再以 CPU 前向抽查三个 `cont` 种子各 16 条输入，与原始 E2 预测比较，绝对容差为 0.0002。恢复已有且一致的文件会跳过写入，有冲突时停止。

[阶段 II 复现指南](experiments_phase2/REPRODUCE.md)给出 pilot、主检验、隔离与角度复核的完整前向命令。新结果写至 `experiments_phase2/work/`。正式评估使用已发布的种子和固定模型哈希。

## 4. 阶段 I 完整前向或训练

原始模型命令按 Windows 环境编写。权重锁文件包含 Windows 相对路径，CUDA 训练与监控使用 `nvml.dll`。统计、图表与抽样前向不依赖这个监控器。以下配置把所有写入隔离到新目录。若目录已经存在，改用新目录名。

**从已有模型重新推理。** 准备阶段只恢复验证轨迹和校准用的基底、掩码。这样原评测程序不会因发现历史预测而跳过计算。

```bash
python -B scripts/prepare_run.py evaluate build/eval --analysis downloads/phase1-analysis-v1.zip
python -B scripts/restore.py --dest build/eval downloads/phase1-cont.zip downloads/phase1-alt.zip downloads/phase1-fixed.zip downloads/phase1-bank.zip downloads/phase1-mt.zip
python -B build/eval/experiments_phase1/src/start.py freeze_models.py
```

以下命令前两步生成测试参考和预测。推理使用数值环境，生成参考和报告使用分析环境。正式前向可按本机条件执行 `--device cpu`，耗时可能很长。

```bash
python -B build/eval/experiments_phase1/src/start.py eval_sets.py
python -B build/eval/experiments_phase1/src/start.py main_eval.py --device cuda
python -B build/eval/experiments_phase1/src/start.py transfer_test.py --device cuda
python -B build/eval/experiments_phase1/src/start.py attribution.py --device cuda
python -B build/eval/experiments_phase1/src/start.py eval_branchA.py --mode infer --device cuda
```

```bash
python -B build/eval/experiments_phase1/src/start.py report_e2.py
python -B build/eval/experiments_phase1/src/start.py report_e3.py
python -B build/eval/experiments_phase1/src/start.py report_e4.py
python -B build/eval/experiments_phase1/src/start.py eval_branchA.py --mode report
```

**从头训练论文中的四维模型。** 使用已完成的二维验证门槛、参考探针门槛和批量设置，避免带入原四维权重、校准选择和测试结果。训练会消耗 GPU 资源。前四族共 12 份模型。只有新开发集结果在三种子均选择 A 时，才按原设计训练 `alt`。训练结果可能随硬件和软件改变。

```bash
python -B scripts/prepare_run.py train build/train
python -B build/train/experiments_phase1/src/start.py trainB.py cont,bank,fixed,mt
python -B build/train/experiments_phase1/src/start.py freeze_interventions.py
python -B build/train/experiments_phase1/src/start.py freeze_models.py
```

检查 `build/train/experiments_phase1/analysis/branch.json`。若 `choice` 为 `A`，可执行 `python -B build/train/experiments_phase1/src/start.py trainB.py alt`，再将前向及报告命令的 `build/eval` 改为 `build/train`。独立重训的检查点哈希不会自动成为原阶段 II 预设中的权重。保留独立运行标识，避免覆盖原始清单。

## 5. 重新运行中文推理

使用独立 Python 3.10 和支持 BF16 的 CUDA 环境。原模型运行记录为 PyTorch 2.7.1 和 Transformers 4.57.3。下载模型需要网络，默认离线校验没有这一步。下列命令调用固定版本并把新分数与缓存留在 `build/zh/`。

```bash
python -m pip install -r requirements/qwen.txt
python -B scripts/prepare_run.py qwen build/zh
python -B build/zh/experiments_nlp_bridge/src/download.py build/zh/models --refs 8faed761d45a263340a0528343f099c05c9a4323 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
python -B build/zh/experiments_nlp_bridge/src/run.py --models build/zh/models --key base instruct instruct_chat
python -B build/zh/experiments_nlp_bridge/src/history_run.py --models build/zh/models
python -B build/zh/experiments_nlp_bridge/src/history_alignment.py --models build/zh/models
```

切回分析环境，在新副本中运行以下三条命令。5A 只调用统计函数，省去需要额外中文字体的旧报告排版。聊天模板是原脚本的一项对照，论文表 1 仅使用原始补全模式。

```bash
python -B -c "import sys; sys.path.insert(0,'build/zh/experiments_nlp_bridge/src'); import behavior; behavior.generate()"
python -B build/zh/experiments_nlp_bridge/src/history_analysis.py
python -B build/zh/experiments_nlp_bridge/src/history_alignment_analysis.py
```

统计复核与重新训练是不同等级的复现。此次提交已在存档分数和预测上复算，检查了权重与抽样前向。未重新训练完整模型，也未重复大模型推理。
