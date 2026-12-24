# Identifying and Transferring Context-Conditioned Learning Rules

**多任务上下文中的学习规则识别、迁移与泛化归因**

[下载阶段 I 冻结权重](#checkpoints) · [阶段 II 实验报告](experiments_phase2/README.md)

## 阶段 II · 历史证据在何时整合？

在冻结的数值 Transformer 上，先禁止 8 个历史任务互相读取，再让新目标读取全部任务。主模型在训练区中心附近仍保留相对零预测 **90.5%** 的收益，但 MSE 从 0.5370 升至 0.5809。在配对旋转到的留出角度上，MSE 反而从 0.6594 降至 0.6319。另一批样本的单位半径探针显示，平均绝对角误差从 28.55° 降至 21.53°。改用四个缺口的训练布局后，隔离在该窗口使误差上升。

六项预设检验支持目标阶段的局部证据重组，也检测到历史阶段的前向传递。上述完全隔离和角度复核属探索性结果。两条路径可以并存。

[阶段 II 结果与图表](experiments_phase2/README.md) · [主实验](experiments_phase2/MAIN_RESULTS.md) · [历史隔离与角度复核](experiments_phase2/ISOLATION.md) · [逐组数据和复现](experiments_phase2/REPRODUCE.md)

## 阶段 I · 单卡核心实验

本项目围绕一个可证伪的上下文学习（In-Context Learning, ICL）机制问题展开研究：

> **在模型权重固定时，上下文中的“历史任务”能否改变模型从后续独立“新任务”数据中学习的规则？这种规则变化能否被精确识别、在未见目标前跨独立任务因果迁移，并定量解释未见任务结构（OOD）上的泛化成功与失败？**

全部阶段 I 实验已在单张 **NVIDIA GeForce RTX 5060 Laptop（8 GB）** 上完成，累计 GPU 耗时仅 **1.68 小时**（训练峰值显存 **2.86 GB**）。所有核心结论均基于 **3 个独立随机种子（137、419、827）**、严格隔离的封存测试集以及 **5000 次分层配对 bootstrap**。

- **核心总报告**：[PHASE1_FINAL_SUMMARY.md](experiments_phase1/reports/PHASE1_FINAL_SUMMARY.md)
- **原始五轮迭代研究方案**：[ICL_Research_Plan_5_Iterations.md](ICL_Research_Plan_5_Iterations.md)
- **阶段 I 执行计划**：[experiments_phase1/PHASE1_PLAN.md](experiments_phase1/PHASE1_PLAN.md)
- **完整代码与方法说明文档**：[docs/EXPERIMENT_GUIDE.md](docs/EXPERIMENT_GUIDE.md)
- **开题报告与展示**：[开题报告 PDF](output/pdf/上下文学习机制_开题报告.pdf)（[LaTeX 源码](tmp/pdfs/icl_proposal/paper_type/report.tex)） · [实验计划 PPT](output/ppt/上下文学习机制_课题实验计划.pptx)

---

## 核心实证发现

1. **实验 1（二维配对校准，[01_Paired.md](experiments_phase1/reports/01_Paired.md)）**：目标可见标签边缘分布与协方差谱严格不变时，0.83M 数值 Transformer 仅凭历史即可翻转并匹配最优学习斜率，独立测试历史收益比 **η = 0.9977 [0.9952, 1.0003]**（相对有限历史贝叶斯额外 MSE 仅 `0.0011`），错误历史引起 `+1.8513` 负迁移。
2. **实验 2（四维连续旋转与有限规则库凸包证伪，[02_Rotation_Probes.md](experiments_phase1/reports/02_Rotation_Probes.md)）**：
   - 在主探针 `K4@45° (J=8 / 16)` 上，连续训练模型（`cont`, 4.82M）分别以 **96.7% / 99.8%** 突破 4 角库凸包上界 `0.4525`（Bonferroni 10 重校正 95% CI 严格 > 0，相对凸包内最优预测降低平方误差 **92.6% / 95.8%**）；仅训练 4 角的 `bank` 对照相对误差仅降 `19.3% / 40.4%`。
   - 在 OOD 留出 60° 缺口中心 `S135 / S315`，`J ≤ 8` 紧贴训练先验贝叶斯，而在 `J = 16` 强证据下模型相对硬截断训练先验出现温和跨边界平滑渗出（OOD MSE `0.5886` 优于训练先验 `0.6152`，43%–46% 超过训练支持集上界 `0.5543`）。
3. **实验 3（未见目标前的跨独立任务状态迁移，[03_Causal_Transfer.md](experiments_phase1/reports/03_Causal_Transfer.md)）**：
   - 仅替换读完历史、**尚未看到任何目标系数、标签与查询前**的历史 KV 缓存，在全新采样独立目标（512 对 × 8 目标）上：校准选定 `block1+3`（50% 层）恢复 **99.4%（ID）/ 99.2%（OOD）** 响应曲线；单层 **Layer 1**（1/6 层）即恢复 **90.0% / 88.0%**；历史各任务隐藏坐标位 `every_v` 恢复 **95.5%**，而历史末尾单位置 `end` 仅 **13.9% / 5.7%**。
   - 这表明学习规则呈**“层级高度集中（Layer 1）、位置跨任务分布（`v` 位）”**表征。全部 12 项配对对照显著为正：同环境独立新历史 `same_A` 仍恢复 **89.1% / 72.8%**，任务顺序重排 `perm_A` 恢复 **99.0%**，破坏配对 `broken_A` 坍塌至 **18.9%**，等范数高斯噪声 `norm` 严格无效（**-0.3% / +0.4%**），2 维线性子空间 `rank2` 在 ID 恢复 **26.1%**（等范数随机对照 `0.2%`）。
4. **实验 4（跨 J 精确误差分解，[04_Error_Attribution.md](experiments_phase1/reports/04_Error_Attribution.md)）**：
   - 17 阶高斯-埃尔米特正交分解（闭合误差 ≤ `7.22×10⁻¹⁶`）表明：ID (`J=8`) 超额风险 `0.0597` 主要源于有限历史信息不足（`0.0473`）；而 OOD 60° 缺口中心总超额风险 `0.1773` 中有 **93%（`0.1612`）来自模型响应偏差，其中 88%（`0.1422`）是纯粹的方向拉回偏差**。
5. **分支 A（等测度缺口布局对比：2×60° vs 4×30°，[04a_BranchA_GapLayout.md](experiments_phase1/reports/04a_BranchA_GapLayout.md)）**：
   - 保持总训练支持测度（均为 240°）、参数量、样本数和更新步数完全一致，将 2×60° 缺口（`cont`）改为 4×30° 缺口（`alt`），在共同留出域上 OOD MSE 降低 **`-0.0769 [-0.0800, -0.0738]`**；即使在严格剥离新边界效应的**中心 10° 子区间 `(130°–140° / 310°–320°)`**，OOD MSE 仍下降 **`-0.0840 [-0.0899, -0.0784]`**，方向偏差直降 **57.5%**（`0.1258 → 0.0535`），且 2° 分箱曲线上两模型分别逐点贴合各自的训练先验贝叶斯。
6. **探索性 `mt` 对照诊断（[02c_MT_Diagnostic.md](experiments_phase1/reports/02c_MT_Diagnostic.md)）**：定位出 Zhu 风格移位标签 + RoPE + 异方差高斯 NLL 对照在 12k 步停在零鞍点的主要诱因是**高斯 NLL 损失**在零均值三阶鞍点抑制均值梯度（仅改为 MSE 损失后，seed 137 即在第 6500 步破鞍并在 8000 步升至 `η = 0.4113`）。

### 关键实验结果图一览

| 实验 2：四维泛化与凸包探针 | 实验 3：跨独立任务因果状态迁移 |
| :---: | :---: |
| ![E2 Rotation & Probes](experiments_phase1/figures/e2_rotation.png) | ![E3 Causal Transfer](experiments_phase1/figures/e3_transfer.png) |

| 实验 4：跨 J 精确正交误差分解 | 分支 A：等测度 2×60° vs 4×30° 缺口对比 |
| :---: | :---: |
| ![E4 Attribution](experiments_phase1/figures/e4_attribution.png) | ![Branch A Gap Layout](experiments_phase1/figures/branchA.png) |

---

## 仓库目录结构

```text
NLP/
├── README.md                                # 项目主页与核心结果总览
├── ICL_Research_Plan_5_Iterations.md        # 五轮研究问题迭代、解析推导与原始执行计划
├── docs/
│   └── EXPERIMENT_GUIDE.md                  # 数学建模、代码模块索引、统计协议与复现详解
├── output/
│   ├── pdf/上下文学习机制_开题报告.pdf        # 课程/课题开题报告
│   └── ppt/上下文学习机制_课题实验计划.pptx   # 开题答辩与实验设计演示文稿
├── tmp/pdfs/icl_proposal/paper_type/
│   └── report.tex                           # 开题报告 LaTeX 源码
├── ICL/
│   ├── README.txt                           # 参考文献清单说明（第三方论文 PDF 未纳入公开库）
│   └── papers_index.csv                     # 参考论文元数据与哈希索引
├── experiments_phase2/                      # 历史重组、注意力隔离与角度复核
│   ├── README.md                            # 机制结论、判据与限制
│   ├── results/                             # 逐历史组统计和置信区间
│   └── figures/                             # 由统计表生成的两张图
└── experiments_phase1/                      # 阶段 I 单卡实验完整工程与结果
    ├── PHASE1_PLAN.md                       # 阶段 I 修订版执行蓝图
    ├── README.md                            # 阶段 I 复现命令与索引
    ├── env.ps1                              # Windows PowerShell 环境变量脚本
    ├── src/                                 # 全部训练、推理、干预、归因与报告脚本（41 个 Python 文件）
    ├── configs/                             # 冻结统计协议（analysis_protocol.json）、Round B 配置与环境记录
    ├── reports/                             # 16 份完整里程碑 Markdown 报告与总报告
    ├── figures/                             # 12 张高分辨率实验统计图
    ├── logs/                                # 完整训练/评测日志与单调时钟 GPU 账本（device_time.jsonl）
    ├── analysis/                            # 全部 JSON 统计汇总、校准冻结哈希与 18 模型 SHA-256 清单
    └── artifacts/                           # 各训练条件的 progress.json、telemetry_*.json 与 MT 诊断 JSON
```

> 模型检查点单独通过 [GitHub Releases](https://github.com/van-dark04477/NLP/releases) 分发，见[下载与恢复](#checkpoints)。Git 历史保留统计结果、配置和 [18 份原始权重的 SHA-256 清单](experiments_phase1/analysis/phase1_final_manifest.json)。模型二进制、中间预测缓存和第三方论文 PDF 不随源码分发。

---

## 全部实验报告导航

| 编号 | 报告 | 核心内容 |
|---|---|---|
| 总览 | [PHASE1_FINAL_SUMMARY.md](experiments_phase1/reports/PHASE1_FINAL_SUMMARY.md) | 阶段 I 全景总结、主张边界、资源总账与阶段 II 评估 |
| 00a | [00a_CPU.md](experiments_phase1/reports/00a_CPU.md) | 二维/四维解析基线与贝塞尔/数值积分 CPU 复核（33 项全通过） |
| 00b | [00b_Isolation.md](experiments_phase1/reports/00b_Isolation.md) | 数据生成独立性、防泄露测试与分段 KV 缓存因果隔离检查 |
| 00c | [00c_Benchmark.md](experiments_phase1/reports/00c_Benchmark.md) | RTX 5060 吞吐与显存微基准（单/双 token 对比与 256 token 压力测试） |
| 00d | [00d_Related_Work.md](experiments_phase1/reports/00d_Related_Work.md) | 与 Zhu 2026、Letey 2026、Bai 2023、Todd 2024 等近邻工作代码级差异 |
| 01-HOLD | [01_Validation_HOLD.md](experiments_phase1/reports/01_Validation_HOLD.md) | 实验 1 早期早衰减+小批量致 seed 827 卡死零鞍点的主动熔断诊断 |
| 01a | [01a_Optimization.md](experiments_phase1/reports/01a_Optimization.md) | 方案 B（batch 256 + 延后衰减 + no-decay 分组）三种子门槛复核（η=0.9999） |
| **01** | [**01_Paired.md**](experiments_phase1/reports/01_Paired.md) | **实验 1 二维配对正式测试（η=0.9977，斜率/齐次性/负迁移全表）** |
| 02a | [02a_Probe_Resolution.md](experiments_phase1/reports/02a_Probe_Resolution.md) | 4/8/16 角密库与 135°/315° OOD 支持集探针可辨别范围分析 |
| 02b | [02b_Calibration.md](experiments_phase1/reports/02b_Calibration.md) | 四维连续组验证检查点锁定、实验 3 干预冻结与分支 A 预选择 |
| **02** | [**02_Rotation_Probes.md**](experiments_phase1/reports/02_Rotation_Probes.md) | **实验 2 四维主实验、8 类基线对比、凸包反证与割线算子检验** |
| 02c | [02c_MT_Diagnostic.md](experiments_phase1/reports/02c_MT_Diagnostic.md) | 探索性单种子诊断：异方差高斯 NLL 导致 `mt` 对照零鞍点停滞 |
| **03** | [**03_Causal_Transfer.md**](experiments_phase1/reports/03_Causal_Transfer.md) | **实验 3 未见目标前 KV 缓存与低维子空间跨独立任务因果迁移** |
| **04** | [**04_Error_Attribution.md**](experiments_phase1/reports/04_Error_Attribution.md) | **实验 4 跨 `J∈{0,1,4,8,16}` 精确正交误差分解与 2° OOD 分箱曲线** |
| **04a** | [**04a_BranchA_GapLayout.md**](experiments_phase1/reports/04a_BranchA_GapLayout.md) | **分支 A：等测度 2×60° vs 4×30° 缺口对比与 45° 新 OOD 探针** |

---

## 快速复现指南

### 环境依赖
- **Python 3.9+**，`numpy`、`scipy`、`matplotlib`、`torch >= 2.6`（实测环境：PyTorch `2.8.0+cu128` + CUDA 12.8，单张 RTX 5060 Laptop 8 GB）。
- 完整依赖与运行方式参见 [docs/EXPERIMENT_GUIDE.md](docs/EXPERIMENT_GUIDE.md) 与 [experiments_phase1/README.md](experiments_phase1/README.md)。

<a id="checkpoints"></a>
### 下载与恢复 18 份冻结检查点

只重算统计表和图时，直接使用[阶段 II 复现指南](experiments_phase2/REPRODUCE.md)。要复跑模型前向，请从 [phase1-checkpoints-v1 发布页](https://github.com/van-dark04477/NLP/releases/tag/phase1-checkpoints-v1) 下载 `SHA256SUMS.txt` 和所需 ZIP。每包包含种子 137、419、827 的原始 `last.pt`，保留优化器及随机状态。六包共约 726 MB，解压后约 783 MB。

| 用途 | 下载文件 |
|---|---|
| 阶段 II 主实验、角度复核 | `phase1-cont.zip` |
| 阶段 II 历史隔离及配对旋转 | `phase1-cont.zip` 和 `phase1-alt.zip` |
| 阶段 I 其他模型 | 按需选择 `phase1-two.zip`、`phase1-bank.zip`、`phase1-fixed.zip` 和 `phase1-mt.zip` |

在仓库根目录运行以下 PowerShell 命令，或手动把附件放入同一目录。下载全套时使用 GitHub CLI。

```powershell
gh release download phase1-checkpoints-v1 --repo van-dark04477/NLP --pattern 'phase1-*.zip' --pattern 'SHA256SUMS.txt' --dir experiments_phase1/cache/phase1-checkpoints-v1
```

在干净的仓库副本中执行以下步骤，先校验 ZIP，再将文件恢复到原始路径，最后按训练清单逐一校验。若只下载了部分模型，请把 `$models` 改成相应列表。已有同名文件时请先核对或备份，脚本不会强制覆盖。

```powershell
$dir = 'experiments_phase1/cache/phase1-checkpoints-v1'
$models = @('two', 'cont', 'alt', 'bank', 'fixed', 'mt')
$manifest = Get-Content -Raw -Encoding UTF8 'experiments_phase1/analysis/phase1_final_manifest.json' | ConvertFrom-Json
foreach ($family in $models) {
    $name = "phase1-$family.zip"
    $zip = Join-Path $dir $name
    $sum = Get-Content "$dir/SHA256SUMS.txt" | Where-Object { $_.EndsWith("  $name") }
    if (-not $sum -or (Get-FileHash $zip -Algorithm SHA256).Hash -ne ($sum -split '  ')[0]) { throw "Bad ZIP: $name" }
    Expand-Archive -LiteralPath $zip -DestinationPath . -ErrorAction Stop
    foreach ($m in $manifest.models | Where-Object { $_.env -eq $family }) {
        $pt = "experiments_phase1/artifacts/$family-$($m.seed)-B/last.pt"
        if ((Get-FileHash $pt -Algorithm SHA256).Hash -ne $m.sha256) { throw "Mismatch: $pt" }
        Write-Output "OK  $pt"
    }
}
```

### 从零复现核心流水线（约 1.7 GPU 小时）

```bash
cd experiments_phase1
export PYTHONPATH="$(pwd)/src"

# 1. CPU 解析校验与 GPU 数据隔离/微基准
python -B src/appendix.py
python -B src/check_cpu.py
python -B src/smoke.py
python -B src/benchmark.py

# 2. 训练全部阶段 I 主模型（two -> cont -> bank -> fixed -> mt，各 3 种子）
python -B src/queueB.py fit --gpu python
python -B src/eval_sets.py
python -B src/freeze_models.py

# 3. 实验 2 正式评测与报告
python -B src/main_eval.py --device cuda
python -B src/report_e2.py

# 4. 实验 3 校准冻结与跨任务因果移植 + 实验 4 跨 J 误差归因
python -B src/freeze_interventions.py
python -B src/locks_report.py
python -B src/transfer_test.py --device cuda
python -B src/report_e3.py
python -B src/attribution.py --device cuda --cells 0 1 4 8 16
python -B src/report_e4.py

# 5. 分支 A（4x30° 等测度缺口布局对比）与可选 MT 诊断
python -B src/trainB.py alt
python -B src/eval_branchA.py --mode infer --device cuda
python -B src/eval_branchA.py --mode report
python -B src/diag_mt.py
```

---

## 结论边界声明

本项目严格区分实证证据与过度推论：
- **支持的主张**：在受控高斯多任务回归中，固定权重的 Transformer 能依据历史连续调整对新标签的响应，在特定探针上超越四角规则库的凸包。移植历史缓存能改变独立目标的响应。阶段 II 进一步表明，模型能在新任务出现后组合局部证据，历史阶段也有信息向后传递。在测试的未见角度中，误差主要涉及响应方向，现有布局对照尚未分离缺口宽度与训练边界距离的作用。
- **不支持的主张**：不宣称模型“发明了全新算法”，也不宣称排除了任意更大规则库、自适应核或通用层级贝叶斯推断；冻结 `mt` 的零基线结果已通过诊断确认为异方差 NLL 损失下的鞍点停滞，不作为架构表达上限的否定证据。
