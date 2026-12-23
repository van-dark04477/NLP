# 实验方法、代码架构与复现技术说明文档

本文档面向希望深入理解、审阅或复现本仓库阶段 I 实验（`experiments_phase1/`）的读者，系统整理了数学定义、模型架构、优化配方、防泄露协议、代码模块索引与数据字段约定。

---

## 1. 数学模型与统计参考解

### 1.1 二维配对校准任务（实验 1）
环境 $s \in \{-1, +1\}$ 等概率采样，给定环境后每个历史任务和目标任务的系数独立采样：
$$w \mid s \sim \mathcal{N}(0, \Sigma_s), \qquad \Sigma_s = \begin{pmatrix} 1 & s\rho \\ s\rho & 1 \end{pmatrix}, \qquad \rho = 0.8,\ \sigma = 0.5,\ v = 1 + \sigma^2 = 1.25.$$
- **历史任务** $C = \{z_1, \dots, z_J\}$：每个任务给出两维带噪观测 $z_j = (w_{j1}+\epsilon_{j1}, w_{j2}+\epsilon_{j2})$。
- **目标任务** $D$：仅给第一维带噪标签 $y = w_1^* + \epsilon$，查询无噪第二维 $w_2^*$。
- **受控对称性**：正负环境下目标可见标签边缘分布均为 $\mathcal{N}(0, v)$，协方差谱均为 $1 \pm \rho$，因此新任务本身不泄露环境。
- **有限历史最优贝叶斯解**：
  $$a_C = \frac{\rho}{v} \tanh\!\left(\frac{\rho \sum_{j=1}^J z_{j1} z_{j2}}{v^2 - \rho^2}\right), \qquad \hat{y}_{\mathrm{Bayes}} = a_C y.$$

### 1.2 四维连续旋转任务（实验 2–4 & 分支 A）
系数拆为两个二维向量 $w = (u, v)$，跨块协方差为 $B_\phi = \rho R(\phi)$，其中 $R(\phi)$ 为二维旋转矩阵。历史观测全部 4 维，目标仅给 $u$ 块带噪标签 $y_u$，查询 $v$ 块无噪坐标。
- **训练支持集设计**：
  - `fixed`：$\phi \equiv 0^\circ$（固定规则负对照）；
  - `bank`：$\phi \in \{0^\circ, 90^\circ, 180^\circ, 270^\circ\}$ 等概率；
  - `cont`（2×60° 缺口）：全圆挖除 $(105^\circ, 165^\circ)$ 和 $(285^\circ, 345^\circ)$，总支持测度 $240^\circ$；
  - `alt`（分支 A，4×30° 缺口）：全圆挖除以 $45^\circ, 135^\circ, 225^\circ, 315^\circ$ 为中心的 4 段 $30^\circ$ 缺口，总支持测度同样为 $240^\circ$。
- **开发集与最终 OOD 测试集隔离**：
  - `dev`（仅用于干预定位与分支选择）：`cont` 两段 60° 缺口的外侧四条 15° 带 $(105^\circ, 120^\circ) \cup (150^\circ, 165^\circ) \cup (285^\circ, 300^\circ) \cup (330^\circ, 345^\circ)$；
  - `ood`（严格封存的最终测试集，也是 `cont` 与 `alt` 的共同留出域）：正中两段 30° 带 $(120^\circ, 150^\circ) \cup (300^\circ, 330^\circ)$。
- **精确参考解**（见 `src/task.py`）：
  - 充分统计量 $(\ell_c, \ell_s) = \frac{\rho}{q^2-\rho^2}\left(\sum_j (u_{j1}v_{j1}+u_{j2}v_{j2}),\ \sum_j (u_{j2}v_{j1}-u_{j1}v_{j2})\right)$，$q=1.25$；
  - 全圆均匀宽先验采用第一类修正贝塞尔闭式解 $\mathbb{E}[R(\phi)\mid C] = \frac{I_1(\kappa)}{I_0(\kappa)} R(\mu)$；
  - 截断角度先验（`cont`、`alt`、`dev`、`ood`）采用高密度一维数值积分（256 点/弧段，2048 点收敛校验差 $\le 2.8 \times 10^{-5}$）。

### 1.3 凸包探针与正交误差分解
- **有限规则库与训练支持集凸包界**（`src/eval_sets.py`）：对固定探针角 $\phi$ 与单位标签 $y = (\cos\phi, \sin\phi)$，查询隐藏块第 1 维时，已知角度最优预测为 $0.64$；任何候选集合 $\mathcal{S}$ 的逐点凸混合上界为 $0.64 \cdot \max_{\theta \in \mathcal{S}} \cos(\theta - \phi)$：
  - `K4@45°`（4 角库）：$0.64\cos 45^\circ = 0.4525$；
  - `K8@22.5°`（8 角库）：$0.64\cos 22.5^\circ = 0.5913$；
  - `K16@11.25°`（16 角库）：$0.64\cos 11.25^\circ = 0.6277$；
  - `S135@135°` / `S315@315°`（`cont` 整个训练支持集上界）：$0.64\cos 30^\circ = 0.5543$；
  - 分支 A 新 OOD 探针 `alt@45°`（`alt` 整个训练支持集上界）：$0.64\cos 15^\circ = 0.6182$。
- **精确正交误差分解**（`src/attribution.py`）：在 $y \sim \mathcal{N}(0, 1.25 I_2)$ 上用 17 阶二维高斯-埃尔米特数值积分（23 阶复核误差 $< 9 \times 10^{-4}$）将每段历史下的模型响应 $F(y)$ 正交投影至常数项与线性算子项，把相对已知角度下界的超额 MSE 精确闭合分解为（逐历史数值误差 $\le 7.8 \times 10^{-16}$）：
  $$\text{Excess MSE} = \underbrace{\text{Info Loss}}_{\|m_E - m_\phi\|^2} + \underbrace{\text{Direction Bias} + \text{Scale Bias} + \text{Intercept} + \text{Nonlinear}}_{\text{Response Bias } \|F - m_E\|^2} + \text{Cross/Geom}.$$

---

## 2. 模型架构与 Round B 优化配方

- **主因果数值 Transformer**（`src/net.py`）：
  - 二维模型：`4 层 × 128 隐宽 × 4 头`，前馈宽度 `4×`，精确参数量 **`834,049`**（0.83M）；
  - 四维模型（`cont`、`bank`、`fixed`、`alt`）：`6 层 × 256 隐宽 × 8 头`，前馈宽度 `4×`，精确参数量 **`4,820,481`**（4.82M）；
  - 单 token 观测向量编码（16 维输入：坐标 one-hot、标量观测值、坐标×值通道、任务分隔/历史结束/角色/查询标志，查询位置标量观测严格置零）；
  - 第 0 层采用因果任务内块局部注意掩码，第 1–5 层采用全局因果注意力；无显式历史摘要瓶颈。
- **多任务对照架构 `mt`**（参照 Zhu et al. ICML 2026 附录 C 实现）：`8 层 × 128 隐宽 × 8 头` + RoPE（精确参数量 **`1,588,866`**），采用“当前输入拼接前一标签”移位编码、`-10/-11` 任务分隔符、全局因果注意与高斯双输出头 NLL 损失。
- **Round B 稳定优化配方**（`configs/roundB.json`，解决早期三阶零鞍点卡死问题）：
  - 有效批量 `256`（二维微批量 `256`，四维微批量 `128` × 2 步梯度累积）；
  - `AdamW`（$\beta = (0.9, 0.98)$），严格区分 `decay`（权重矩阵 `0.01`）与 `no-decay`（`LayerNorm`、bias、位置编码 `0.0`）；
  - 500 步线性预热 → 保持峰值学习率至总步数 65%（二维 `5e-4` 维持至 13,000/20,000 步；四维 `3.5e-4` 维持至 7,800/12,000 步）→ 余弦退火至 6%；梯度裁剪阈值 `2.0`；BF16 混合精度训练 + FP32/FP64 评测 + CUDA Graph 加速。
  - 历史长度 `J` 采样序列显式覆盖 `J = 0`（二维 `[0,1,2,4,4,8×9,16,16]`，四维 `[0,1,4,4,4,8×9,16,16]`），同一种子下全部四维训练组共享完全一致的长度调度序列。

---

## 3. 代码模块索引（`experiments_phase1/src/`）

| 类别 | 核心脚本 | 职责 |
|---|---|---|
| 核心数学与统计 | `task.py`, `stats_core.py`, `uncertainty.py` | 高斯数据生成器、贝塞尔与限域数值积分参考解、8 类统计基线、5000 次分层配对 bootstrap |
| 模型与训练引擎 | `net.py`, `engine.py`, `roundb.py`, `trainB.py`, `queueB.py` | 因果 Transformer、NVML 显存/利用率监控、CUDA Graph 更新器、原子断点保存、单卡串行训练队列 |
| 阶段 0 核验 | `oracle_sanity.py`, `rotation_sanity.py`, `check_cpu.py`, `smoke.py`, `benchmark.py`, `probe_range.py` | 附录 CPU 复现、防泄露与因果隔离测试、单/双 token 吞吐微基准、密库探针分辨力分析 |
| 实验 1 | `exp1B.py`, `optimization.py`, `hold_report.py` | 方案 B 门槛复核、独立二维配对测试、斜率/截距/齐次性/可加性与负迁移报告 |
| 实验 2 | `eval_sets.py`, `freeze_models.py`, `main_eval.py`, `report_e2.py`, `diag_mt.py` | 封存测试集参考解、12 模型 SHA-256 锁定、GPU 推理与割线算子测量、实验 2 正式报告、探索性 `mt` 诊断 |
| 实验 3 | `many.py`, `transfer.py`, `freeze_interventions.py`, `locks_report.py`, `transfer_test.py`, `report_e3.py` | 无跨任务泄露的共享前缀后缀推理、校准集定位与 SVD 低秩基拟合、独立供/受体迁移测试与 12 项配对对照报告 |
| 实验 4 & 分支 A | `attribution.py`, `quad_cal.py`, `report_e4.py`, `eval_branchA.py` | 17/23 阶高斯-埃尔米特正交误差分解、全 `J` 报告、4×30° 分支 A 共同留出域与 45° OOD 探针评测报告 |
| 辅助与入口 | `start.py`, `cpu_queue.py`, `inventory.py`, `timing_audit.py` | 独立 GPU Python 路径引导、CPU 并行评估队列、检查点清点与单调时钟计时复核 |

---

## 4. 防泄露与数据流隔离设计

所有随机流均由 `stats_core.uid(*args)` 的 SHA-256 哈希确定性派生，以下数据流彼此严格不相交（见 `configs/frozen.json` 与 `src/eval_sets.py`）：
- `valid`：训练过程验证集（J=8，2048 组）；
- `calibration` / `dev`：差分步长校准、实验 3 干预层/头/位置/低秩基拟合与选择、实验 4 分支选择（外侧 15° 开发带）；
- `e1test` / `e2test` / `e3test` / `e4test` / `deep`：各自独立的正式封存测试流，任何超参、检查点或干预位置均不读取测试集结果；
- 前缀缓存提取接口 `many.cache(m, h)` 仅接收历史张量 `h`，从结构上阻断任何目标标签或真值进入供体状态。

---

## 5. 关键结果 JSON 文件说明

仓库中保留了全部可机读的统计汇总文件，无需重新训练即可直接读取作二次分析或论文制表：
- `experiments_phase1/analysis/phase1_final_manifest.json`：18 个 Round B 锁定模型的步数、参数量、验证表现、SHA-256 及总 GPU 耗时；
- `experiments_phase1/analysis/e1_results.json`：实验 1 全部指标与 95% CI；
- `experiments_phase1/analysis/e2_summary.json`：实验 2 跨分布/跨 J 风险、10 项凸包探针（含逐点与 Bonferroni CI）及割线算子诊断；
- `experiments_phase1/analysis/e3_summary.json`：实验 3 全部 32 项干预/对照的 ID/OOD 距离下降、恢复率、算子下降、双世界 MSE 及 12 项配对净效应；
- `experiments_phase1/analysis/e4_summary.json`：实验 4 跨 `J ∈ {0,1,4,8,16}` 的精确正交分解与 2° OOD 分箱数据；
- `experiments_phase1/analysis/branchA_summary.json`：分支 A（`cont` vs `alt`）全段/中心 10°/外侧 20° 对比、2° 分箱曲线及 45° OOD 探针数据；
- `experiments_phase1/artifacts/mt_diag/*.json`：探索性 `mt` 停滞排查的 3 组变体轨迹。
