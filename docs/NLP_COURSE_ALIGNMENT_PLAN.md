# 课程关联度补强与 ACL 期末交付执行方案

- **创建日期**：2026-12-24
- **对应课程**：上海交通大学《自然语言处理》（`本-(2026-2027-1)-CS3602-03`，钱忱老师）
- **期末提交截止**：**2027-01-03 23:59**（Paper 型大作业：ACL 格式完整论文 + Code/Git Repo + 答辩 PPT）
- **核心目标**：在**完全保留阶段 I（`experiments_phase1/`）全部高严谨度成果**的前提下，消除“纯数值合成回归、缺少自然语言实验与课程锚点”的评审扣分风险，将项目与本课程核心脉络（Ch1、Ch4、Ch6、Ch9–14）的关联度提升至**强关联、可检验、符合 ACL 审稿标准**的水平。

---

## 一、现状诊断：为什么需要补强课程关联度？

Canvas 期末提交说明明确警示：**“请确保项目所用技术与 NLP 课程内容有较强关联性，关联性不足会极大影响最终分数。”**

对照课程 14 章课件与本仓库现有阶段 I 材料（[PHASE1_FINAL_SUMMARY.md](../experiments_phase1/reports/PHASE1_FINAL_SUMMARY.md)、[report.tex](../tmp/pdfs/icl_proposal/paper_type/report.tex)），当前项目处于**“核心科学主题强相关，但实验载体与叙事口径明显去 NLP 化”**的状态：

| 评估维度 | 当前状态 | 与 CS3602 课程的真实关系 | 评审视角潜在风险 |
| :--- | :--- | :--- | :--- |
| **研究主题** | 上下文学习（ICL）规则识别、迁移与 OOD 泛化归因 | **强相关**：直接对应 Ch1（第四代 `Pretrain+Prompt` 范式）与 Ch11（GPT-3 涌现三大核心能力之一） | 当前文档以“二维/四维高斯回归”开篇，未显式锚定 NLP 范式演进 |
| **模型架构** | 从头训练的 0.83M / 4.82M 数值因果 Transformer | **中等相关**：使用 Ch9/Ch11 的 Decoder-Only 因果自注意力与 KV 缓存机制 | 无词表、无 Tokenizer（Ch4）、无预训练语言模型（Ch11），易被视为纯理论 ML/统计学习作业 |
| **任务与指标** | 合成高斯线性回归（MSE、贝塞尔闭式参考解） | **较弱**：未涉及任何自然语言文本任务（Ch6–10）或 Next-Token 概率分布 | 在 **ACL 论文格式**要求下，审稿人/助教极易质疑“纯数值结论是否适用于真实语言模型” |
| **机制与前沿呼应** | Layer 1 集中迁移 + `every_v`（95.5%）远强于 `end`（13.9%） | **强潜在相关**：与 Ch12（LoRA 低秩微调对照）及 Ch14（Context Engineering / KV Cache / Co-Learning）高度呼应 | 现有报告尚未把这些机制发现翻译成 LLM 上下文工程与记忆系统的语言 |

> **补强原则**：绝不推倒或稀释阶段 I 的受控数值主干——阶段 I 解决了真实 LLM 中无法剥离的“预训练数据泄露”和“缺乏闭式贝叶斯参照”难题，是极具说服力的**受控因果显微镜**；补强工作的本质是**补上“真实预训练语言模型自然语言桥接验证”这一闭环，并重构 ACL 论文的 NLP 叙事框架**。

---

## 二、总体补强架构（三层渐进，按时间灵活取舍）

```text
Tier 0（必做，零算力，1–2 天）
  └─ ACL 论文与答辩 PPT 的“NLP 课程强关联叙事重构”与课程映射表

Tier 1（强烈推荐，RTX 5060 约 0.5–1 GPU 小时，1–2 天）
  └─ 实验 5：真实开源预训练 LLM（Qwen2.5-1.5B Base vs Instruct）上的
     自然语言配对规则调制（实验 5A）+ 未见目标前 KV 缓存因果迁移（实验 5B）

Tier 2（可选加分，RTX 5060 约 1–2 GPU 小时，仅在 Tier 1 顺利完成后考虑）
  ├─ 方向 2A：对照 Ch12（LoRA 低秩权重微调 vs 冻结权重上下文/KV 迁移）
  └─ 方向 2B：对照 Ch7/Ch14（混入错误历史时的检索过滤缓解负迁移）
```

---

## 三、Tier 1 核心实验设计：开源预训练 LLM 自然语言桥接验证（`experiments_nlp_bridge/`）

### 3.1 科学定位与课程覆盖面
将阶段 I 确立的两项最核心可迁移预测，直接检验于**真实预训练自然语言大模型（冻结权重，无需微调）**：
1. **行为预测（镜像阶段 I 实验 1）**：当目标自然语言示例和查询文本完全相同、且目标标签在两种环境下边缘分布严格对称时，历史自然语言任务能否翻转真实 LLM 对目标标签的利用方向（Next-Token Log-Odds 响应）？
2. **机制预测（镜像阶段 I 实验 3）**：在真实 LLM 读完自然语言历史、**尚未看到任何目标文本前**，提取历史 KV 缓存（`past_key_values`）并移植到全新独立自然语言任务上，是否同样呈现**“层级局部集中（中层主导）+ 位置跨任务分布（历史标签词位 `every_label` 远强于历史末尾单位置 `end`）”**？

**单次实验同时覆盖 8 章课程核心内容**：
- **Ch4 分词**：校验中性标签词的单 token 编码一致性，排除子词切分混杂；
- **Ch6 文本分类**：采用情感分析（Sentiment Analysis）与文本蕴含（NLI / 语义一致性）等多领域经典 NLP 任务；
- **Ch9 Transformer**：直接干预 Decoder-Only 多头自注意力的分层 KV 缓存；
- **Ch10 文本生成与解码**：基于输出层 Next-Token Logits / Log-Odds 与 Softmax 概率分布度量学习响应；
- **Ch11–13 预训练、SFT 与 RLHF**：同构对照 **`Qwen2.5-1.5B`（纯预训练 Base）** 与 **`Qwen2.5-1.5B-Instruct`（经过 SFT + RLHF 对齐）**，检验后训练阶段如何重塑上下文学习规则的敏感度与内部表征位置；
- **Ch14 Context Engineering 与记忆**：直接验证前缀 KV 缓存中哪些 token 位置承载跨任务规则记忆，为长上下文压缩、KV 复用与多智能体经验记忆提供机理证据。

### 3.2 实验 5A：自然语言版“受控配对历史 → 标签响应翻转”（镜像实验 1）

#### 任务构造与防泄露对称控制（核心精髓）
为避免真实 LLM 靠“目标句子自身的预训练语义”直接猜出答案（破坏阶段 I 最宝贵的“目标示例本身不泄露环境”性质），采用**“双句关联任务 + 随机中性标签映射”**设计：

1. **互不重叠的多任务文本池（严格隔离历史任务与目标任务）**：
   - 准备 $M \ge 8$ 个语义/领域彼此独立的二元属性自然语言任务池（每池均为清晰短句，避免长文截断），例如：
     - 情感分类（电影影评、餐馆评论、商品评价——Ch6）；
     - 文本蕴含/语义关系（蕴含 vs 矛盾、同义 vs 反义——Ch6）；
     - 语法/事实判断（事实真 vs 假、客观描述 vs 主观观点等）。
   - **严格隔离**：每个 episode 中，历史任务 $T_1, \dots, T_J$ 与目标任务 $T^*$ 从**不同领域/任务池**采样，确保供体历史与目标任务**无共享句子、无共享领域实体**。
2. **中性单 token 标签空间与随机映射（保证目标标签边缘分布 50/50 对称）**：
   - 选用一组经分词器校验为严格单 token 的无先验符号对，如 `(Alpha, Beta)` 或 `(X, Y)`（并做正反标签交换去偏，消除预训练模型对特定字母的边际偏置）。
   - 对每个任务 $j$，独立等概率采样该任务专属的隐含极性映射 $c_j \in \{0, 1\}$（决定该任务的正类映射为 `X` 还是 `Y`）。
3. **两种环境 $s \in \{+1, -1\}$（历史决定两句关联规则）**：
   - 每个历史任务 $j$ 包含**两条关联句** $(x_{j,1}, y_{j,1})$ 与 $(x_{j,2}, y_{j,2})$（两条句子的真实语义关系已知且一致，例如均为同一领域的正/负句对或同向极性对）：
     - **同向规则环境（$s = +1$）**：历史任务中，语义同极性句子获得**相同标签**（$y_{j,2} = y_{j,1}$），反极性句子获得**相反标签**；
     - **反向规则环境（$s = -1$）**：完全相同的历史文本，将每个历史任务第二句的标签规则**取反**（语义同极性句子获得**相反标签** $y_{j,2} = \neg y_{j,1}$）。
   - **新目标任务 $D$**：只给出**第一条带噪/单条示例** $(x_1^*, y^*)$，再查询另一条同极性新句子 $x_q^*$ 的标签：
     - 因为目标任务本身的映射 $c^*$ 等概率随机，$y^*$ 在 $s=+1$ 和 $s=-1$ 下的边缘分布均为 50% `X` / 50% `Y`——**单看目标任务无法推断 $s$，模型必须从历史任务 $C$ 中学习“如何利用新标签 $y^*$”**。
4. **学习响应指标（完全类比阶段 I 的斜率 $J_\theta = \partial f / \partial y$）**：
   - 固定历史 $C$ 与目标句子 $(x_1^*, x_q^*)$，令 $g_\theta(C, x_1^*, y^*, x_q^*) = \text{logit}(X) - \text{logit}(Y)$ 表示查询位置输出 `X` 相对 `Y` 的对数几率（log-odds）。
   - 定义离散学习响应（标签敏感度斜率）：
     $$\Delta_\theta(C; D) = \frac{1}{2}\Big(g_\theta(C, x_1^*, \text{X}, x_q^*) - g_\theta(C, x_1^*, \text{Y}, x_q^*)\Big).$$
   - **理想行为检验**：
     - $C_+$ 下 $\Delta_\theta > 0$（示范标 `X` 则倾向预测 `X`，示范标 `Y` 则倾向预测 `Y`）；
     - $C_-$ 下 $\Delta_\theta < 0$（示范标 `X` 反而倾向预测 `Y`，模型利用目标标签的方式被历史精确翻转）；
     - 无历史（$J=0$）与配对破坏历史（`broken_pairing`）作为基线对照；随历史任务数 $J \in \{0, 1, 2, 4, 8\}$ 绘制响应幅值曲线与错误历史负迁移（准确率和交叉熵退化）曲线。

### 3.3 实验 5B：真实 LLM“未见目标前”KV Cache 跨独立任务因果迁移（镜像实验 3）

完全沿用阶段 I [03_Causal_Transfer.md](../experiments_phase1/reports/03_Causal_Transfer.md) 的零泄露隔离协议：
1. **严格前缀截断**：仅将历史前缀 $C_{\text{donor}}$（来自环境 $s_A$）与 $C_{\text{recip}}$（来自环境 $s_B = -s_A$）送入冻结 LLM，在**任何目标句子与标签进入前**分别缓存各层注意力键值状态 `past_key_values`（`K_l, V_l`）。
2. **结构对齐**：保持供体与受体历史前缀具有相同的模板结构与分段位置索引（必要时按任务槽位对齐历史标签 token 索引与分隔符索引），避免纯位置错位干扰。
3. **分层与分位置干预扫描（先在独立校准集定位，再在封存测试集验证）**：
   - **层级扫描（Layer Sweep）**：逐层或按 4 层窗口（如 28 层的浅/早中/中/深层）将供体历史 KV 替换进受体缓存，定位真实 LLM 的规则承载核心层（检验是否呈现与阶段 I 类似的“中层高度集中”而非均匀分布或末层集中）。
   - **位置对比（Position Dissection，呼应 `every_v` vs `end` 与 *Label Words as Local Task Vectors*）**：在选定核心层组内，对比四类位置子集：
     1. `every_label`：历史各任务第二句（结果位）及标签词 token 位置；
     2. `content_only`：历史各任务自然语言句子正文 token 位置（不含标签词）；
     3. `end_only`：仅历史前缀最后一个分隔符 token 位置；
     4. `full_prefix_at_layers`：选定层组的全部历史位置。
4. **必配严格对照（延续阶段 I 协议）**：
   - `identity`（未干预受体基线）与 `full_cache`（全层全位置替换阳性对照）；
   - `same_env_fresh_history`（同供体环境、完全不同领域/句子的全新历史，证明迁移的是抽象规则而非记忆具体文本）；
   - `perm_history`（打乱历史任务顺序）；
   - `broken_pairing`（破坏历史任务内两句标签关联）；
   - `norm_matched_noise`（同层同位置注入等范数高斯噪声）；
   - `random_layers` / `random_positions`（等预算随机位置/随机层对照）。
5. **Base vs Instruct 对比分析**：分别在 `Qwen2.5-1.5B` 与 `Qwen2.5-1.5B-Instruct` 上运行完全相同的评测集，对比两者在：
   - 反转规则 $C_-$ 的可塑性（Instruct 是否因为强指令/语义先验而更抗拒反转，还是因为指令微调而更擅长遵循上下文规则？）；
   - 规则状态在深度与 token 位置上的集中度差异。

### 3.4 本机 RTX 5060（8 GB）工程配置与隔离规范

经核查，本机 GPU 环境（`D:\RVC\RVC20240604Nvidia50x0\runtime\python.exe`）为 **Python 3.9.13 + PyTorch 2.8.0+cu128 + CUDA 12.8**，当前尚未安装 `transformers` 且本地 HF 缓存为空。为确保零污染现有环境与 `experiments_phase1/`：

1. **目录完全隔离**：
   - 新建独立目录 `d:\NLP\experiments_nlp_bridge\`（含 `deps/`、`src/`、`configs/`、`data/`、`analysis/`、`figures/`、`reports/`、`logs/`）；
   - 严禁修改 `experiments_phase1/`、`ICL_Research_Plan_5_Iterations.md`、`output/`、`tmp/`。
2. **依赖与模型选择（兼容 Python 3.9 与 8 GB 显存）**：
   - 通过 `pip install --target experiments_nlp_bridge/deps` 安装 Python 3.9 兼容版本：`transformers>=4.44,<4.49`、`tokenizers`、`safetensors`、`huggingface_hub`、`accelerate`；
   - 模型优先选用 **`Qwen/Qwen2.5-1.5B`** 与 **`Qwen/Qwen2.5-1.5B-Instruct`**（原生支持 `transformers>=4.43`，支持 `HF_ENDPOINT=https://hf-mirror.com` 或 ModelScope 镜像快速下载）；
   - 如需补充课程 Ch10 同款 **`Qwen3-1.7B`**，可在独立 Python 3.10+ conda 环境运行（不强求，视下载与环境耗时决定）。
3. **显存与耗时预算（保守估计）**：
   - `Qwen2.5-1.5B` BF16 权重显存占用约 **3.1 GB**；
   - 纯前向推理（`torch.inference_mode()`），序列长度 256–512 token、batch size 4–8 时，激活与 KV Cache < **0.8 GB**，总峰值显存约 **4.0–4.5 GB**（远低于 8 GB 显存上限）；
   - 评测规模：256 组校准对 + 512 组独立测试对 × 多种对照，预计总计 GPU 耗时仅 **0.4–0.8 小时**。
4. **防泄露与统计标准（对齐阶段 I）**：
   - 确定性哈希种子切分 `calib` 与 `test` 任务池；
   - 所有主指标同时报告点估计与 **5000 次按历史对/任务分组的配对 bootstrap 95% CI**；
   - 明确声明结论边界：即使真实 LLM 上出现“Instruct 对反向规则存在先验抵抗”或“迁移相对合成模型更分散”等部分否定结果，同样如实汇报并从预训练语义先验角度做机理归因，**绝不樱桃采摘或夸大主张**。

---

## 四、Tier 0 必做升级：ACL 论文与答辩 PPT 的 NLP 课程强关联叙事重构

无论是否推进 Tier 2，**最终提交的 ACL 格式论文和答辩 PPT 都必须完成叙事口径切换**——从“统计学习/合成回归”视角升级为“**大模型上下文学习机理与上下文工程（ACL / NLP）**”视角。

### 4.1 论文各章节与 CS3602 课程内容的显性锚定蓝图

| ACL 论文结构 | 建议写法与核心叙事 | 显性关联的 CS3602 课程章节 |
| :--- | :--- | :--- |
| **Title & Abstract** | 建议突出 LLM/Transformer 上下文学习机理，例如：*Identifying and Transferring Context-Conditioned Learning Rules in Autoregressive Transformers*；摘要第一句从大语言模型权重冻结下的上下文学习（ICL）现象切入，说明本文采用**“受控因果显微镜（解析可解数值 Transformer）+ 真实预训练 LLM 自然语言验证”**的双层证据链 | Ch1（NLP 范式演进）、Ch9（Transformer）、Ch11（预训练 LLM 与 ICL） |
| **1. Introduction** | 1) 从传统单任务专用架构（Ch6/8）→ 预训练+微调（Ch11/12）→ 预训练+提示/ICL（Ch1/11）引出核心机制疑问；<br>2) 阐明为何需要受控合成实验作为第一步（消除预训练语料泄露、控制目标边缘分布与协方差谱、提供闭式贝叶斯参照）；<br>3) 总结四环受控机理发现 + 真实预训练 LLM 自然语言迁移验证 | Ch1、Ch6、Ch8、Ch9、Ch11、Ch12 |
| **2. Related Work** | 拆为三条清晰 NLP 文献脉络：<br>① **In-Context Learning & Bayesian / Algorithm Selection**（Garg, Bai, Letey, Zhu）；<br>② **Mechanistic Interpretability & Task/Function Vectors in LLMs**（Hendel EMNLP 2023, Todd ICLR 2024, Zheng *Label Words as Local Task Vectors*）；<br>③ **Parameter Updates vs. Context Engineering & Memory**（对比 LoRA 低秩参数更新与推理期前缀 KV Cache 状态复用） | Ch9、Ch11、Ch12（LoRA）、Ch14（Context Engineering / Memory） |
| **3. Controlled Experimental Framework** | 保留阶段 I 全部数学优雅性（2D 配对校准、4D 连续旋转、闭式贝塞尔/截断数值积分、凸包反证、17 阶高斯-埃尔米特正交分解），并清晰交代因果 Decoder-Only Transformer 架构细节（块内/全局因果注意力掩码、KV 缓存切分） | Ch3（梯度/求导与优化鞍点分析）、Ch9（Causal Attention / RoPE 对照） |
| **4. Controlled Mechanistic Findings (Exp 1–4 & Branch A)** | 精炼呈现阶段 I 四大核心实证结果（配 4 张精选高信息量主图：`e2_rotation`、`e3_transfer`、`e4_attribution`、`branchA`）及 `mt` NLL 鞍点诊断（放附录或简述） | Ch3（优化动态与鞍点）、Ch9（自注意力路由） |
| **5. Bridging to Pretrained Language Models (Exp 5)** | **课程关联度核心定海神针**：汇报 `Qwen2.5-1.5B` Base vs Instruct 在自然语言情感/蕴含配对任务上的 Log-Odds 学习响应翻转（5A）与未见目标前分层/分位置 KV 缓存迁移（5B），重点对照 `every_label` vs `end_only` 与阶段 I `every_v` vs `end` 的结构一致性，并剖析 SFT/RLHF 对先验固化的影响 | Ch4（Tokenizer 单 token 控制）、Ch6（情感/蕴含分类）、Ch10（Logits 分布）、Ch11–13（Base vs Instruct）、Ch14（KV Cache 上下文状态） |
| **6. Discussion & Implications for NLP Systems** | 专设一节讨论机理发现对现代 NLP 系统的启示：<br>① **对标 Ch12（SFT / LoRA）**：冻结权重下的中层低秩激活子空间（`rank2`）与 KV 状态重写，可视作推理期的“临时隐式微调”；<br>② **对标 Ch14（Context Engineering & Agent Memory）**：`every_v / every_label` 分布式存储说明长上下文压缩与 KV Cache 驱逐策略不能只保留末尾摘要 token，而应重点保护历史任务的**结果/标签锚点位**；分支 A 的“局部缺口跨度主导 OOD 拉回”则提示多智能体跨任务经验库（Co-Learning / RAG）构建应重视覆盖均匀度而非仅堆叠总样本量 | Ch7（检索）、Ch12（PEFT/LoRA）、Ch14（Context Engineering / Co-Learning） |
| **7. Limitations & Ethics** | 严格保留阶段 I 的诚实边界声明（不宣称“发明新算法”、不将 `mt` NLL 停滞归咎于架构上限、说明 1.5B 模型规模与受控任务范围的局限） | 符合 ACL 强制 Limitations 规范 |

### 4.2 答辩 PPT 改造要点（10–12 页紧凑节奏）
- **第 1–2 页（背景与动机）**：用课程第 1/11 章的“NLP 范式演进”开场，直接落到“大模型为什么只看几个上下文示例就能切换学习规则？这一机制能否在 KV 缓存层面定位和迁移？”。
- **第 3–4 页（双层方法框架）**：一张总览图同时展示“左半边：受控数值因果 Transformer（可算闭式贝叶斯解）” + “右半边：真实开源预训练 LLM（自然语言分类 + KV Cache 移植）”，让老师一眼看清全貌。
- **第 5–8 页（受控机理四环结果）**：一页一个核心结论（凸包证伪、Layer 1 + `every_v` 因果迁移、88% 方向拉回误差归因、2×60° vs 4×30° 缺口布局对比）。
- **第 9–10 页（真实 LLM 自然语言桥接验证）**：展示 `Qwen2.5-1.5B` Base vs Instruct 的 Log-Odds 翻转曲线与分层/分位置 KV 迁移热力图，直观呈现与阶段 I 的呼应与差异。
- **第 11 页（与课程主线的机制启示）**：明确串起 **Transformer Attention（Ch9）— ICL（Ch11）— LoRA 对比（Ch12）— KV Cache 上下文工程与 Co-Learning 记忆（Ch14）**。
- **第 12 页（局限、主张边界与可复现资产）**：展示全部开源复现脚本、SHA-256 指纹与单卡 < 2.5 小时总算力。

---

## 五、Tier 2 可选加分扩展（时间充裕时二选一，不做多线发散）

若 **12 月 27 日前**顺利完成 Tier 1 且仍有余力，可择一补充轻量对照实验（均 ≤ 1.5 GPU 小时）：

- **选项 2A（强化 Ch12 关联：LoRA vs 上下文 KV 迁移）**：
  - 在实验 5A 的同一自然语言反转任务上，对 `Qwen2.5-1.5B` 的 `q_proj, v_proj` 训练极轻量 LoRA（`rank=4/8`，仅 200–500 条样本，对照课程 Ch12 LoRA 原理），对比“参数空间低秩微调（LoRA）”与“冻结权重前置历史 KV 移植（ICL）”在**未见领域泛化精度、推理额外上下文长度、规则切换灵活性**上的权衡。
- **选项 2B（强化 Ch7 + Ch14 关联：检索过滤缓解错误历史负迁移）**：
  - 构造混入 50% 错误规则/噪声领域历史任务的长上下文，在实验 5A 或阶段 I 场景中引入轻量检索器（BM25 / 句向量相似度，Ch7），验证上下文检索过滤能否有效消除实验 1 观察到的“错误历史负迁移（`+1.8513` MSE）”——直接衔接第 14 章 **RAG 长期记忆** 与 **Co-Learning 经验检索**。

---

## 六、10 天倒排执行时间表与止损线（2026-12-24 至 2027-01-03）

| 日期 | 核心任务 | 具体交付物 | 质量与止损门槛 |
| :--- | :--- | :--- | :--- |
| **12/24（周四）** | 锁定本方案；搭建 `experiments_nlp_bridge/` 隔离环境与依赖；下载 `Qwen2.5-1.5B`（Base & Instruct）并跑通 Tokenizer 单 token 校验与显存微基准 | 依赖安装记录、模型加载脚本、显存与吞吐基线日志 | 峰值显存须 ≤ 5.5 GB；若镜像下载受阻立刻切换 ModelScope 或 0.5B/1.5B 备用源 |
| **12/25（周五）** | 构造多领域自然语言数据集与对称中性标签生成器；完成防泄露检查；运行 **实验 5A**（Base vs Instruct，跨 $J \in \{0,1,2,4,8\}$ 的 Log-Odds 响应翻转与负迁移） | `data/` 任务池、`e5a_response.json`、实验 5A 对比图 | 校验 $y^*$ 边缘分布 50/50 及 A/B 符号互换去偏；确认无领域/句子重叠 |
| **12/26（周六）** | 编写并运行 **实验 5B**（未见目标前 `past_key_values` 分层扫描 + `every_label` / `content_only` / `end_only` 位置对比 + 全部 7 项对照）；5000 次配对 bootstrap 出图 | `e5b_kv_transfer.json`、分层/分位置迁移图、`05_LLM_Bridge.md` | **12/27 零点止损线**：若 5A/5B 已出稳定结论，直接冻结进入写作；无论正负结果均按统计协议如实记录，不拖延写作 |
| **12/27（周日）** | （可选）如 5A/5B 进展极快，择一补跑 Tier 2A/2B；否则直接冻结全部实验图表，搭建官方 **ACL LaTeX 模板**（`paper/`）并完成全文提纲与所有表格生成 | ACL 论文骨架、自动生成的 LaTeX 表格与高清矢量图 | 确认正文严格符合 ACL 双栏格式（通常 8 页正文 + 无限附录/参考文献） |
| **12/28–12/30（周一–周三）** | 撰写 ACL 完整论文正文（Abstract、Intro、Related Work、Controlled Framework、Exp 1–4 & Branch A、Exp 5 LLM Bridge、Discussion、Limitations）与附录（含数学推导、完整统计表、SHA-256 与复现说明） | ACL 论文初稿 PDF | 逐节对照第四节课程锚定表自检，确保 Ch1/4/6/9/10/11/12/13/14 显性自然融入而非生硬贴标签 |
| **12/31–01/01（周四–周五）** | 论文精修、交叉核对所有数字与 JSON 日志完全一致；整理公开 **Git Repo**（清洗冗余临时文件、更新根 `README.md` 纳入阶段 II 桥接复现命令） | 论文终稿 PDF、整洁可复现的 Git 仓库 | 所有正文表格数值 100% 与仓库 JSON 一致；单人从零跑报告脚本无报错 |
| **01/02（周六）** | 制作期末答辩 PPT（按 4.2 节 12 页结构）并模拟演练计时 | 答辩 PPT 终稿 | 重点打磨口头讲清“为何先数值受控、再 LLM 验证”的逻辑闭环 |
| **01/03（周日）** | 最终校验三件套（ACL Paper PDF + Git Repo 链接/压缩包 + PPT），提前于 23:59 前在 Canvas 完成提交 | Canvas 正式提交记录 | 留出至少 6 小时缓冲时间应对网络或格式检查 |

---

## 七、提交前“课程关联度”自检清单

在最终上传 Canvas 前，逐条核对以下 6 项是否全部打钩：
- [ ] **标题与摘要**：第一眼即明确是 **NLP / LLM 上下文学习与 Transformer 注意力机理研究**，而非纯数值回归作业；
- [ ] **真实自然语言验证**：论文包含至少一节基于**开源预训练语言模型 + 自然语言分类/语义任务 + Next-Token Logits + KV Cache 移植**的实证验证（实验 5A & 5B）；
- [ ] **预训练 vs 后训练对照**：定量比较了 Base 与 Instruct（SFT+RLHF）在上下文学习规则调制上的行为与内部机制差异；
- [ ] **课程知识闭环**：Introduction、Related Work 与 Discussion 中自然、实质性地对话了 **Transformer（Ch9）、解码 logits（Ch10）、预训练/ICL（Ch11）、LoRA（Ch12）、RLHF（Ch13）与 Context Engineering/KV Cache/Co-Learning（Ch14）**；
- [ ] **ACL 格式合规**：使用标准 ACL LaTeX 模板，包含完整 `Limitations` 章节，所有图表字号清晰、统计置信区间完整；
- [ ] **代码可复现**：Git 仓库包含 `experiments_phase1/` 与 `experiments_nlp_bridge/` 的完整代码、环境说明、冻结统计 JSON 与一键重建报告命令。
