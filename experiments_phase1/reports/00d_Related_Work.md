# 阶段 I　相近工作与可检验差异

本表对照论文正文、相关附录和可访问的作者实现。它限定可主张的范围，未做穷尽式新颖性检索。表内对本项目的判断来自实验设计，不是被引论文的结论。

| 研究 | 已支持的解释 | 本项目的可检验差异 |
|---|---|---|
| [Zhu、Oermann、Cho，2026，正文及附录 C](https://arxiv.org/pdf/2606.20538) | 由多个先验任务构成前缀，用多任务 ICL 适应变化的层级先验。 | 固定目标可见数据和协方差谱，沿独立标签测整个响应。用预先声明的候选库和角度支持集界限检查可否由选择或混合解释。 |
| [Letey 等，2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/d133e4b815a42d28dd3783b7bb2ae8d6-Paper-Conference.pdf) | 训练和测试任务协方差对齐程度影响回归 ICL 的泛化。理论覆盖线性注意力，另有 Transformer 结果。 | 显式改变同一固定模型推理时看到的历史，并把缺口内的损失拆为有限信息、响应偏差及可能的交互项。只固定协方差谱并不能保证训练先验与测试先验一致。 |
| [Bai 等，2023，第 4 节](https://papers.nips.cc/paper_files/paper/2023/file/b2e63e36c57e153b9015fece2352a9f9-Paper-Conference.pdf) | Transformer 可在上下文中实现算法选择，包含先检验任务特性、再选算法，以及对候选结果作验证等机制。 | 逐个固定标签和查询检验候选输出包络。允许目标相关权重时，仍可检验逐点上界。对候选外的规则、非凸组合及任意扩大库不作排除。 |
| [Todd 等，2024，第 2.3 节和附录 G](https://arxiv.org/pdf/2310.15213) 与 [Hendel 等，2023](https://aclanthology.org/2023.findings-emnlp.624.pdf) | 从上下文中提取并干预功能相关状态，能改变任务表现。 | 缓存移植在新目标采样前完成。将同一缓存接到多项全新任务，用去截距响应曲线与供体的距离差衡量迁移。 |
| [Zheng 等，arXiv 2406.16007](https://arxiv.org/pdf/2406.16007) | 局部任务信息可分布在不同示例标签附近。 | 以相同目标比较单个位置、若干位置、多头和多层。原方案的 arXiv 编号现对应题名 *Label Words as Local Task Vectors in In-Context Learning*，这里按编号和现题名引述。 |
| [Shen 等，arXiv 2610.24441](https://arxiv.org/pdf/2610.24441) | 从跨任务自适应核的角度解释 ICL，在若干回归场景分析核与注意力的关系。 | 直接测标签响应并检验指定有限凸组合。超出候选库仍与输入依赖的自适应核相容。 |

## 作者实现核对

- Zhu 等的[任务生成器](https://github.com/martianmartina/multi-task-bayesian-icl/blob/main/src/data/multi_task_linear.py)分开标记历史任务和目标任务。[输入准备](https://github.com/martianmartina/multi-task-bayesian-icl/blob/main/src/models/implicit_model_new.py)把当前输入与前一个标签拼接。[多任务损失](https://github.com/martianmartina/multi-task-bayesian-icl/blob/main/src/models/multi_task_implicit_model.py)按预测角色选取位置。这里采用附录 C 所述 8 层、隐藏宽度 128、前馈宽度 512、8 头和 RoPE。任务生成器换成本研究的四维回归，每条序列只在末尾预测一个随机隐藏坐标，避免另一个隐藏真值输入模型。比较均值 MSE，训练采用高斯负对数似然。批量、训练总量和任务分布有差异，属于缩小版范式对照。
- Letey 等的[采样器](https://github.com/Pehlevan-Group/task_alignment_governs_icl_preprint/blob/main/transformer_codebase/data_generation/regression_structured.py)显式接收任务协方差矩阵或指定的回归权重。这里分别生成条件独立的历史任务和目标，另设可见块始终不变的跨块旋转结构。
- Bai 等的[任务定义](https://github.com/allenbai01/transformers-as-statisticians/blob/main/src/tasks.py)包含线性、稀疏、噪声及非线性任务类。本文的库成员是给定角度的条件均值映射，不能用本实验否定异类算法之间的选择。
- Todd 等的[提取代码](https://github.com/ericwtodd/function_vectors/blob/main/src/utils/extract_utils.py)和[干预代码](https://github.com/ericwtodd/function_vectors/blob/main/src/utils/intervention_utils.py)涉及头激活聚合、替换和函数向量注入。本文直接修改历史的键值缓存。全缓存替换等同于更换历史，成功只验证测量流程。

## 结论边界

给定同一历史的最优条件均值随标签变化，可能由固定参数的通用推断程序实现。即使观察到越界、迁移或误差可预测，也不能据此断言 Transformer 发明了新算法。显式利用环境角度拟合的低秩基是有监督定位工具。只有在独立移植中优于匹配对照，才有理由主张所选分量影响行为。
