# ICL 研究方案：五轮迭代与单卡执行计划

日期：2026-11-11。资源假设：一张标准 RTX 5060，8 GB 显存。目标：以可证伪的机制问题为核心，争取形成可投 ICML、ICLR 或 NeurIPS 的研究。录用、创新性审查和实验结果均不能预先保证。

本文中的“可变现”按用户的解释理解为能够转化为有竞争力的论文，不指商业收入。本文已完成文献核查、实验构造、解析推导和 CPU 数值校验；尚未训练 Transformer，未实测 RTX 5060 的速度或显存。

## 1. 最终建议与科学问题

建议研究：**上下文能否改变模型从新数据中学习的规则？这种改变能否被识别、迁移，并解释未见任务结构上的成功与失败？**

暂定英文题目：*Identifying and Transferring Context-Conditioned Learning Rules*。

给模型一组历史任务 C，再给一个独立的新任务 D，模型预测新任务的查询点。希望辨别的不是“模型有没有利用上下文”这一宽泛现象，而是三个可检验的层次：

1. 同一个新任务、完全相同的示例，改变历史任务后，模型对新标签的利用方式是否改变？
2. 这种改变是否超出预先指定的有限候选学习规则及其混合所能解释的范围？
3. 从历史任务中产生的内部状态，能否迁移到其他独立任务，改变整个学习响应，而不是只改变某个答案？

“在上下文中选择已学算法”与“在上下文中构造新算法”不是可以仅凭预测准确率严格二分的问题。固定权重可以实现一个通用推断过程；其输入依赖的输出学习规则可以是新的，但产生规则的计算过程仍来自训练。本项目不预设结论为“发明算法”，也不以排除贝叶斯推断为目标。层级贝叶斯是重要解释和基线。

这里的研究价值是给“学会了如何学习”设置比普通准确率更严格的证据要求，并寻找决定这种能力何时可泛化的结构条件。这比只比较二分类和三分类更直接地回答原始问题。

## 2. 五轮实质迭代

### 第一轮：训练任务多样性是否改变模型的算法偏好？

**方案。** 从头训练小型数值 Transformer。A 组只有线性任务，B 组增加非线性决策边界或局部结构。测试与最小二乘、岭回归、逻辑回归、核方法、kNN 的预测一致性，以及未见任务的误差。

先澄清：kNN 是基于邻域的监督学习方法，不等同于聚类。在线性分类上也不能仅因标签来源线性，就断定最优或实际采用的是最小二乘；损失、噪声模型、先验和样本量都重要。

**自评。** 单卡可行，作为熟悉训练管线的实验有价值，但独立论文创新不足。Garg、Akyurek 等已研究合成任务上的算法学习；Bai 等已研究 ICL 内算法选择。Letey 等进一步研究了训练—测试任务协方差对齐，以及增加多样性为何既可能有益也可能有害。[1–4] 多种算法在同一测试分布上预测接近，预测一致性不能唯一识别内部算法。不同任务的难度又会混入结果。

**迭代决定。** 不把“更多任务种类让模型更通用”作为主贡献。保留小模型和算法基线，下一轮将模型权重固定，只操纵推理时的任务历史。

### 第二轮：让上下文中的历史任务教会模型如何学习后续任务

**方案。** 输入“历史任务 1、历史任务 2、……、新任务的少量示例、新查询”。各任务函数独立，但共享一个可变化的环境结构。观察历史是否提高新任务的样本效率。

**自评。** 与用户的问题更接近；任务维度和上下文短时仍适合单卡。但“用多个任务改善后续 ICL”已被直接研究。Coda-Forno 等的 Meta-in-context Learning、Ashman 等的 In-Context In-Context Learning，以及 Zhu 等 ICML 2026 的 Multi-Task Bayesian ICL 都与此高度相关。[5–7] 后者明确用数据集前缀表示先验，并研究跨先验族适应。因此，只实现“前几个任务透露先验，后一个任务学得更好”，不足以构成新论文。

**迭代决定。** 将贡献从“性能提高”转向“解释能否被区分”。必须构造：新任务看到的示例完全一样，历史却要求不同的学习响应。

### 第三轮：构造目标示例完全相同、正确学习规则相反的配对实验

**方案。** 使用二维线性回归。每个任务有自己的系数 w1、w2。在环境 + 中二者正相关，在环境 − 中负相关，但各自的边缘分布完全一样。历史任务同时展示两个方向；新任务只展示第一个方向，再询问第二个方向。于是新任务自身的示例不能识别环境，历史任务可以。

将同一组新任务示例分别接到两个历史前缀后。若新标签 y 增大，环境 + 下合理预测上升，环境 − 下合理预测下降。测量这种“标签变化引起预测怎样变化”的响应，远比只测最后一个答案更明确。

**自评。** 目标输入、标签边缘分布和协方差谱可精确控制；有闭式最优解，几乎无需 GPU 就能检查实验是否成立。文中第 3 节给出推导，第 7 节给出已经运行的 CPU 校验。然而，两个环境仍可由一个二选一开关解决。行为响应也不等于内部因果机制。这个实验值得做，但只能作为校准实验，不能单独支撑“通用算法学习”的结论。

**迭代决定。** 将二选一推广为连续的任务结构，并加入对明确算法库假说的反证，以及跨独立任务的内部状态迁移。

### 第四轮：识别连续学习规则，并检验其因果迁移

**方案。** 将正负相关推广为相同强度、不同方向的跨变量关联。保持目标可见数据分布和总体谱不变，让正确的学习映射连续变化。先从四维、一个旋转角开始，再按证据扩展。

同时进行两种检验：

- 对预先定义的有限算法库，寻找其任何单选或凸混合都无法解释的预测；不能只看模型比某个单一算法好。
- 从接触目标任务之前的历史状态中选择一小部分进行移植，然后输入新采样的目标任务。检验改变的是对新标签的整体响应，而不只是一个输出值。

**自评。** 这一轮才形成较强的科学贡献候选：区分“已有任务答案的迁移”与“后续学习方式的迁移”。不过 Function Vectors、Task Vectors、分布式规则向量等已有大量相关工作，隐藏状态替换本身不新。[8–10] 学习算子的有限差分也不天然构成创新。贡献必须来自严格的实验识别能力、对泛化的定量解释和实质的新发现。

此外，连续参数适应仍可能是训练所得通用推断算法的执行；不能由此证明模型创造了完全新颖的算法。若同时追求大模型、分类、非线性、因果电路和应用，范围也会失控。

**迭代决定。** 收窄为一个主问题、一个主要任务族和一条逐级证据链。设置两周启动门槛、单卡总预算和追加算力门槛，避免为宏大结论无限扩实验。

### 第五轮：收敛到可执行、可停止、可投稿的研究

**最终方案。** 研究“可复用的上下文学习规则”在未见结构上的形成与失效。二维配对实验用于校准，四维连续旋转实验用于主要结论；八维组合结构是有条件扩展。主模型从头训练，约 80 万至 480 万参数，输入直接使用数值向量。

计划形成三项相互支撑的结果，而非预先承诺某种正结论：

1. **实验识别：** 在目标示例与难度受控时，区分固定学习规则、明确的有限规则库，以及超出该规则库的连续适应。
2. **机制证据：** 在尚未看到目标任务时形成的部分内部状态，能否迁移其对独立目标标签的响应；并说明迁移失败何时可能只是表示分布式，而非能力不存在。
3. **泛化解释：** 学习响应偏离统计参考解的程度，能否定量解释未见结构下的预测误差，揭示单看训练准确率无法发现的失败条件。

**自评。** 单卡可行性较高，科学问题明确，基础校验成本低，且允许得到有价值的否定结果。但新颖性仍是待通过完整近邻文献核查与实际结果确认的“候选”，不是已证明的属性。仅做二维正负切换、仅重复贝叶斯适应、仅发现一个可读出的向量，均达不到预期论文强度。若只有这些结果，应收缩为复现项目或更换问题，不应靠增大模型包装贡献。

选择这一方案的理由：它直接对应用户对“学习能力来源”的疑问；避开类别数与难度混淆；小模型允许严格控制训练经历和开展干预；关键的否定结果也有解释价值。它是当前资源与目标下更值得先验证的选择，不是对全部可能研究方向的全局最优保证。

## 3. 核心实验的精确定义

### 3.1 二维配对任务

环境 s 在 {−1,+1} 中等概率取值。给定环境，每个任务独立采样：

$$
w\mid s\sim\mathcal N(0,\Sigma_s),\qquad
\Sigma_s=\begin{pmatrix}1&s\rho\\s\rho&1\end{pmatrix},\qquad 0<\rho<1.
$$

任务是 y = wᵀx + ε，观测噪声 ε ~ N(0,σ²)。历史中每个任务在 e1、e2 上各给一次观测：

$$
z_j=(w_{j1}+\epsilon_{j1},\;w_{j2}+\epsilon_{j2}).
$$

新任务的 w* 与所有历史任务独立。新任务只给 (e1,y)，其中 y = w*1 + ε；询问 e2 处的无噪声值 w*2。

关键控制：

- 两个环境下新任务可见的 y 都服从 N(0,1+σ²)，目标示例不能单独揭示 s。
- 两个环境的协方差特征值都为 1±ρ，标签边缘和噪声相同。
- 历史与目标没有共享的具体系数或答案，只共享相关结构。
- 任务边界、顺序规则、长度、位置编码等格式一致，不用环境名称或文字提示泄露 s。
- 同一目标 (e1,y)、同一查询 e2，分别置于 C+、C− 后；通过将每个历史任务第二个观测取负，构造有效的对照前缀。

记 v=1+σ²。已知环境时：

$$
\mathbb E[w^*_2\mid y,s]=\frac{s\rho}{v}y.
$$

有限历史时，令 C={z1,…,zJ}，可精确计算：

$$
m(C)=\mathbb E[s\mid C]
=\tanh\left(\frac{\rho\sum_{j=1}^J z_{j1}z_{j2}}{v^2-\rho^2}\right),
\qquad
\hat y_{\mathrm{Bayes}}=a_Cy,\quad a_C=\frac{\rho}{v}m(C).
$$

这个条件下目标可见标签的分布不依赖 s，所以它不会额外更新环境后验。一般多任务回归不一定具有这个性质，不能将这里的线性形式随意推广。

基准风险：

$$
R_{\text{无历史}}=1,\qquad
R_{\text{已知环境}}=1-\frac{\rho^2}{v},\qquad
R_{\text{确信错误环境}}=1+\frac{3\rho^2}{v}.
$$

第二项是拥有额外环境信息的下界，不是与有限历史模型等信息的公平基线。主要比较应使用有限历史的贝叶斯预测。需要区分两种配对：在两个各自一致的世界里，保持目标已见的第一个坐标和标签相同，同时将历史的第二坐标与目标隐藏的第二系数一起取反；这是学习规则的有效对照。若只将历史取反、目标隐藏系数和真值保持不变，则是错误历史导致的负迁移测试。后者的目标示例本身不能揭示冲突，不能要求模型凭空知道历史不可靠。

### 3.2 测量“怎样从标签学习”

记神经网络预测为 fθ(C,X,y,xq)。测量：

$$
J_\theta(C,X,y,x_q)=\frac{\partial f_\theta(C,X,y,x_q)}{\partial y}.
$$

它回答：新任务第 i 个标签稍微变化，查询预测会怎样变化？在本实验的最优线性规则中，J 就是 aC。训练后冻结权重，使用自动微分或中心有限差分测量。有限差分在少量校准样本上对比多个步长，避免将数值误差当成机制。

对一般网络，局部导数不是完整算法。必须检查多个标签值上的响应、截距、齐次性与可加性。若显著非线性，则直接报告响应曲线及非线性残差，不把单点导数当成全局学习规则。

在线性响应的条件下，若模型为 â(C)y，则由条件期望的平方损失分解：

$$
R(\hat a)-R(a_C)=v\,\mathbb E[(\hat a(C)-a_C)^2].
$$

这个标准恒等式将规则误差与预测风险联系起来，但它本身不是新的理论贡献。若模型存在截距或非线性残差，应报告相应误差项，不能套用简化等式。

### 3.3 四维连续结构：主要实验

令 w=(u,v)，u、v 都是二维向量，协方差为：

$$
\Sigma_\phi=\begin{pmatrix}I_2&B_\phi\\B_\phi^\top&I_2\end{pmatrix},
\qquad B_\phi=\rho R(\phi),
$$

R(φ) 是二维旋转矩阵。历史任务观测四个坐标方向；目标任务仅观测 u 块的两个标签，再查询 v 块。所有 φ 下的协方差谱都是相同的 1±ρ，目标可见标签分布也相同。已知 φ 时目标映射为：

$$
\hat v=\frac{\rho}{1+\sigma^2}R(\phi)^\top y_u.
$$

训练与测试分开报告：

- **未见实例：** 同一角度分布中重新采样任务。不是 OOD。
- **结构插值或外推：** 训练限定角度区域，测试不重叠区域。明确称为环境参数分布偏移。
- **组合扩展：** 八维中组合不同关联部件。若同时改变秩或有效维数，就不能声称难度完全相同；使用参考风险差及匹配基线报告。

四维只有一个环境角度，有限历史参考解可通过一维数值积分计算，并做积分网格收敛检查。不要一开始就引入高维不可校验的“oracle”。

OOD 时严格区分：按训练先验计算的贝叶斯预测、按预先声明的宽参考先验计算的有限数据预测，以及知道真实环境参数的下界。宽参考先验带来额外的模型知识，不能把其优势全算成神经模型的推断缺陷。额外加入无需正确测试先验的似然/经验协方差估计基线。


在全圆均匀环境先验下，四维实验还有更便宜的闭式参考。历史的带噪观测记为 (u_j,v_j)，令 q=1+σ²，并定义：

$$
T_c=\sum_j(u_{j1}v_{j1}+u_{j2}v_{j2}),\qquad
T_s=\sum_j(u_{j2}v_{j1}-u_{j1}v_{j2}).
$$

后验密度正比于 exp(ℓc cosφ + ℓs sinφ)，其中 (ℓc,ℓs)=ρ(Tc,Ts)/(q²−ρ²)。记 κ=√(ℓc²+ℓs²)、μ=atan2(ℓs,ℓc)，则：

$$
\mathbb E[R(\phi)\mid C]=\frac{I_1(\kappa)}{I_0(\kappa)}R(\mu),
$$

I0、I1 是第一类修正贝塞尔函数。因此可直接计算最优响应，独立用一维积分验证。训练先验若限定角度范围，则改用该范围上的积分；不要直接套用全圆先验公式。

### 3.4 可证伪的有限算法库假说

预先固定候选规则 A1,…,AK，不根据测试结果任意增加。比较硬选择、依赖历史的软混合，并为更强的选择器允许使用目标示例。

对固定输入和标签，任何凸混合的输出必须落在候选输出的凸包中。因此可提前按理论构造“候选库存在可测缺口”的任务，再检验模型是否稳定地超出这个包络并接近参考预测。若混合权重只依赖 C 而不依赖目标标签，则整体线性响应也应落在候选算子的凸包中。

注意两个限制：

1. 权重可依赖目标标签时，导数包含额外项，不能直接用算子凸包限制局部导数；此时使用逐点预测包络。
2. 排除一个明确有限候选库，不等于排除任意更大算法库、非凸组合或通用贝叶斯元算法。

如果候选库在实验范围内本来就能逼近所有参考预测，这个实验没有区分能力，应修改测试设计，而不是期待神经模型替我们制造区分。

### 3.5 跨独立任务的因果迁移

只使用读完历史、尚未看到任何目标示例和查询时生成的状态。使用校准集选择层、头、位置或低维子空间；选择完成后冻结，在独立测试任务中移植。

目标任务重新采样系数、标签和查询，检验移植是否使其响应接近供体历史对应的学习规则。供体状态不可能含有受体具体答案。因果证据要求多组新标签、多个新任务上的一致效应，而不是单个答案变动。

必要控制：随机位置/层/头、范数匹配扰动、相同环境不同历史、不同环境历史、无历史/打乱历史，以及完整历史缓存替换。最后一项只相当于换前缀，是阳性控制，不是机制定位的新发现。

线性探针可读出环境不等于环境表示被实际使用。单位置替换失败也不能否定规则表征，信息可能分布在多个位置。显式“历史→摘要→目标”的瓶颈模型只能校准方法；若只有被强制设计的瓶颈可迁移，不能据此声称普通 Transformer 自然形成了该机制。

## 4. 模型、基线、统计与数据控制

采用直接数值嵌入的因果 Transformer，前馈层宽度为隐层的 4 倍。一个 (x,y) 可编码为两个 token，增加任务边界和查询标记。不训练语言词表，不调用闭源模型来支撑内部机制结论。

| 用途 | 层数 × 隐层宽度 | 约参数量 | 初始序列上限 |
|---|---:|---:|---:|
| 可行性校准 | 4 × 128 | 0.8M | 128 |
| 主实验 | 6 × 256 | 4.8M | 256，必要时 512 |
| 可选容量对照 | 8 × 384 | 14.2M | 256–512 |

参数量主要按 12Lh² 估计，实际实现需打印精确总数。容量对照不进入默认全量网格。

主要训练条件为固定环境、有限环境库、连续环境；前者是能力校准/负对照，不与后者简单按分数排名解释。匹配总训练样本数、优化预算、输入长度、噪声和模型容量，并分别检查各自在分布内是否已学好。

必须包含的比较：

| 基线 | 检验的解释 | 信息预算注意事项 |
|---|---|---|
| 仅目标示例 | 历史是否提供额外可用信息 | 相同目标数据 |
| 把跨任务样本错误池化的回归 | 模型是否把不同任务当成同一函数 | 各任务系数应独立 |
| 固定先验的回归/贝叶斯预测 | 是否只是固定学习规则 | 明确其先验 |
| 有限算法库硬选择与软混合 | 是否能由有限候选规则解释 | 同样历史，验证集调参 |
| 经验协方差/似然估计后预测 | 是否仅需简单统计适应 | 同样可见数据 |
| 有限历史层级贝叶斯参考 | 这一信息量下应如何利用历史 | 公开生成模型与先验知识 |
| 已知真实环境的参考 | 估计剩余信息不足的下界 | 有额外信息，单列 |
| 多任务 Transformer | 与最接近的模型范式比较 | 小规模实现，不能冒充完整复现 |

前两周先用一个种子排错，关键结论至少 3 个独立训练种子。验证集决定超参数、干预位置和测量步长；测试集按环境区域和任务随机种子独立划分。多个查询共享任务时，在环境/任务层做配对 bootstrap，避免把相关查询当独立样本。

主要指标为：预测风险及与有限数据参考的差、响应/算子误差、配对前缀对响应的影响、独立任务上的干预迁移误差。反对称性不能单独作为通过标准，因为永远输出 0 也反对称。必须同时检查响应幅度和任务风险。

## 5. 两阶段资源计划

### 阶段 I：RTX 5060 上完成核心结论

标准 RTX 5060 官方规格为 8 GB GDDR7。[11] 本计划以此为保守假设，不使用 5060 Ti 16 GB 的显存配置。

实现起点：BF16 在环境支持时启用，否则先用可用精度；SDPA；microbatch 从 4–16 起步，梯度累积到有效 batch 64；在线生成数据；先测 128/256 token，再决定是否到 512。峰值显存目标不超过约 6 GB，给运行环境留余量。不要从参数内存推断总显存。

混合精度 Adam 的参数、梯度和状态粗略约 16–20 字节/参数，14M 规模这一部分约 0.23–0.28 GB；激活、注意力、工作区和缓存另算，必须实测。这里没有声称任何固定配置一定只用某个总显存数值。

预算上限：**第一轮可行性训练最多 12 GPU 小时；阶段 I 全部训练与评估暂定最多 200 GPU 小时。** 这是主动设置的投入上限，不是已经测得的运行时间。

示例运行矩阵：

- 校准：0.8M，3 种子，各最多 20,000 次优化器更新。
- 主实验：4.8M，3 个训练条件 × 3 种子，各最多 40,000 次更新。
- 合计最多 420,000 次更新；评估与干预预留约 20 GPU 小时。
- 在最初 100 次预热后测量 1,000 次完整更新，时间必须包含梯度累积与数据生成；另计检查点和评估开销。

若完整更新耗时为 t 秒，训练小时数为 420000t/3600。例如 t=0.25、0.75、1.5 时分别约 29、88、175 小时。这些只是换算示例，**不是 RTX 5060 实测或性能预测**。若实测预算不够，先删可选容量和冗余训练条件，保留关键比较的种子与对照；必要时保持 0.8M 为主模型。若关键模型仍未收敛，不能把预算截断造成的失败当成能力不存在。

### 阶段 II：仅在科学证据成立后申请扩展资源

条件式申请一张 24–48 GB GPU，用于一个与核心结论直接相关的扩展，而非重新训练大语言模型。候选包括更长的任务历史、32–100M 数值模型的容量检验，或现成较小语言模型/冻结特征上的迁移验证。具体型号、规模和时间必须由阶段 I 瓶颈决定。

可以加入一个真实数据任务族；如果使用真实输入配人工生成标签，应明确称为半合成数据，不作为完全真实任务证明。与用户 AI for Science 方向的衔接可选择共享结构的低维系统辨识，但只有在核心机制需要这一验证时才纳入，避免另开一个项目。

追加算力不会解决“问题与已有研究重复”或“任务设计无法区分解释”。没有通过创新与机制门槛时，不申请扩规模。

## 6. 执行时间表与停止条件

| 时间 | 主要工作 | 必须交付 | 决策 |
|---|---|---|---|
| 第 1 周 | 精读最接近论文，核对全文/代码；完成数据和参考解；GPU 微基准 | 文献差异表、生成器、解析校验、速度/显存记录 | 若核心识别实验已有直接等价研究，修改问题 |
| 第 2 周 | 0.8M 二维校准、对照与三种子复核 | 学习曲线、配对响应、无泄露检查 | 决定是否进入主实验 |
| 第 3–4 周 | 四维连续角度、有限库与结构偏移 | 至少一项排除简单解释的结果；参考解收敛检查 | 仅有普通先验适应则不进入大范围机制搜寻 |
| 第 5 周 | 校准集确定干预，独立目标上的迁移 | 响应迁移与完整控制，含失败解释 | 判断是否存在可复用的内部状态证据 |
| 第 6–7 周 | 一个结构扩展或针对已发现问题的修复 | 规律在额外设置成立，匹配计算/样本预算 | 不同时扩展多个方向 |
| 第 8 周 | 复核最接近工作、整理复现和稿件论证 | 论文骨架、图表、局限、阶段 II 申请依据 | 投稿准备、补强或停止 |

**第 2 周门槛。** 神经模型在分布内应学到大部分可实现的历史收益。可预先采用：

$$
\eta=\frac{R_{\text{无历史}}-R_{\text{模型}}}{R_{\text{无历史}}-R_{\text{有限历史参考}}}\ge 0.7.
$$

0.7 是项目管理阈值，不是统计定理；仅在参考收益足够大、噪声估计可靠时使用。没有通过时先排查实现、优化和数据构造，并限制调参成本。不要直接将训练不足描述为 OOD 缺陷。

**继续研究门槛。** 至少一个核心比较在 3 个种子、独立任务上稳定，且能够排除事先声明的替代解释。效果大小及置信区间都要报告，不能只依靠显著性。

**追加算力/顶会稿件门槛。** 除受控实验外，至少形成一项有广泛启发的实质结果，例如：明确的训练结构条件决定是否形成可迁移学习响应；响应偏差能在未见环境定量预测失败；或针对这种机制的修复在等计算/样本预算下跨设置有效。正面结果和负面结果都可以，但“没有成功”本身不是贡献。

若仅证明模型能估计一个已知先验，或把现有任务向量方法换到简单回归上，不满足本项目的投稿强度要求。若新方法只是加入普通数据增强，亦不能据此宣称本质创新。

## 7. 已完成的 CPU 校验

本次用 NumPy 运行了每个历史任务数量下 100,000 个随机 episode；种子 20261111，ρ=0.8，观测噪声标准差 0.5，查询真值无额外噪声。只验证解析基线，不涉及神经网络。

| 历史任务数 J | 有限历史贝叶斯 MSE | 硬选正/负两种规则 MSE | 将历史取反、实际目标不变 MSE |
|---:|---:|---:|---:|
| 0 | 1.0026 | 1.0026 | 1.0026 |
| 1 | 0.8407 | 1.0613 | 1.4879 |
| 2 | 0.7333 | 0.8611 | 1.8078 |
| 4 | 0.6107 | 0.6603 | 2.1712 |
| 8 | 0.5223 | 0.5338 | 2.4314 |
| 16 | 0.4896 | 0.4907 | 2.5286 |
| 32 | 0.4868 | 0.4868 | 2.5379 |

已知环境的理论 MSE 为 0.488，模拟约 0.4868；确信错误环境的理论 MSE 为 2.536，模拟约 2.5380。有限采样会有波动，不能将四位小数视为无误差真值。

校验说明：历史数量改变了可获得的信息量，有限历史参考和过早硬选择能产生可区分的行为；错误结构可以显著损害预测。**这说明实验有可测信号，不说明 Transformer 已学会该机制，更不是本项目的新实证发现。** 配对前缀对称性与有限差分实现也通过数值检查。


还完成了四维旋转实验的独立 CPU 校验。固定真实角度 45°，候选库只有 0°、90°、180°、270° 四个已知规则；连续参考采用全圆均匀先验。每个设置 20,000 个 episode，均方误差按每个隐藏坐标平均。闭式贝塞尔结果与 8,192 点数值积分一致。

| 历史任务数 | 连续先验参考 MSE | 四候选规则后验混合 MSE | 在固定标签探针上超出全部候选预测的历史比例 |
|---:|---:|---:|---:|
| 1 | 0.8115 | 0.8291 | 20.5% |
| 4 | 0.6038 | 0.6995 | 74.7% |
| 8 | 0.5342 | 0.6941 | 94.3% |
| 16 | 0.5048 | 0.7172 | 99.7% |

探针为目标可见标签 y=(1,1)/√2，查询隐藏块第一个坐标。四个候选规则的最大预测为 (ρ/q)/√2；连续适应在足够可靠的历史下可超过它。因此这组实验确实存在能够排除该候选库任何凸混合的行为，不依赖猜测神经网络内部在做什么。

这是**设计可区分性的校验**，不是神经模型取得的成绩。连续参考使用更宽的环境先验，其较低风险不能直接解释为同先验下推断算法更优。实验只排除预先声明的四规则库；实际研究应扩到更密候选库，检查所需历史长度和可辨别误差，不能夸大成排除了所有算法选择。

## 8. 与既有工作的关系和稿件主张边界

| 既有方向 | 已有结论或方法 | 本计划必须额外提供什么 |
|---|---|---|
| 合成任务 ICL、梯度下降解释 | 模型可以学习某些算法、行为近似传统解法 | 目标数据受控时学习响应如何被历史改变 |
| In-context algorithm selection | 一个 Transformer 可选择不同基础算法 | 对明确候选库形成可证伪、可超越的检验 |
| Meta-/multi-task ICL | 历史任务可调整先验并改善后续任务 | 不能再把这一现象本身作为创新 |
| 训练—测试任务对齐 | 任务协方差错配影响泛化，多样性不总有益 | 固定权重下，历史引发的规则改变及其可迁移性 |
| Function/task/rule vectors | 内部状态携带任务信息，可进行干预 | 供体尚未见目标时，迁移对新标签的整体学习响应 |
| 自适应核与可解释预测权重 | 输入依赖的核或权重可解释 ICL | 必须说明为何本实验排除了以往不能区分的解释 |

截至本文检索，尚不能声称没有任何文章涵盖上述组合的全部细节；初步核查足以否决前两轮的宽泛创新主张。第 1 周仍应对最接近工作的全文、附录、代码与任务生成器逐项核对。只有确实存在且结果支持的差异才写入论文。

可以争取支持的主张是：“在所研究任务族中，存在/不存在可复用的上下文学习响应；其形成与某种训练结构有关，并能解释特定泛化现象。”不能直接支持：“大语言模型普遍发明新算法”“已经获得通用智能”“更大任务多样性必然更好”。

## 9. 阅读清单

以下按与本计划关系排序，不等同于完整综述。第 1 周优先精读 [7]、[4]、[3]、[8]，再检查其引用和后续工作。

1. Garg et al. (2022), *What Can Transformers Learn In-Context? A Case Study of Simple Function Classes*. [arXiv](https://arxiv.org/abs/2208.01066)
2. Akyurek et al. (ICLR 2023), *What learning algorithm is in-context learning? Investigations with linear models*. [arXiv](https://arxiv.org/abs/2211.15661)
3. Bai et al. (NeurIPS 2023), *Transformers as Statisticians: Provable In-Context Learning with In-Context Algorithm Selection*. [会议页面](https://papers.nips.cc/paper_files/paper/2023/hash/b2e63e36c57e153b9015fece2352a9f9-Abstract-Conference.html)
4. Letey et al. (ICLR 2026), *Pretrain–Test Task Alignment Governs Generalization in In-Context Learning*. [会议页面](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d133e4b815a42d28dd3783b7bb2ae8d6-Abstract-Conference.html)
5. Coda-Forno et al. (NeurIPS 2023), *Meta-in-context learning in large language models*. [会议页面](https://papers.nips.cc/paper_files/paper/2023/hash/cda04d7ea67ea1376bf8c6962d8541e0-Abstract-Conference.html)
6. Ashman et al. (2024), *In-Context In-Context Learning with Transformer Neural Processes*. [PMLR](https://proceedings.mlr.press/v253/ashman24a.html)
7. Zhu, Oermann & Cho (ICML 2026), *Multi-Task Bayesian In-Context Learning*. [PMLR](https://proceedings.mlr.press/v306/zhu26aj.html) · [代码](https://github.com/martianmartina/multi-task-bayesian-icl)
8. Todd et al. (ICLR 2024), *Function Vectors in Large Language Models*. [作者项目页](https://functions.baulab.info/)
9. Hendel, Geva & Globerson (Findings of EMNLP 2023), *In-Context Learning Creates Task Vectors*. [ACL Anthology](https://aclanthology.org/2023.findings-emnlp.624/)
10. Zheng et al. (2024 preprint), *Distributed Rule Vectors is A Key Mechanism in Large Language Models' In-Context Learning*. [arXiv](https://arxiv.org/abs/2406.16007)
11. NVIDIA, *GeForce RTX 5060 Family*, official specifications. [官方规格页](https://www.nvidia.com/en-gb/geforce/graphics-cards/50-series/rtx-5060-family/)
12. Shen et al. (2026 preprint), *Transformers as Adaptive Kernel Learners across Tasks for In-Context Learning*. [arXiv](https://arxiv.org/abs/2610.24441)

## 附录：可复现的 CPU 校验代码

二维校验依赖 Python 与 NumPy；四维校验另需 SciPy。分别保存为 oracle_sanity.py 和 rotation_sanity.py，在同一目录创建 analysis 文件夹后运行。输出 JSON 中的结果应与第 7 节一致；不同库版本可能有极小数值差异。这些代码验证数据构造和解析基线，不训练神经网络。


### oracle_sanity.py

```python
import json
import numpy as np
from pathlib import Path
rng = np.random.default_rng(20261111)
N = 100000
rho = .8
sigma = .5
v = 1 + sigma**2
s = rng.choice(np.array([-1., 1.]), size=N)
w1 = rng.standard_normal(N)
w2 = s*rho*w1 + np.sqrt(1-rho**2)*rng.standard_normal(N)
y = w1 + sigma*rng.standard_normal(N)
rows = []
for J in [0, 1, 2, 4, 8, 16, 32]:
    u = rng.standard_normal((N, J))
    z = rng.standard_normal((N, J))
    hist1 = u + sigma*rng.standard_normal((N, J))
    hist2 = s[:,None]*rho*u + np.sqrt(1-rho**2)*z + sigma*rng.standard_normal((N,J))
    stat = (hist1*hist2).sum(axis=1)
    m = np.tanh(rho*stat/(v*v-rho*rho))
    a = rho/v*m
    pred = a*y
    risk = (pred-w2)**2
    wrong = (-pred-w2)**2
    map_pred = rho/v*np.sign(stat)*y
    rows.append({
        "history_tasks":J,
        "hierarchical_bayes_MSE":float(risk.mean()),
        "SE":float(risk.std(ddof=1)/np.sqrt(N)),
        "hard_two_rule_selector_MSE":float(((map_pred-w2)**2).mean()),
        "flipped_history_MSE":float(wrong.mean()),
        "operator_sign_accuracy":float((np.sign(a)==s).mean()) if J else None
    })
    if J:
        m_counter = np.tanh(rho*(-stat)/(v*v-rho*rho))
        assert np.allclose(m_counter, -m)
        eps=1e-4
        fd=(a*(y+eps)-a*(y-eps))/(2*eps)
        assert np.max(np.abs(fd-a)) < 1e-10
        # Label-distribution-weighted prediction discrepancy equals operator error.
        random_y = np.sqrt(v)*rng.standard_normal(N)
        identity_mc = np.mean(((a-s*rho/v)*random_y)**2)
        identity_exact = v*np.mean((a-s*rho/v)**2)
        if J==8:
            identity={"monte_carlo":float(identity_mc),
                      "conditional_expectation":float(identity_exact)}
known = s*rho/v*y
out={
    "status":"CPU synthetic analytic-baseline validation; no Transformer training and no RTX 5060 timing",
    "seed":20261111,"episodes_per_setting":N,
    "rho":rho,"observation_noise_sd":sigma,
    "target_query_noise_sd":0,
    "target_only_MSE_empirical":float(np.mean(w2*w2)),
    "target_only_MSE_theory":1.,
    "known_environment_oracle_MSE_empirical":float(np.mean((known-w2)**2)),
    "known_environment_oracle_MSE_theory":float(1-rho*rho/v),
    "known_wrong_environment_MSE_empirical":float(np.mean((-known-w2)**2)),
    "known_wrong_environment_MSE_theory":float(1+3*rho*rho/v),
    "operator_risk_identity_check_J8":identity,
    "rows":rows
}
Path("analysis/oracle_sanity.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print(json.dumps(out,indent=2))


```


### rotation_sanity.py

```python
import json
from pathlib import Path
import numpy as np
from scipy.special import i0e, i1e, softmax

rng = np.random.default_rng(20261112)
N = 20000
rho, sigma, phi = .8, .5, np.pi/4
q = 1+sigma*sigma
scale = rho/q
angles = np.arange(4)*np.pi/2
u = rng.normal(size=(N,2))
z = rng.normal(size=(N,2))
c0, s0 = np.cos(phi), np.sin(phi)
v = rho*np.column_stack((c0*u[:,0]+s0*u[:,1],-s0*u[:,0]+c0*u[:,1]))+np.sqrt(1-rho*rho)*z
y = u+sigma*rng.normal(size=(N,2))

def predict(c,s):
    return scale*np.column_stack((c*y[:,0]+s*y[:,1],-s*y[:,0]+c*y[:,1]))

rows=[]
for J in [1,4,8,16]:
    hu = rng.normal(size=(N,J,2))
    hv = rho*np.stack((c0*hu[:,:,0]+s0*hu[:,:,1],-s0*hu[:,:,0]+c0*hu[:,:,1]),axis=2)
    hv += np.sqrt(1-rho*rho)*rng.normal(size=(N,J,2))
    hu += sigma*rng.normal(size=(N,J,2))
    hv += sigma*rng.normal(size=(N,J,2))
    tc = np.sum(hu[:,:,0]*hv[:,:,0]+hu[:,:,1]*hv[:,:,1],axis=1)
    ts = np.sum(hu[:,:,1]*hv[:,:,0]-hu[:,:,0]*hv[:,:,1],axis=1)
    lc,ls=rho*tc/(q*q-rho*rho),rho*ts/(q*q-rho*rho)
    kappa = np.hypot(lc,ls)
    mu=np.arctan2(ls,lc)
    r=i1e(kappa)/i0e(kappa)
    c,s=r*np.cos(mu),r*np.sin(mu)
    weights=softmax(lc[:,None]*np.cos(angles)+ls[:,None]*np.sin(angles),axis=1)
    cb,sb=weights@np.cos(angles),weights@np.sin(angles)
    continuous=predict(c,s)
    bank=predict(cb,sb)
    # Fixed label probe y=(1,1)/sqrt(2), query first hidden coordinate.
    witness=scale*(c+s)/np.sqrt(2)
    bank_max=scale/np.sqrt(2)
    rows.append({'history_tasks':J,
                 'continuous_uniform_prior_reference_MSE':float(np.mean((continuous-v)**2)),
                 'four_angle_bank_posterior_MSE':float(np.mean((bank-v)**2)),
                 'fraction_reference_above_all_bank_predictions_at_probe':float(np.mean(witness>bank_max+1e-10))})
    # Confirm Bessel closed form by independent numerical integration.
    grid=np.linspace(-np.pi,np.pi,8192,endpoint=False)
    wg=softmax(lc[:5,None]*np.cos(grid)+ls[:5,None]*np.sin(grid),axis=1)
    assert np.max(np.abs(wg@np.cos(grid)-c[:5]))<1e-10
    assert np.max(np.abs(wg@np.sin(grid)-s[:5]))<1e-10
out={'status':'CPU reference-only validation; no neural model',
     'episodes':N,'rho':rho,'noise_sd':sigma,'test_angle':float(phi),
     'candidate_angles':angles.tolist(),
     'known_environment_MSE_theory_per_coordinate':1-rho*rho/q,
     'reference_prior':'uniform full circle; known extra modeling assumption',
     'rows':rows}
Path('analysis/rotation_sanity.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))

```
