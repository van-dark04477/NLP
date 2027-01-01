# When Does Integrating Context Help?

**The Role of Cross-Task Communication in In-Context Generalization**

同样看得到全部历史示例，模型是否需要在回答前让这些示例相互读取？我们在中文评论任务中观察到标签约定对预测的影响，再用可控的旋转回归任务，对训练好的 Transformer 做缓存移植和注意力隔离。

[论文图表索引](docs/PAPER_MAP.md) · [复现步骤](REPRODUCE.md) · [数据包和模型](docs/ARTIFACTS.md)

## 核心结果

在同一批未见角度（135° 和 315° 各 ±15°）上，保留查询对所有示例的访问，阻断历史任务相互读取及结束位汇总。逐坐标 MSE 越低越好。

| 训练角度布局 | 原生 | 隔离 | 隔离减原生 | 配对 95% 区间 |
|---|---:|---:|---:|---:|
| Cont-Wide，两个 60° 缺口 | 0.6594 | 0.6319 | −0.0275 | [−0.0304, −0.0246] |
| Cont-Narrow，四个 30° 缺口 | 0.5790 | 0.6234 | +0.0444 | [+0.0421, +0.0466] |

![同一留出窗口的隔离效应与误差分解](docs/layout_contrast.png)

两种布局的方向误差分量平均都下降了。在窄缺口模型上，幅度误差和残差的增量超过了方向收益。两组效应之差为 −0.0719，属于事后比较。区间按 1,024 组历史配对重采样 5,000 次，只反映给定训练种子下的样本不确定性。训练支持的对称性、缺口数量和宽度也同时变化。

## 无需模型的复核

在仓库根目录使用 Python 3.11–3.13，建议独立虚拟环境。下列命令读取已保存的数据，复算 800 行阶段 II 统计量，生成 6 幅矢量图、5 张 LaTeX 表和一份配对对照 CSV。

```bash
python -m pip install -r requirements/analysis.txt
python -B scripts/verify_results.py
python -B scripts/paper_figures/build.py
```

输出位于 `build/paper/`。仅核对固定摘要、配置和分数文件可用 `python -B scripts/verify_results.py --quick`，只需 Python 标准库。完整复算中文分数用 `python -B scripts/recompute.py`。复算阶段 I 需要[独立数据包](docs/ARTIFACTS.md)。

## 代码导航

| 目录 | 内容 | 对应论文 |
|---|---|---|
| [experiments_nlp_bridge](experiments_nlp_bridge/) | 两个 Qwen2.5-1.5B 检查点、中文合成评论、单句与双句、统一标法和明示规则对照 | §2、表 1、附录 C |
| [experiments_phase1](experiments_phase1/) | 任务、网络、训练、四角探针、KV 移植、贝叶斯误差分解与布局对照 | §3–5、图 1–4、表 2–3 |
| [experiments_phase2](experiments_phase2/) | 局部拼接、后半传递、隔离和独立角度复核 | §6、图 5–6、表 4、附录 A–B |
| [scripts](scripts/) | 校验、导出、独立复算和新实验准备 | 表 5 汇集两阶段数据 |

中文实验为研究动机。两种标法都保留相同的文本和目标。统一标法后，384 题总体准确率为 67.97% / 66.41%，其中正向关系子集的 192 题为 80.73% / 81.77%。缓存与掩码干预只在数值模型上做过。

<a id="checkpoints"></a>
## 模型和版本

[复算数据和检查点说明](docs/ARTIFACTS.md)列出下载、哈希校验和恢复命令。阶段 II 的主检验和角度复核使用 `cont`，隔离对照还需要 `alt`。阶段 I 完整评测还需要 `bank`、`fixed`、`mt`。大模型参数与临时缓存均不随源码提交。

课程代码快照为 `course-submission-v1`。原始研究记录、长历史探索和其他模型的筛选实验保留在原提交或研究分支。论文与代码分别交付。
