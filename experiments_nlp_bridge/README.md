# 实验 5A ｜ 从中文评论学习标签规则

[中文结果与判断](reports/05A_结果分析.md) · [主结果图](reports/overview.pdf) · [按正确操作拆分](reports/behavior.pdf) · [预先确定的实验方案](configs/protocol.md) · [补充检查说明](configs/supplement.md)

本目录独立于 `experiments_phase1`。两个模型均为冻结权重的真实推理。原始文本和逐题分数均已保存，可以在没有 GPU 或模型权重的机器上复算分析。未实施 5B。

## 文件说明

| 文件 | 用途 |
|---|---|
| `data/reviews.json`、`groups.json` | 合成评论及分组。语义极性来自构造时的标注，无独立人工复标 |
| `data/eval.jsonl`、`configs/freeze.json` | 两个主模型共用的逐题提示、设计和文件哈希。数值正一表示 A、情感相同或正向规则，负一表示 B、情感相反或反向规则，按字段区分 |
| `configs/*_model.json` | 官方文件版本、大小与 SHA-256 |
| `results/base.jsonl`、`instruct.jsonl`、`instruct_chat.jsonl` | 按 id 与主数据连接。g 为 A 减 B 的末位 logit 差。prompt_sha256 指原始文本，聊天模板编码另见运行元数据 |
| `results/*_run.json` | 版本、哈希、主推理计时及数值抽查。聊天模板是补充条件 |
| `results/analysis.json`、`group_metrics.csv` | 主结果与分组指标。JSON 的 meta 字段含每个估计量的定义，三个数依次为均值、下界、上界 |
| `results/diagnostics.json`、`audit.json`、`behavior.json` | 补充模板、选项顺序、逐题核对、分组描述、保留或改变标签等分析 |
| `results/letter_effect.json` | 事后探索，固定最后一对，比较只改一枚历史标签时模型跟随表面字母关系或语义规则的程度 |
| `results/decomposition.json` | 事后分解，程序基于单句或句对模型预测完成后续比较、投票和标签映射 |
| `data/supplement.jsonl`、`results/*_supplement.jsonl`、`results/supplement.json` | 三个额外能力检查的提示、分数及分层汇总 |

## 离线复算

在本目录使用 Python 3.12。分析环境的直接依赖见 [requirements-analysis.txt](requirements-analysis.txt)。主统计只需要 NumPy。绘图需要 matplotlib 和中文字体，支持微软雅黑、思源黑体等。

```sh
python -m pip install -r requirements-analysis.txt
python -B src/analyze.py results
python -B src/diagnostics.py
python -B src/audit.py
python -B src/supplement.py
python -B src/plot.py
python -B src/behavior.py
python -B src/letter_effect.py
python -B src/decompose.py
```

`analyze.py` 对所有主任务做配对完整性校验，`diagnostics.py` 检查原始数据、预测哈希、提示对应关系和相同输入的一致性。`audit.py` 再从实际可见文本、情感标注和字母还原每一票。置信区间按固定目标领域从材料组分层重采样。原始模板的两个检查点共用一次抽样。新分析会覆盖派生的表和图，不改变逐样本模型输出。

## 重新推理

若需保留本次结果，在本目录的副本中执行。先用 Python 3.12 下载权重。下载器使用公开仓库的固定提交并检查哈希，在仓库外保存模型。

```sh
python -B src/download.py ../../.icl-runtime/models --refs 8faed761d45a263340a0528343f099c05c9a4323 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
```

使用支持 BF16 的 NVIDIA GPU。本次推理为 WSL2 Ubuntu、Python 3.10.22、CUDA 12.8、PyTorch 2.7.1 和 Transformers 4.57.3。可在新的隔离环境中运行下列命令。下载和安装完成后，模型加载不再联网。

```sh
python -m pip install torch==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-inference.txt
python -B src/run.py --models ../../.icl-runtime/models --key base instruct instruct_chat --batch 24
python -B src/supplement.py --models ../../.icl-runtime/models
```

主脚本按原始提示去重，对不同长度的输入按长度排序，右侧填充，直接提取最后一个有效位置。中间结果存于模型目录同级的 `scores`，自动匹配数据、模型版本、编码、代码、批量大小和 PyTorch 版本。若需完全重新计算，请使用新的运行目录和模型目录。不同硬件和软件可能导致少量临界判断不同。结束后按上文离线复算。

已有冻结输入可直接用于推理，无需重建。若要复核构造，可在副本中以 Python 3.12 运行 `python -B src/design.py`。跨系统时组文件的换行符和清单的路径分隔符可能改变。请核对逐题数据 `eval.jsonl` 的 SHA-256 保持为 `a8e449b5ae98b83d5fbdc37a7deb099d2cfe773c0c6b2a9c8410080b5aef7b18`。
