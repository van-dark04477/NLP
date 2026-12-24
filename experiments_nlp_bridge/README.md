# Qwen2.5-1.5B ｜ 中文评论中的规则切换与历史示例

本目录使用冻结的 Base 和 Instruct 权重。可以直接用逐题分数离线复算，无需下载权重。下文用 5A 指原版规则切换任务，用 5B 指本分支的纯历史示例实验。冻结方案中后者沿用“5A 补充”的名称。原研究计划中的 KV Cache 移植尚未实施。

## 实验 5A　甲乙评论与规则切换

[中文结果与判断](reports/05A_结果分析.md) · [主结果图](reports/overview.pdf) · [按正确操作拆分](reports/behavior.pdf) · [预先确定的实验方案](configs/protocol.md) · [补充检查说明](configs/supplement.md)

## 实验 5B　只给历史示例

[实验结果与示例](reports/05B_history.md) · [折线图](reports/history_figures/5B_lines.pdf) · [折线图数据](reports/history_figures/5B_lines.csv) · [推理前方案](configs/history_protocol.md) · [逐题输入](data/history.jsonl) · [汇总](results/history/analysis.json)

单句分类中，给 10 条已标注示例、不加规则说明时，Base 和 Instruct 分别答对 310 和 318 题，各有 320 题。固定字母序列、交换评论时，Base 在 160 对测试中有 150 对能按两套相反的映射分别答对。

[Base 扰动补测](reports/history_figures/base_history_notes.md)包含 4,800 条新增输入，分别固定历史字母或固定评论，比较不同历史长度及扰动比例。[合并图](reports/history_figures/base_history_controls.png) · [三张矢量图](reports/history_figures/base_history_all.pdf) · [逐点统计](reports/history_figures/base_history.csv) · [输入](data/base_sweep.jsonl) · [输出](results/history/base_sweep.jsonl)

### 分组堆叠图

[主图](reports/history.pdf) · [六张图的矢量 PDF](reports/history_figures.pdf) · [作图数据](reports/history_figures/values.csv)

实验图沿用 Phase I 分组堆叠图的设置，见 [样式模块](src/figure_style.py) 和 [绘图脚本](src/history_plot.py)。单图在 `reports/history_figures/` 中，提供 PNG、PDF 和 SVG。每个图中的色块表示对总正确率的贡献。CSV 每个色块一行，同一根柱的总值与区间重复记录，只对 `contribution_pp` 求和。绘图输入文件哈希和软件版本见 [manifest.json](reports/history_figures/manifest.json)。

### 数据与复现

单句任务使用原实验留出的 80 条评论做测试。历史依次保留末尾的 0、1、5、10、20 条。双句任务保留原题并删去整段说明，比较 0、1、5、10 对，另在相同环境重跑原版五对。推理输出按 id 连接，`top` 为全词表中分数最高的首个 token，`ab_mass` 为字母 A 和 B 的概率之和。新增材料在 `data/history_extra.json` 和 `src/history_pairs.py` 中。区间数组依次给出点估计及下、上界。

另外两项探索性分析包括[统一历史标法](configs/history_alignment.md)与 Instruct 对话版的实际续写。前者保留原五对题的评论和目标，成对切换历史标签。后者对单句 1、5、10、20 条及双句 5、10 对各题最多贪心生成 40 个 token，回复见 `results/history/chat_replies.jsonl`。

从本目录用 Python 3.12 复核材料和成绩。依赖见 [requirements-analysis.txt](requirements-analysis.txt)。前两条只需标准库，分析使用 NumPy。图中使用 Matplotlib 自带的 DejaVu Sans，可直接用保存好的结果重画。

```sh
python -B src/history_design.py
python -B src/history_audit.py
python -B src/history_analysis.py
python -B src/history_alignment_analysis.py
python -B src/history_chat.py
python -B src/history_plot.py
python -B src/history_control_lines.py
python -B src/base_history_plot.py
python -B src/history_view.py history.html
```

要重新推理，在下文说明的 GPU 环境中使用相同的两个检查点。运行会写入 `results/history/`，如要保留原始结果，请在副本运行。若需重新计算所有分数，请使用没有 `scores` 缓存的模型父目录。运行完成后再次执行上方分析和绘图脚本。

```sh
python -B src/history_run.py --models ../../.icl-runtime/models --batch 24
python -B src/history_alignment.py --models ../../.icl-runtime/models --batch 16
python -B src/history_chat.py --models ../../.icl-runtime/models --batch 24
python -B src/base_history_sweep.py --models ../../.icl-runtime/models --batch 24
```

## 5A 文件说明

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
