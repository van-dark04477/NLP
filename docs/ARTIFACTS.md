# 数据包、模型与版本

## 统计复核

仓库包含阶段 I 的分析摘要、阶段 II 的逐组压缩统计和中文任务输入与逐题分数。普通复核与论文图表导出均可离线执行。运行步骤见[复现指南](../REPRODUCE.md)。

## 阶段 I 分片

[课程版本附件](https://github.com/van-dark04477/NLP/releases/tag/course-submission-v1)中的 `phase1-analysis-v1.zip` 包含 1,190 个 NPZ 文件。原路径保留，包含 E2 的 390 份、E3 及校准的 135 份、E4 的 240 份、布局对照的 65 份和五个四维模型族的 360 份训练轨迹。文件清单与逐文件哈希位于 [phase1-analysis.json](phase1-analysis.json)。

| 文件名 | 大小（字节） | SHA-256 |
|---|---:|---|
| `phase1-analysis-v1.zip` | 97,199,193 | `ee427675c40c2ed0a2079f18fe3524d633f577078f169a6b0b18a78a7c800b9c` |

使用浏览器下载到 `downloads/`，或在已配置当前仓库的 Git 检出目录中使用 GitHub CLI。

```bash
gh release download course-submission-v1 --pattern phase1-analysis-v1.zip --dir downloads
python -B scripts/restore.py --check-only downloads/phase1-analysis-v1.zip
python -B scripts/recompute.py --analysis downloads/phase1-analysis-v1.zip
```

## 冻结权重

[阶段 I 检查点](https://github.com/van-dark04477/NLP/releases/tag/phase1-checkpoints-v1)以模型族分为六个包。每包 3 个 `last.pt`，种子 137、419、827。保留原优化器和随机状态。仅使用已知来源且通过哈希校验的权重。

| 任务 | 下载项 |
|---|---|
| 数值前向抽查、阶段 II 主实验和独立角度复核 | `phase1-cont.zip` |
| 阶段 II 共享窗口隔离 | 另加 `phase1-alt.zip` |
| 阶段 I 四维模型全套 | 上述两包以及 `phase1-bank.zip`、`phase1-fixed.zip`、`phase1-mt.zip` |
| 早期二维校准的末步模型 | `phase1-two.zip`，不参与论文主检验 |

```bash
gh release download phase1-checkpoints-v1 --pattern phase1-cont.zip --pattern phase1-alt.zip --dir downloads
python -B scripts/restore.py downloads/phase1-cont.zip downloads/phase1-alt.zip
```

脚本先对照 [ZIP 哈希](checkpoints.sha256)和[18 份检查点清单](../experiments_phase1/analysis/phase1_final_manifest.json)，再写到 `experiments_phase1/artifacts/<family>-<seed>-B/last.pt`。不替换已有的不同内容。若为独立推理准备环境，请改用[第 4 节](../REPRODUCE.md)的 `--dest` 方式，避免已有预测触发续跑。

## 中文模型

两个固定版本由 [Base 清单](../experiments_nlp_bridge/configs/base_model.json) 和 [Instruct 清单](../experiments_nlp_bridge/configs/instruct_model.json)指定。原始运行记录包括模型修订、输入 SHA-256、分数字节哈希、提示数量和推理环境。仓库不包含第三方模型参数。重新下载和推理见[复现指南](../REPRODUCE.md)。

## 来源与范围

数值实验来自 `main@6665ab8`，中文模块来自 `Qwen-Task@efcad0f`。课程版本保留与论文相关的数据、必要校准与原始统计协议。数据分片来自冻结实验的本地输出，校验标准是能够重建报告的数值字段。其他探索性模型、单种子长历史扩展和课程筹备文档仍可在原研究历史中查看。
