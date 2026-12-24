# 新模型中文情感判断与上下文规则学习实验（整轮汇总）

本目录记录全新设计的中文短评准入与上下文规则学习行为实验（冻结权重、单卡 RTX 5060 Laptop 8 GB、WSL2 Ubuntu 24.04）。本轮独立于 `experiments_phase1/`、`experiments_phase2/` 与旧版 Qwen2.5-1.5B 实验 `experiments_nlp_bridge/`，使用全新 8 领域 1,664 条中文短评、全新提示模板与严格逐关淘汰流程，不重跑、不对比也不复用旧实验测试样本。

---

## 整轮结果总览

**整轮结论：全部三名候选模型均在第一关（句对情感关系判断）淘汰，按预注册停止条件终止整轮。** 三名候选均在本地 8 GB 显存上顺利完成全 GPU BF16 推理，**无一例“技术受阻”**，所有候选均跳过第二关（明示规则）与第三关（历史规则归纳）。

| 顺序 | 候选模型（锁定 Revision） | 精度与部署 | 第一关配对（/128） | PP（/32） | NN（/32） | PN（/32） | NP（/32） | 单题（/256） | 平分数 | 第二关 / 第三关 | 判定与停止原因 | 独立报告（远端） |
| -: | - | - | -: | -: | -: | -: | -: | -: | -: | - | - | - |
| 1 | `Qwen/Qwen3-1.7B` (`70d244c`) | 全 GPU BF16（3,309 MiB，关思考） | **78（60.94%）** | 31 | **8** | 26 | **13** | 174（67.97%） | 2 | 跳过 / 跳过 | **淘汰**：总分、NN、NP 均未达标 | [gate1_sentiment.md](https://github.com/van-dark04477/NLP/blob/Qwen-Task/experiments_new_models/reports/Qwen3-1.7B/gate1_sentiment.md)（`d1a1bf0`） |
| 2 | `Qwen/Qwen3.5-2B` (`15852e8`) | 全 GPU BF16（4,384 MiB，关思考） | **51（39.84%）** | 32 | **0** | **11** | **8** | 159（62.11%） | 7 | 跳过 / 跳过 | **淘汰**：总分、NN、PN、NP 均未达标 | [gate1_sentiment.md](https://github.com/van-dark04477/NLP/blob/Qwen-Task/experiments_new_models/reports/Qwen3.5-2B/gate1_sentiment.md)（`f89daed`） |
| 3 | `Qwen/Qwen3-4B-Instruct-2507` (`cdbee75`) | 全 GPU BF16（7,761 MiB，非思考） | **96（75.00%）** | 32 | **1** | 32 | 31 | 193（75.39%） | 0 | 跳过 / 跳过 | **淘汰**：总分与 NN 严重未达标 | [gate1_sentiment.md](https://github.com/van-dark04477/NLP/blob/Qwen-Task/experiments_new_models/reports/Qwen3-4B-Instruct-2507/gate1_sentiment.md)（`2feefcf`） |

> 第一关预注册通过门槛：总配对通过 **≥ 116 / 128（90.63%）**，且正正（PP）、负负（NN）、正负（PN）、负正（NP）四类各自 **≥ 26 / 32（81.25%）**。同一句对在 `A=相同/B=相反` 与 `A=相反/B=相同` 两种映射下均严格答对才记 1 分，平分（`logit_A == logit_B`）按未答对计。

---

## 核心实证发现与机制对比

三个模型在完全相同的 128 对全新中文短评（8 领域均衡）上，共同暴露出**关闭思考的单步前向中“负负（NN）判情感相同”系统性失败**，且随着模型规模与指令能力提升，这一瓶颈呈现清晰的分层演化：

1. **`Qwen3.5-2B`（混合架构，51/128）**：仅在正正（32/32）稳定，一旦出现负面评论即严重受首选项 A 偏置牵引（选 A 比例 70.70%，57/77 失败为单侧错，平均 $|g|=1.23$，平分 7 次），负负通过率为 **0 / 32**。
2. **`Qwen3-1.7B`（常规注意力，78/128）**：边际选项分布已平衡（选 A 48.83%，判相同 48.44%），但在单步前向中将“是否相同”明显与“评论 2（末尾）是否为正面”混淆——正正 31/32、正负 26/32，而负正仅 13/32（12 对双侧误判“相同”）、负负仅 8/32（17 对双侧误判“相反”）。
3. **`Qwen3-4B-Instruct-2507`（更强非思考指令模型，96/128）**：彻底消除了选项偏置（选 A 50.39%，0 次平分）和句位不对称，在 **PP（32/32）、PN（32/32）、NP（31/32）合计取得 95 / 96（98.96%）**；但在 **NN（负负）上仍以约 20–30 logit 的极高置信度将 30 / 32 对双侧稳定误判为“情感相反”**（判“相同”总比例仅 26.95%，实际等效于“双正面判相同、含负面判相反”的 AND 捷径，而非同异关系 XNOR）。

**结论边界**：上述结论仅适用于本轮所测的三个冻结权重模型、原生非思考对话模板、单步 A/B 下一词元评分接口及本轮全新中文短评材料，不外推至开启思考链（CoT / thinking mode）、更大规模模型或其他语义关系任务。在基础情感同异判断（尤其负负判相同）尚未过关之前，直接开展多任务历史规则归纳或 KV 缓存因果移植会把底层异或（XNOR）语义判断失败与上下文规则学习混淆，本轮按预注册规则提前止损是合理且必要的。

---

## 目录结构与可复核材料

```text
experiments_new_models/
├── README.md                                  # 本文件：整轮汇总、报告链接与复现指南
├── requirements.txt                           # WSL2 Python 3.12 推理与分析依赖版本
├── .gitattributes                             # 强制 LF 换行保证跨平台 SHA-256 一致
├── configs/
│   ├── protocol.md                            # 首次正式评分前冻结的完整实验协议
│   ├── freeze.json                            # 语料、切分、题目与设计脚本的 SHA-256 清单
│   ├── Qwen3-1.7B_model.json                  # 候选 1 锁定 revision、模板与文件哈希
│   ├── Qwen3.5-2B_model.json                  # 候选 2 锁定 revision、模板与文件哈希
│   └── Qwen3-4B-Instruct-2507_model.json      # 候选 3 锁定 revision、模板与文件哈希
├── data/
│   ├── reviews_corpus.json                    # 全新 8 领域 1,664 条中文短评（每域 104 正 + 104 负）
│   ├── dev_pairs.json / dev.jsonl             # 独立 32 对开发集（208 问）
│   ├── gate1_pairs.json / gate1.jsonl         # 独立 128 对第一关测试集（256 问）
│   ├── gate2_pairs.json / gate2.jsonl         # 独立 128 对第二关测试集（512 问，本轮未触达）
│   └── stage3_groups.json / stage3.jsonl      # 独立 64 材料组第三关测试集（6,272 问，本轮未触达）
├── src/
│   ├── design.py                              # 确定性不交切分与提示构建脚本
│   ├── download.py                            # 按锁定 revision 下载权重并校验文件哈希
│   ├── scoring.py                             # BF16 推理、单 token/截断/单题批量一致性校验引擎
│   └── analyze.py                             # 独立离线复算与统计检验脚本（含平分按错计与 10,000 次 bootstrap）
├── results/<模型>/
│   ├── dev.jsonl / dev_run.json / dev_analysis.json
│   └── gate1.jsonl / gate1_run.json / gate1_analysis.json
└── reports/<模型>/
    └── gate1_sentiment.md                     # 各候选独立中文实验报告
```

---

## 离线复算验证

无需 GPU 或模型权重，只需 Python 3.10+ 与 `numpy`（参见 `requirements.txt`），在仓库根目录运行以下命令即可逐一复核三名候选模型第一关的所有数字、失败样例与淘汰判定（同时自动校验 `freeze.json` 中冻结数据文件的 SHA-256）：

```bash
python -B experiments_new_models/src/analyze.py --model Qwen3-1.7B --stage gate1
python -B experiments_new_models/src/analyze.py --model Qwen3.5-2B --stage gate1
python -B experiments_new_models/src/analyze.py --model Qwen3-4B-Instruct-2507 --stage gate1
```

如需从零复跑 GPU 推理，先用 `src/download.py` 将锁定版本权重下载到仓库外目录（默认 `~/.icl-runtime/models/`），再按序运行 `src/scoring.py --model <模型> --stage dev` 与 `--stage gate1`。
