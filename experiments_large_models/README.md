# 9B–27B 本地语言模型的中文规则学习实验

**五款模型均完成本地测试，三款通过情感判断，没有模型同时通过两关。** 按要求在第二关结束后暂停。第三关未运行，尚无从历史示例归纳或切换规则的实验结果。

本轮用 [冻结协议](configs/protocol.md) 和[同一套中文短评](../experiments_new_models/data)，共完成 1,280 问情感判断和 1,536 问明示规则测试。表中分数以句对为单位。点击分数可打开各阶段的独立报告。

## 两关结果

| 编号 | 本地模型 | 第一关 /128 | 双负面 /32 | 第二关首标签 A /128 | 第二关首标签 B /128 | 判定 |
|---:|---|---:|---:|---:|---:|---|
| 0 | Qwen3.5-9B | [105](reports/Qwen3.5-9B/gate1.md) | 28 | 跳过 | 跳过 | 第一关淘汰 |
| 1 | Gemma 4 12B IT | [127](reports/gemma-4-12B-it/gate1.md) | 31 | [13](reports/gemma-4-12B-it/gate2.md) | [37](reports/gemma-4-12B-it/gate2.md) | 第二关淘汰 |
| 2 | Qwen3-14B | [116](reports/Qwen3-14B/gate1.md) | 20 | 跳过 | 跳过 | 第一关淘汰 |
| 3 | Gemma 4 26B-A4B IT | [126](reports/gemma-4-26B-A4B-it/gate1.md) | 30 | [76](reports/gemma-4-26B-A4B-it/gate2.md) | [61](reports/gemma-4-26B-A4B-it/gate2.md) | 第二关淘汰 |
| 4 | Qwen3.8-27B | [126](reports/Qwen3.8-27B/gate1.md) | 32 | [11](reports/Qwen3.8-27B/gate2.md) | [53](reports/Qwen3.8-27B/gate2.md) | 第二关淘汰 |

两种选项映射或两条相反规则都答对才算一对通过。每关要求总分至少 116/128，且正正、负负、正负、负正每组均至少 26/32。第二关对首标签 A、B 分别验收。

Qwen3.5-9B 在先正后负的 32 对中只有 16 对通过，另外 16 对在交换选项后仍连续选 A。Qwen3-14B 达到了总分门槛，但双负面仅 20/32。两款 Gemma 的第一关错误全部出在双负面，Qwen3.8-27B 在这一组全对。

## 第二关的错误集中在哪里

正向规则要求情感相同就沿用标签、情感相反就翻转标签。反向规则对调这两种操作。下表依照规则方向和所需操作分别统计同一批 512 问，均为单问答对数。

| 模型 | 正向 /256 | 反向 /256 | 沿用 /256 | 翻转 /256 | 反向规则且情感相反时沿用 /128 |
|---|---:|---:|---:|---:|---:|
| Gemma 4 12B IT | 232 | 72 | 108 | 196 | 1 |
| Gemma 4 26B-A4B IT | 221 | 167 | 138 | 250 | 42 |
| Qwen3.8-27B | 222 | 96 | 96 | 222 | 0 |

三款模型在第二关都更容易翻转标签。差异在情感相反的题上尤其明显。对同一批异情感句对，按正向规则要求翻转时，Gemma 12B、Gemma 26B、Qwen3.8-27B 分别答对 125、125、126 问。改为反向规则要求沿用时，分别只答对 1、42、0 问，每种条件均有 128 问。

第一关与第二关使用互不重合的材料。第一关高分不能证明模型在每一道规则题上都已正确识别情感。上述差异描述的是固定题面、非思考、单词元选择条件下的行为，无法单独确定失败原因。

## 本机成本与复现范围

RTX 5060 Laptop 8 GB，Core Ultra 7 255HX，32 GB 内存。使用 [4 位量化权重](configs/models.json)、原生非思考模板和 llama.cpp b13694。五款模型的参数规模、训练方式和量化格式同时变化，分数差不能直接归因于参数量。

| 模型 | 第一关前向秒数 | 第二关前向秒数 | 整卡峰值 MiB | 进程工作集峰值 MiB |
|---|---:|---:|---:|---:|
| Qwen3.5-9B | 13.9 | 跳过 | 6288 | 5610 |
| Gemma 4 12B IT | 20.4 | 62.6 | 8014 | 7694 |
| Qwen3-14B | 57.3 | 跳过 | 7934 | 8870 |
| Gemma 4 26B-A4B IT | 146.4 | 338.8 | 7614 | 14565 |
| Qwen3.8-27B | 239.7 | 536.8 | 7828 | 15843 |

正式逐题前向合计 23.6 分钟，不含下载、装载、开发集校验和报告生成。峰值统计取各模型正式运行的最高采样值。整卡占用含桌面进程，工作集含文件映射。9B 与 12B 的全部计算层均可放入显卡，另外三款采用 CPU 与 GPU 分层运行。

Qwen3.8-27B 的开发集混批抽查有 1/6 道判定与单条不同。按正式方式逐条独立计分，变换题序后重复三次，6 道题的分数差均保持不变。见[重复检查](results/Qwen3.8-27B/dev_repeat.json)。

## 复核已发表结果

从仓库根目录运行。离线复核只依赖 Python 3.13 与 NumPy 2.3.5。以下以 0 号模型第一关为例，替换编号和阶段名即可。程序同时检查冻结文件、材料编号、标签、题面哈希、序列长度上限、原始分数、统计量和报告正文。

```powershell
python experiments_large_models/src/test_protocol.py -v
python experiments_large_models/src/verify.py 0 gate1 --check
```

## 本机推理复现

使用 Windows x64、支持 CUDA 13 的 NVIDIA 显卡和 llama.cpp b13694。示例在无既有结果的新工作目录运行。已发表结果有防覆盖检查，复现时保留原始仓库，在独立副本中只复制代码、协议和上轮数据。权重、运行库和官方分词器默认放在被 Git 忽略的 `tmp/lm-large`。

```powershell
uv venv --python 3.13 tmp/lm-large/.venv
$py = 'tmp/lm-large/.venv/Scripts/python.exe'
uv pip install --python $py -r experiments_large_models/requirements.txt
& $py experiments_large_models/src/fetch.py 0
& $py experiments_large_models/src/score.py 0 check
& $py experiments_large_models/src/score.py 0 dev --layers 999
& $py experiments_large_models/src/score.py 0 gate1
& $py experiments_large_models/src/verify.py 0 gate1
& $py experiments_large_models/src/verify.py 0 gate1 --check
```

用各模型 `results/<模型>/lock.json` 中的 GPU 层数、微批量、线程数和序列数复现其部署。开发检查通过后禁止改配置。正式阶段按 `gate1`、`gate2`、`stage3` 顺序，仅在前置阶段全部达标时继续。每问独立前向，整卡显存与进程工作集约每 200 毫秒取样一次。前向时间不含权重装载、分词或报告生成。首次下载方式可改变，文件校验值须一致。
