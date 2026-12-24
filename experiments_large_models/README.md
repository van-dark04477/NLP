# 9B–27B 本地语言模型的中文规则学习实验

目标是筛出能稳定判断两句短评情感关系、执行明示规则的本地模型，再检验它们是否能根据历史示例切换规则。沿用[独立中文材料](../experiments_new_models/data)和逐关淘汰门槛。实验结果将按模型、阶段新增。

见[冻结协议](configs/protocol.md)、[候选与权重校验值](configs/models.json)。五款候选编号依次为 0 Qwen3.5-9B、1 Gemma 4 12B IT、2 Qwen3-14B、3 Gemma 4 26B-A4B IT、4 Qwen3.8-27B。第一关和第二关采用配对分数，不能用单问准确率替代。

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
