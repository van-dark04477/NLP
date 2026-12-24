# 阶段 II 复现指南

所有命令从仓库根目录执行。校验和重新作图只读取本目录的统计量，默认不需要模型。训练数据由第一阶段的高斯任务定义给出，本阶段没有重新训练。主实验和探索性复验在不同的随机流上进行。

## 1. 无权重复核

用 Python 3.9 及以上版本和 NumPy。已在本机 Python 3.13.9、NumPy 2.3.5 环境检查。安装 Matplotlib 和一种中文字体后可选重画图形。作图脚本会检测微软雅黑、Noto Sans CJK SC、思源黑体、苹方或文泉驿正黑。

```bash
python experiments_phase2/analyze.py --check
python experiments_phase2/analyze_isolation.py --check
python experiments_phase2/figures.py
```

两条分析命令先比对统计方案、数据表摘要和组号，再重算点估计与重采样区间，和仓库中 `summary.csv` 逐格核对。去掉 `--check` 会重写对应汇总表。若只校验数值，可以跳过作图命令。

第三项为另取样本的角度复核，计算细节见[隔离实验说明](ISOLATION.md)。

```bash
python experiments_phase2/direction.py --check
```

### 表格怎样读

| 文件 | 内容 |
|---|---|
| [主实验汇总](results/summary.csv) | 训练分布内（cont）和留出角度（ood）分列。六项主检验给出家族校正区间和通过标记，其他行保留逐项区间 |
| [配对旋转汇总](results/isolation/summary.csv) | 模型族、窗口和指标。difference 为旋转后减旋转前，cont_minus_alt 为两个模型族的窗口差之差 |
| [主实验记录](results/run.json) · [隔离实验记录](results/isolation/run.json) | 硬件、软件版本、权重和代码摘要、分组耗时及最大自检误差 |
| [角度汇总](results/direction/summary.csv) · [角度运行清单](results/direction/run.json) | 原生、完全隔离与二者差值，按窗口和探针半径分别记录 |
| 三个结果目录的 `*.csv.gz` | 按模型和分布存放压缩表，每行一个独立历史组。用 gzip 直接解压即可读取 CSV |

每次重采样都让同组的全部目标、干预条件以及三个模型一起移动。旋转复验把两个窗口及两种训练布局放在同一组里。表中 seed137、seed419、seed827 为各模型的估计，合并值先对等权分子、分母求均值再相除。合并值不一定等于三项比值的均值。

**主实验字段。** 以 `local.interaction` 为例，对每组的 8 个目标和 2 个坐标求均值。先从预测中扣掉该缓存对零输入的响应。原生变化记作 T，干预变化记作 X。

| 字段 | 单组计算 |
|---|---|
| `native.interaction.power` | T² 的均值 |
| `local.interaction.dot` | X 与 T 逐项乘积的均值 |
| `local.interaction.err` | (X−T)² 的均值 |
| `local.interaction.bayes_err` | 将 T 换成训练先验有限历史贝叶斯响应变化时的误差 |
| `risk.local` | 原始预测与独立目标真值的均方误差，保留截距 |
| `parent.a1`、`parent.b`、`parent.bad_a` | A 与正交混合、同角度独立重采样、破坏配对三种历史的响应均方距离 |

`first`、`last` 分别平均两条平行边，`interaction` 是四格差分。分数 `skill` 为 1 减总误差与总能量之比，`slope` 为总内积与总能量之比。每条路径的精确定义见 [主实验方案](PROTOCOL.md)。`other` 与 `local` 都只替换第 1 层，前者的深层背景来自独立抽取的训练角度。主实验文件中的 `body`、`end` 是移植位置。

**补充实验字段。** 这里的 `body` 和 `end` 指历史阶段唯一允许的跨任务注意力通道。完全隔离为 `private`。每个条件记录积分风险、方向项、幅度项、截距与非线性合项，以及另抽 32 个目标输入计算的条件风险 `mc`。相对原生路径的差值记作 `delta_*`。`retain` 是 (1−干预 MSE)/(1−原生 MSE)，基准为理论零预测风险 1。原生比干预风险高时，此值可超过 1。

## 2. 代码级自检

需要 NumPy、SciPy 和 PyTorch。测试在 CPU 上生成未训练的小模型，无需下载权重。

```bash
python experiments_phase2/test_paths.py
```

测试覆盖正交不变量、四格统计量可加性、旋转方向及贝叶斯参照、干预槽位、隔离后每个任务的位置独立性、缓存和直接前向的一致性、目标间隔离以及统计量的已知极限。

## 3. 从冻结模型重跑

本机推理环境为 Python 3.9.13、PyTorch 2.8.0.dev20250318+cu128、NumPy 1.23.5 和 SciPy 1.9.3。模型脚本自动定位 [第一阶段源码](../experiments_phase1/src/)。请使用项目自有可信权重，加载前会校验文件摘要。

按[仓库首页的下载与恢复步骤](../README.md#checkpoints)从 GitHub Releases 获取 `last.pt`。主实验和角度复核需要 `phase1-cont.zip`，历史隔离实验还需 `phase1-alt.zip`。检查点恢复在 `experiments_phase1/artifacts/<模型族>-<种子>-B/last.pt`。权重摘要见[主实验配置](protocol.json)和[第一阶段清单](../experiments_phase1/analysis/phase1_final_manifest.json)。只复核逐组统计和小模型测试时无需下载权重。

下列命令把复跑结果放在本地忽略目录 `work`，以保留已提交的数据。仅有 CPU 时可为推理脚本指定 `--device cpu`。

```bash
python experiments_phase2/run.py --stage pilot
python experiments_phase2/run.py --stage test --output experiments_phase2/work/main
python experiments_phase2/analyze.py --folder experiments_phase2/work/main
python experiments_phase2/isolation.py --stage pilot
python experiments_phase2/isolation.py --stage test --output experiments_phase2/work/paired
python experiments_phase2/analyze_isolation.py --folder experiments_phase2/work/paired
python experiments_phase2/direction.py --collect --folder experiments_phase2/work/direction
```

在本机 Windows 工作区，也可先保存仓库根路径，再载入已有运行环境。

```powershell
$root = (Get-Location).Path
. .\experiments_phase1\env.ps1
Set-Location -LiteralPath $root
& $gpu experiments_phase2/test_paths.py
& $cpu experiments_phase2/analyze.py --check
& $cpu experiments_phase2/analyze_isolation.py --check
& $cpu experiments_phase2/direction.py --check
```

默认每批 32 组，随机数由阶段、分布和批次起点共同确定。改变批大小会改变样本。不要把 pilot 输出合并进正式分析。各组存储的是指标所需的均值与内积，足以复算本次统计量，不含逐 token 缓存或全部逐目标预测。
