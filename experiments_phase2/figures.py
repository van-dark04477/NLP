"""Regenerate the two paper figures from summary CSVs. No models or GPU required."""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE/'figures'
INK = '#152F43'
MUTED = '#4D6374'
GRID = '#DDE5EC'
BLUE = '#14668C'
ORANGE = '#BD531F'


def configure():
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((s for s in ('Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC',
                             'PingFang SC', 'WenQuanYi Zen Hei') if s in available), None)
    if not font:
        sys.exit('Please install a Chinese font such as Noto Sans CJK SC for plots.')
    plt.rcParams.update({'font.family': font, 'font.size': 12, 'axes.unicode_minus': False,
                         'text.color': INK, 'axes.labelcolor': MUTED,
                         'xtick.color': MUTED, 'ytick.color': INK,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.spines.bottom': False,
                         'xtick.major.size': 0, 'ytick.major.size': 0,
                         'savefig.facecolor': 'white', 'figure.facecolor': 'white'})


def read(path, keys):
    with path.open(encoding='utf-8') as f:
        return {tuple(row[k] for k in keys): np.array([float(row[k])
                for k in ('estimate', 'low95', 'high95')]) for row in csv.DictReader(f)}


def layout(title, note, legend):
    fig = plt.figure(figsize=(14.4, 6.25))
    fig.text(.035, .917, title, size=21, weight='bold', va='center')
    fig.text(.036, .838, note, size=11.7, color=MUTED)
    handles = [Line2D([], [], color=c, marker=m, linestyle='none', markersize=8,
                      label=label) for (c, m), label in zip(((BLUE, 'o'), (ORANGE, 'D')), legend)]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.976, .958), ncol=2,
               columnspacing=1.3, frameon=False, handletextpad=.35, borderaxespad=0)
    return fig


def forest(ax, ticks, limit, rows, values, title, display='.3f'):
    ax.set_xlim(*limit)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f' if ticks[1]-ticks[0] < .09 else '%.1f'))
    ax.set_yticks(np.arange(len(rows)), labels=rows)
    ax.set_ylim(len(rows)-.46, -.6)
    ax.tick_params(axis='x', labelsize=10.5, pad=7)
    ax.tick_params(axis='y', pad=10)
    ax.xaxis.grid(color=GRID, lw=.75)
    if limit[0] < 0:
        ax.axvline(0, color='#899AA9', linewidth=1.15, zorder=1)
    ax.text(0, 1.075, title, transform=ax.transAxes, size=14.5, weight='bold')
    for i in range(len(rows)-1):
        ax.axhline(i+.5, color='#EDF1F4', lw=.8)
    for j, (color, marker) in enumerate(((BLUE, 'o'), (ORANGE, 'D'))):
        for i in range(len(rows)):
            v, lo, hi = values[j][i]
            y = i + (j-.5)*.34
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle='round', zorder=2)
            ax.plot(v, y, marker=marker, color=color, ms=6.2, zorder=3)
            label = format(v, display)
            ax.annotate(label, (max(hi, v), y), xytext=(7, 0), va='center',
                        textcoords='offset points', color=color, size=10.5)


def save(fig, name, foot):
    fig.text(.036, .046, foot, color=MUTED, size=11)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/(name+'.png'), dpi=170)
    plt.close(fig)


def recombination():
    data = read(HERE/'results/summary.csv', ['domain', 'metric'])
    def get(keys):
        return [[data[w, k] for k in keys] for w in ('cont', 'ood')]
    fig = layout('局部证据可以组合，后半段也能传递早期信息',
                 '固定深层缓存，单独改变第 1 层的局部证据。传递实验则只更换输入未变的后半段深层缓存。',
                 ['训练分布内', '留出角度'])
    forest(fig.add_axes([.157, .177, .327, .51]), [-.4, -.2, 0, .2, .4, .6], (-.48, .82),
           ['前半变化', '后半变化', '两半交互', '错配后的交互'],
           get(['local.first.skill', 'local.last.skill', 'local.interaction.skill',
                'broken.interaction.skill']), 'A   局部重组的拟合分数')
    forest(fig.add_axes([.633, .177, .335, .51]), [0, .1, .2, .3, .4], (-.065, .45),
           ['后半段含结束位', '仅后半任务', '仅结束位', '错配前半任务'],
           get(['relay.first.slope', 'body.first.slope', 'end.first.slope',
                'relay_broken.first.slope']), 'B   沿原生变化方向的投影系数')
    save(fig, 'recombination',
         '左图的 0 代表预测没有变化的基线，右图的 0 代表没有同向分量。线段为按历史组配对重采样的逐项 95% 区间。')


def isolation():
    data = read(HERE/'results/isolation/summary.csv', ['model', 'window', 'metric'])
    def get(keys):
        return [[data['cont', w, k] for k in keys] for w in ('base', 'turned')]
    fig = layout('把历史任务相互隔离，再让目标读取所有任务',
                 '同一组四维样本配对旋转 90°。只改变历史阶段的注意力，目标阶段保持原样。图中为 cont 模型的三个种子。',
                 ['训练区中心附近', '缺口中心附近'])
    forest(fig.add_axes([.158, .177, .312, .51]), [.5, .55, .6, .65, .7], (.49, .745),
           ['原生模型', '仅结束位跨任务', '仅任务间可读', '完全隔离', '切断前半到后半'],
           get(['full.mse', 'end.mse', 'body.mse', 'private.mse', 'cut.mse']),
           'A   预测均方误差（越低越好）', '.4f')
    forest(fig.add_axes([.634, .177, .33, .51]), [-.08, -.04, 0, .04, .08], (-.09, .107),
           ['总误差变化', '方向项', '幅度项', '截距与非线性'],
           get(['private.delta_mse', 'private.delta_direction', 'private.delta_scale',
                'private.delta_residual']), 'B   完全隔离减去原生模型', '+.4f')
    save(fig, 'isolation',
         '负值表示误差下降。方向和幅度均相对已知真实角度的条件均值计算。每个窗口 1,024 组，线段为逐项 95% 区间。')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--only', choices=['recombination', 'isolation'])
    opt = p.parse_args()
    configure()
    if opt.only != 'isolation':
        recombination()
    if opt.only != 'recombination':
        isolation()
