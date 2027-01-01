"""Draw reports/overview.{png,pdf} from the paired estimates in results/analysis.json.

Run from the experiment directory after src/analyze.py. No refitting or row filtering.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


INK, NOTE, LINE = "#172D40", "#475E70", "#D5DFE7"
MODELS = (("base", "Base", "#10598D", "o"), ("instruct", "Instruct", "#AE4318", "D"))
TASKS = ("semantic", "explicit", "clean", "conflict")
RULES = (("explicit", "D_pos"), ("explicit", "D_neg"), ("clean", "D_pos"), ("clean", "D_neg"))
POSITIONS = ("1", "2", "3", "4", "fixed_last", "5")
POSITION_LABELS = ("第 1 对", "第 2 对", "第 3 对", "第 4 对", "前四位平均", "第 5 对")
TITLE = "模型能从中文短评中归纳并切换标签规则吗？"


def style():
    fonts = set(font_manager.get_font_names())
    family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                               "PingFang SC", "SimHei") if f in fonts), None)
    if family is None:
        raise RuntimeError("Install a Chinese font such as Microsoft YaHei or Noto Sans CJK SC.")
    return mpl.rc_context({
        "font.family": family, "font.size": 11, "text.color": INK,
        "axes.unicode_minus": False, "xtick.color": NOTE, "pdf.fonttype": 42,
        "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def get_values(data, metric):
    """Return model, row, (point, low, high) on the analysis scale."""
    def extract(model):
        if metric == "acc":
            return [model["conditions"][task]["acc"] for task in TASKS]
        if metric == "D":
            return [model["conditions"][task][key] for task, key in RULES]
        return [model["pivotal"][k][metric] for k in POSITIONS]

    values = np.array([extract(data[k]) for k, *_ in MODELS], dtype=float)
    n = 4 if metric in ("acc", "D") else 6
    if values.shape != (2, n, 3) or not np.isfinite(values).all():
        raise ValueError(f"Missing data or invalid intervals for {metric}")
    if (values[:, :, 1] > values[:, :, 2]).any():
        raise ValueError(f"Reversed interval for {metric}")
    return values


def set_scale(ax, metric, values):
    lo, hi = float(values.min()), float(values.max())
    if metric in ("acc", "correct_flip"):
        if lo < 0 or hi > 1:
            raise ValueError(f"Invalid proportion for {metric}")
        # Points, not bars. Include chance and the single-vote reference in A.
        if metric == "acc":
            left = max(0, min(40, 5 * math.floor((100 * lo - 2) / 5)))
            right = min(100, max(70, 5 * math.ceil((100 * hi + 2) / 5)))
            step = 5 if right - left <= 35 else 10 if right - left <= 70 else 20
            left, right = (left // step) * step, min(100, math.ceil(right / step) * step)
            ax.axvline(.5, lw=1.2, color="#748896", zorder=1)
            ax.vlines(.6, 2.54, 3.46, color=INK, lw=1.6, linestyles="dashed", zorder=2)
        else:
            left, right = 0, min(100, max(5, math.ceil(hi * 100 * 1.08)))
            step = next(s for s in (1, 2, 5, 10, 20) if right <= 7 * s)
            right = min(100, math.ceil(right / step) * step)
        ax.set_xticks(np.arange(left, right + 1, step) / 100)
        ax.set_xlim(left / 100, right / 100)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    else:
        span = max(abs(lo), abs(hi), .001)
        ticks = MaxNLocator(nbins=6, symmetric=True).tick_values(-span, span)
        ax.set_xticks(ticks)
        ax.set_xlim(ticks[0], ticks[-1])
        ax.axvline(0, lw=1.2, color="#748896", zorder=1)
    ax.grid(axis="x", color="#E1E8EE", linewidth=.8)
    ax.set_axisbelow(True)


def number(value, metric):
    if metric in ("acc", "correct_flip"):
        return f"{value:.1%}" if not 0 < value < .0005 else "<0.1%"
    if value == 0:
        return "0"
    if abs(value) < .0005:
        return f"{value:+.0e}"
    return f"{value:+.3f}"


def panel(fig, data, column, lower, metric, title, subtitle, labels):
    x = .038 + column * .48
    bottom, height = (.137, .308) if lower else (.586, .215)
    fig.text(x, bottom + height + .052, title, weight="bold", fontsize=14.4)
    fig.text(x, bottom + height + .018, subtitle, fontsize=10.6, color=NOTE)
    ax = fig.add_axes([x + .103, bottom, .279, height])
    ax.spines[:].set_visible(False)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=10, length=0, pad=6)
    values = get_values(data, metric)
    set_scale(ax, metric, values)
    mix = ax.get_yaxis_transform()
    for i, label in enumerate(labels):
        if lower and i == 4:
            ax.axhspan(i - .5, i + .5, xmin=-.36, xmax=1.21,
                       clip_on=False, color="#EAF2F6", lw=0, zorder=-1)
        ax.text(-.035, i, label, ha="right", va="center", transform=mix,
                weight="bold" if lower and i == 4 else "normal", fontsize=11.2)
        if i:
            ax.axhline(i - .5, color=LINE, lw=.65, zorder=0)
        for model_index, (_, _, color, marker) in enumerate(MODELS):
            y = i + (-.193 if model_index == 0 else .193)
            point, left, right = values[model_index, i]
            ax.plot([left, right], [y, y], color=color, linewidth=2.2, clip_on=False)
            ax.plot(point, y, marker=marker, color=color, mec="white", mew=.7,
                    markersize=8, clip_on=False)
            ax.text(1.211, y, number(point, metric), ha="right", va="center", color=color,
                    transform=mix, fontsize=10.6, weight="bold")


def draw(data):
    meta = data["meta"]
    fig = Figure(figsize=(14, 10.8))
    fig.text(.038, .956, TITLE, fontsize=21, va="center", weight="bold")
    fig.text(.038, .912, f"实验 5A    /    Qwen2.5-1.5B    /    两个版本使用相同提示，每个版本评测 "
             f"{meta['rows_per_model']:,} 条记录，答案限定为 A 或 B。", color=NOTE)
    for i, (_, name, color, shape) in enumerate(MODELS):
        x = .763 + .101 * i
        fig.add_artist(Line2D([x], [.954], transform=fig.transFigure, marker=shape,
                              markersize=9, color=color, ls="none"))
        fig.text(x + .015, .954, name, weight="bold", color=color, va="center", fontsize=13)
    for y in (.893, .532, .083):
        fig.add_artist(Line2D([.038, .962], [y, y], color=LINE, transform=fig.transFigure))
    panel(fig, data, 0, False, "acc", "A    四种条件下的准确率",
          "实线为随机水平。冲突时，始终正确读取固定一票可得 60%（虚线）。",
          ("判断情感关系", "明示规则", "五票一致", "三比二冲突"))
    panel(fig, data, 1, False, "D", "B    交换目标首条标签后的响应 D（logit）",
          "正向规则下预期为正，反向规则下预期为负。两种规则应分居零线两侧。",
          ("明示 · 正向", "明示 · 反向", "一致 · 正向", "一致 · 反向"))
    panel(fig, data, 0, True, "D_diff", "C    改动一票后的响应差（logit）",
          "正向多数的 D 减去反向多数的 D。正值表示响应变化方向正确。",
          POSITION_LABELS)
    panel(fig, data, 1, True, "correct_flip", "D    改动一票前后都答对的比例",
          "分母为该位置的所有配对。前四位平均只包括末位示例保持不变的配对。",
          POSITION_LABELS)
    fig.text(.038, .052,
             f"圆点和菱形为 {meta['groups']} 个材料组的等权均值。横线为按 "
             f"{len(meta['groups_by_domain'])} 个目标领域分层、配对重采样 "
             f"{meta['bootstrap']['draws']:,} 次所得的 95% 区间，未做多重比较校正。",
             fontsize=10.7, color=NOTE)
    fig.text(.038, .022, "正向规则要求同情感同标签，反向规则要求同情感异标签。"
             "图 C 和图 D 仅使用三比二冲突的示例，改动指定位置的一个标签使多数规则反转。",
             fontsize=10.7, color=NOTE)
    return fig


def main():
    source = Path("results/analysis.json")
    raw = source.read_bytes()
    data = json.loads(raw)
    output = Path("reports")
    output.mkdir(exist_ok=True)
    provenance = f"{source.as_posix()} SHA256 {hashlib.sha256(raw).hexdigest()}, matplotlib {mpl.__version__}"
    with style():
        fig = draw(data)
        fig.savefig(output / "overview.png", dpi=300, metadata={"Title": TITLE, "Description": provenance})
        fig.savefig(output / "overview.pdf", metadata={"Title": TITLE, "Subject": provenance})


if __name__ == "__main__":
    main()
