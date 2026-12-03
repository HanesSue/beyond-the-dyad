"""先导分析的可视化。

重新跑一遍 pilot_carryover.py 的分析（约半分钟），输出两张图和一张数值表：

  coefficients.png / .pdf   系数森林图。每个标记一行，画 B_in（同伴）、O_in（第三方）、
                            U_unseen（安慰剂）三个系数及 95% 置信区间（对数胜算，按玩家—局聚类）。
                            实心表示置信区间不含 0，空心表示含 0。按 B_in 从大到小排列，
                            键盘对照（弯引号）放在最下面；完全分离的标记（please）不画，在图注中说明。
  input-gaps.png / .pdf     同一批 P→B 消息里，B 的最近一条输入和第三方最近一条输入
                            距当前消息多远（局内全局序号差）的累积分布，对数横轴，标出中位数。
  coefficients.csv          系数长表，图里每个点的数值都在这里。

图中文字用英文，与 docs/assets/data-overview 下的图和论文一致。

在仓库根目录运行：
    uv run python project/scripts/plot_pilot_carryover.py
    uv run python project/scripts/plot_pilot_carryover.py --out 输出目录
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, PercentFormatter
from matplotlib.transforms import blended_transform_factory

from beyond_the_dyad.diplomacy import Processor
from beyond_the_dyad.markers import NEGATIVE_CONTROLS
from pilot_carryover import run_pilot

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "docs" / "assets" / "pilot"

# 图中的英文标记名，与 docs/assets/data-overview 的图一致
NAMES = {
    "modal_request": "Modal + you",
    "hedge": "Hedge candidates",
    "we_pronoun": "we / us / our / let's",
    "please": "Please",
    "thanks": "Thanks",
    "question_mark": "Question mark",
    "exclamation_mark": "Exclamation mark",
    "ellipsis": "Ellipsis",
    "emoji": "Emoji / emoticons",
    "laughter": "Laughter",
    "all_lowercase": "All lowercase",
    "contraction": "Contractions / possessive 's",
    "curly_apostrophe": "Curly apostrophe (control)",
}

# 配色：分类色前三位（蓝、橙、青），三者两两之间对色盲读者也可区分；
# 另用形状区分三个预测变量，不只靠颜色
INK, INK_2 = "#191919", "#666666"          # 主文字、次文字
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
TERMS = {  # 预测变量 → (图例文字, 颜色, 形状)
    "B_in": ("B_in: recipient B's latest message to P", "#257de0", "o"),
    "O_in": ("O_in: a third party's latest message to P", "#f47230", "s"),
    "U_unseen": ("U_unseen: latest message P never saw (placebo)", "#00b894", "D"),
}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42,
}


def _clean_axes(ax: plt.Axes, grid_axis: str) -> None:
    """只留底部坐标轴，网格为细实线并压在数据下面。"""
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _left_edge(fig: plt.Figure, ax: plt.Axes) -> float:
    """坐标轴连同刻度标签的最左端（图坐标），标题、图例、图注与它对齐。"""
    renderer = fig.canvas.get_renderer()
    return ax.get_tightbbox(renderer).x0 / fig.bbox.width


def _header(fig: plt.Figure, left: float, title: str, subtitle: str, top: float) -> None:
    fig.text(left, top, title, fontsize=12, fontweight="semibold", color=INK, va="bottom")
    fig.text(left, top - 0.012, subtitle, fontsize=9, color=INK_2, va="top")


def plot_coefficients(coefs: pd.DataFrame, n_trials: int, stem: Path) -> None:
    est = coefs[~coefs["separated"]]
    skipped = coefs[coefs["separated"]].groupby("marker", sort=False)["rate"].first()
    wide = {v: est.pivot(index="marker", columns="term", values=v) for v in ("coef", "lo", "hi")}
    rate = est.groupby("marker")["rate"].first()

    # 行序：按 B_in 从大到小；负对照单独放最下面，中间空出半行
    by_b = wide["coef"]["B_in"].sort_values(ascending=False).index
    order = [m for m in by_b if m not in NEGATIVE_CONTROLS]
    controls = [m for m in by_b if m in NEGATIVE_CONTROLS]
    ypos = {m: float(j) for j, m in enumerate(order)}
    ypos.update({m: len(order) + 0.5 + j for j, m in enumerate(controls)})

    fig = plt.figure(figsize=(7.6, 7.0))
    ax = fig.add_axes((0.0, 0.0, 1.0, 0.80))
    offsets = dict(zip(TERMS, (-0.24, 0.0, 0.24)))
    for term, (_, color, shape) in TERMS.items():
        for m, y in ypos.items():
            c, lo, hi = (wide[v].at[m, term] for v in ("coef", "lo", "hi"))
            yy = y + offsets[term]
            ax.plot([lo, hi], [yy, yy], color=color, linewidth=1.6, solid_capstyle="round", zorder=2)
            excludes_zero = lo > 0 or hi < 0
            ax.plot(c, yy, marker=shape, markersize=5.5 if shape != "D" else 5.0, zorder=3,
                    markerfacecolor=color if excludes_zero else SURFACE,
                    markeredgecolor=SURFACE if excludes_zero else color,
                    markeredgewidth=1.0 if excludes_zero else 1.4)

    ax.axvline(0, color=AXIS, linewidth=1.2, zorder=1)
    if controls:
        ax.axhline(len(order) - 0.25, color=GRID, linewidth=0.8, zorder=1)
    _clean_axes(ax, "x")
    ax.set_ylim(max(ypos.values()) + 0.55, -0.55)
    ax.set_yticks(list(ypos.values()), [NAMES[m] for m in ypos])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=9, pad=6)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Log-odds coefficient with 95% CI (SEs clustered by player-game)")

    # 右侧一列：各标记在纳入分析的消息中的出现率
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(1.02, -0.55, "Rate", transform=tr, ha="left", va="bottom", color=INK_2, fontsize=8.5)
    for m, y in ypos.items():
        ax.text(1.02, y, f"{rate[m]:.1%}", transform=tr, ha="left", va="center", color=INK_2,
                fontsize=8.5)

    left = _left_edge(fig, ax)
    _header(fig, left, "Which latest input predicts P's marker use toward B?",
            f"One logistic regression per marker on {n_trials:,} P→B messages. "
            "Filled marks: 95% CI excludes 0.", top=0.965)
    handles = [Line2D([], [], color=color, linewidth=1.6, marker=shape, markersize=5.5,
                      markerfacecolor=color, markeredgecolor=SURFACE, label=label)
               for label, color, shape in TERMS.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left, 0.915), ncol=1,
               handlelength=2.2, borderaxespad=0, labelspacing=0.35, fontsize=8.5)

    notes = ["Controls: P's prior rate (shrunk to the corpus rate), P's previous message, "
             "P's last message to each sender before their reply, log length."]
    if len(skipped):
        notes.append("Not shown (perfect separation): "
                     + ", ".join(f"{NAMES[m]} ({r:.1%})" for m, r in skipped.items()) + ".")
    fig.text(left, -0.075, "\n".join(notes), fontsize=8, color=INK_2, va="top", linespacing=1.5)
    _save(fig, stem)


def plot_gaps(F: dict[str, np.ndarray], stem: Path) -> None:
    fig = plt.figure(figsize=(7.0, 4.2))
    ax = fig.add_axes((0.0, 0.0, 1.0, 0.78))
    series = {
        "gap_B": ("Recipient B's latest message to P", TERMS["B_in"][1], "o", (-8, 6), "right", "bottom"),
        "gap_O": ("A third party's latest message to P", TERMS["O_in"][1], "s", (8, -6), "left", "top"),
    }
    for key, (label, color, shape, offset, ha, va) in series.items():
        x, counts = np.unique(F[key], return_counts=True)
        y = np.cumsum(counts) / counts.sum()
        ax.step(np.r_[x[0], x], np.r_[0.0, y], where="post", color=color, linewidth=2,
                solid_joinstyle="round", label=label, zorder=2)
        med = float(np.median(F[key]))
        ax.plot(med, 0.5, marker=shape, markersize=7, markerfacecolor=color,
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        ax.annotate(f"median {med:g}", (med, 0.5), xytext=offset, textcoords="offset points",
                    ha=ha, va=va, fontsize=9, color=INK)

    ax.set_xscale("log")
    ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000, 3000) if t <= max(F["gap_B"].max(), F["gap_O"].max())]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlim(0.85, None)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    _clean_axes(ax, "y")
    ax.set_xlabel("Messages between the input and P's message to B (game-wide index difference, log scale)")
    ax.set_ylabel("Share of P→B messages (cumulative)")
    ax.legend(loc="lower right", handlelength=2.2, fontsize=8.5)

    _header(fig, _left_edge(fig, ax), "How far back is the latest input?",
            f"Same {len(F['i']):,} P→B messages as the regression. "
            "The third-party input is usually older than B's.", top=0.955)
    _save(fig, stem)


def _save(fig: plt.Figure, stem: Path) -> None:
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="先导分析的可视化")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"输出目录（默认 {DEFAULT_OUT}）")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    F, coefs = run_pilot(Processor().load())
    coefs.to_csv(args.out / "coefficients.csv", index=False)
    with plt.rc_context(STYLE):
        plot_coefficients(coefs, len(F["i"]), args.out / "coefficients")
        plot_gaps(F, args.out / "input-gaps")
    print(f"已写入 {args.out}：coefficients.png/.pdf、input-gaps.png/.pdf、coefficients.csv")


if __name__ == "__main__":
    main()
