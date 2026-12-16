"""poster 的图：四个二元标记上玩家 P 与主要来源 A 的风格轨迹，以及
按 poster 栏宽重画的观测窗口示意（论文图 1b）。

玩家与 A 沿用 ``cognitive.windows`` 的定义，消息风格是 forms20
（``forms``），消息取自 Diplomacy 原始语料。P 写给 A 以外收信人的有效
消息至少 60 条、A 写给 P 的有效消息至少 30 条的玩家参与选择。差距缩小
量为 |前 30 条 − a| − |后 30 条 − a|，前、后 30 条是 P 写给其他收信人的
头尾各 30 条有效消息的标记率，a 是 A 写给 P 的全部有效消息的标记率；
每个标记取差距缩小最多的一名玩家，按标记的顺序选，选过的玩家不再
参与。

横轴是 P 写给其他收信人的有效消息的序号。P 的轨迹是这些消息的标记率
经 41 条、标准差 10 条的高斯窗口平滑的结果；A 的轨迹是 P 每次发信时
A 此前写给 P 的累计标记率（A 已写满 10 条起）；虚线是全部消息的
标记率。四个标记上下排成四行。字体、配色和窗口示意的作图函数取自
``paper_figures.py``，图写到 ``docs/assets/figures/``，文件名以
``poster-`` 开头。poster 的其余数据图直接使用论文与 slide 的图。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _plotting as plot
import paper_figures as pf
from beyond_the_dyad import diplomacy, forms
from beyond_the_dyad.cognitive import windows

MARKERS = (
    "laughter_message",
    "emoticon_message",
    "question_message",
    "terminal_period_message",
)
NAMES = dict(zip(pf.FEATURES, pf.EN["features"], strict=True))
EDGE = 30  # 头尾各取的条数
MIN_OTHERS, MIN_SOURCE = 60, 30
WINDOW, SPREAD = 41, 10  # 高斯平滑的窗口与标准差（条）
START = 10  # A 写满这么多条之后才画累计率


@dataclass(frozen=True)
class Case:
    marker: str
    game: int
    owner: str
    source: str
    times: np.ndarray  # P 写给其他收信人的有效消息的局内序号
    marks: np.ndarray  # 这些消息是否含该标记
    source_times: np.ndarray  # A 写给 P 的有效消息的局内序号
    source_marks: np.ndarray
    mean: float  # 全部消息的标记率

    @property
    def level(self) -> float:
        return self.source_marks.mean()

    @property
    def gaps(self) -> tuple[float, float]:
        return (
            abs(self.marks[:EDGE].mean() - self.level),
            abs(self.marks[-EDGE:].mean() - self.level),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    return parser.parse_args()


def cases() -> list[Case]:
    messages = diplomacy.Processor().load()
    players = windows.windows(messages).players
    m = forms.matrix([forms.extract(t) for t in messages["messages"]])
    values, valid = m.values, m.value_valid
    sender = messages["speakers"].to_numpy()
    recipient = messages["receivers"].to_numpy()
    order = messages["absolute_message_index"].to_numpy()
    game_of = messages["game_id"].to_numpy()
    keys = list(
        players[["game_id", "owner", "source"]].itertuples(index=False)
    )
    chosen, used = [], set()
    for marker in MARKERS:
        j = forms.FORM_IDS.index(marker)
        mean = values[valid[:, j], j].mean()
        options = []
        for p, (g, owner, source) in enumerate(keys):
            if p in used:
                continue
            local = (game_of == g) & valid[:, j]
            mine = np.flatnonzero(
                local & (sender == owner) & (recipient != source)
            )
            got = np.flatnonzero(
                local & (sender == source) & (recipient == owner)
            )
            if len(mine) < MIN_OTHERS or len(got) < MIN_SOURCE:
                continue
            case = Case(
                marker,
                int(g),
                owner,
                source,
                order[mine],
                values[mine, j],
                order[got],
                values[got, j],
                mean,
            )
            before, after = case.gaps
            options.append((before - after, p, case))
        _, p, case = max(options, key=lambda option: option[0])
        used.add(p)
        chosen.append(case)
    return chosen


def panel(ax, case: Case) -> None:
    n = np.arange(1, len(case.marks) + 1)
    rate = 100 * (
        pd.Series(case.marks)
        .rolling(WINDOW, win_type="gaussian", center=True, min_periods=WINDOW)
        .mean(std=SPREAD)
        .to_numpy()
    )
    seen = np.searchsorted(case.source_times, case.times)
    total = np.r_[0, np.cumsum(case.source_marks)]
    level = np.where(
        seen >= START, 100 * total[seen] / np.maximum(seen, 1), np.nan
    )
    both = np.isfinite(rate) & np.isfinite(level)
    ax.fill_between(
        n, rate, level, where=both, color=pf.TINT[plot.ORANGE], lw=0
    )
    ax.axhline(100 * case.mean, color=plot.NEUTRAL, lw=1.0, ls=(0, (4, 2)))
    ax.plot(n, level, color=plot.BLUE, lw=1.8, zorder=3)
    ax.plot(n, rate, color=plot.ORANGE, lw=1.8, zorder=4)
    before, after = case.gaps
    ax.annotate(
        f"gap {100 * before:.0f} → {100 * after:.0f} pts",
        (0.97, 0.9),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=7,
        bbox={
            "boxstyle": "round,pad=0.35,rounding_size=0.5",
            "fc": pf.TINT[plot.ORANGE],
            "ec": "none",
        },
        zorder=5,
    )
    # 上方留出注释框的空间，不压住曲线
    top = max(np.nanmax(rate), np.nanmax(level), 100 * case.mean)
    ax.set_ylim(0, 1.4 * top)
    ax.set_xlim(0, len(n) + 1)
    ax.annotate(
        NAMES[case.marker],
        (0, 1),
        xycoords="axes fraction",
        xytext=(0, 5),
        textcoords="offset points",
        fontsize=8,
        fontweight="bold",
    )
    ax.annotate(
        f"P = {case.owner.title()},  A = {case.source.title()},  "
        f"game {case.game}",
        (1, 1),
        xycoords="axes fraction",
        xytext=(0, 5),
        textcoords="offset points",
        ha="right",
        fontsize=7,
        color=pf.TICK,
    )


def main() -> None:
    parse_args()
    pf.style()
    fig, ax = plt.subplots(figsize=(4.0, 1.75), constrained_layout=True)
    pf.scheme(ax, pf.EN)
    plot.save(fig, "poster-windows")
    chosen = cases()
    fig, axes = plt.subplots(
        4, 1, figsize=(3.3, 5.45), constrained_layout=True
    )
    for ax, case in zip(axes.flat, chosen, strict=True):
        panel(ax, case)
    fig.supxlabel("P's messages to other recipients", fontsize=8)
    fig.supylabel("Messages with the form (%)", fontsize=8)
    handles = [
        plt.Line2D([], [], color=plot.BLUE, lw=1.8),
        plt.Line2D([], [], color=plot.ORANGE, lw=1.8),
        plt.Line2D([], [], color=plot.NEUTRAL, lw=1.0, ls=(0, (4, 2))),
    ]
    fig.legend(
        handles,
        ["A → P, cumulative", "P → others, smoothed", "All players"],
        loc="outside upper center",
        ncol=3,
        columnspacing=1.0,
        handlelength=1.6,
    )
    plot.save(fig, "poster-examples")
    for case in chosen:
        before, after = case.gaps
        print(
            f"{case.marker}: game {case.game} {case.owner} ← "
            f"{case.source}, gap {before:.3f} → {after:.3f}, "
            f"a = {case.level:.3f}, μ = {case.mean:.3f}"
        )
    print(f"图写入 {plot.FIGURES}")


if __name__ == "__main__":
    main()
