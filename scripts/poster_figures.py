"""poster 的图：第 4 局中 France 收发的消息（第 1 块），France 的观测
窗口与全部块上的笑声趋同斜率（第 3 块），以及四个二元标记上玩家 P 与
主要来源 A 的风格轨迹（第 4 块）。

消息取自 Diplomacy 原始语料，风格是 forms20（``forms``），玩家、主要
来源、窗口和块的 X、Y 沿用 ``history_social.load`` 与
``within_opposition.blocks``。

第 1 块画第 4 局前 800 个事件里 France（P）与 England（A）、Russia（B）
之间的每条消息，以及 France 写给其他收信人的消息。A 是 France 的主要
来源，B 是 France 第一条含文字笑声的消息的收信人；标签是论文图 1a
五条消息里的笑声词与表情，编号是四种解释。

第 3 块上半是 France 的 W、R 和含那条消息的目标块，四段各占固定宽度，
段内按事件序号排列；下面的算式是这一块的 X 与 Y。下半是笑声在全部块
上的 X 与 Y：灰点是块，直线是汇总的 OLS。

第 4 块：P 写给 A 以外收信人的有效消息至少 60 条、A 写给 P 的有效
消息至少 30 条的玩家参与选择。差距缩小量为 |前 30 条 − a| −
|后 30 条 − a|，前、后 30 条是 P 写给其他收信人的头尾各 30 条有效
消息的标记率，a 是 A 写给 P 的全部有效消息的标记率；每个标记取差距
缩小最多的一名玩家，按标记的顺序选，选过的玩家不再参与。横轴是 P
写给其他收信人的有效消息的序号。P 的轨迹是这些消息的标记率经 41 条、
标准差 10 条的高斯窗口平滑的结果；A 的轨迹是 P 每次发信时 A 此前写给
P 的累计标记率（A 已写满 10 条起）；虚线是全部消息的标记率。

字体与配色取自 ``paper_figures.py``，P 用 poster 的 NYU 紫。图写到
``docs/assets/figures/``，文件名以 ``poster-`` 开头；poster 的其余数据
图直接使用论文与 slide 的图。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import _plotting as plot
import paper_figures as pf
from beyond_the_dyad import forms
from beyond_the_dyad.cognitive import history_social as hs
from beyond_the_dyad.cognitive import within_opposition as wo

VIOLET = "#57068c"  # poster 的 NYU 紫，P 的颜色
TINT = {**pf.TINT, VIOLET: "#efe6f4"}
MARKERS = (
    "laughter_message",
    "emoticon_message",
    "question_message",
    "terminal_period_message",
)
NAMES = dict(zip(pf.FEATURES, pf.EN["features"], strict=True))
LAUGHTER, EMOJI = pf.LAUGHTER, pf.EMOJI
SHOWN = 800  # 第 1 块画到的事件序号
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


@dataclass(frozen=True)
class Episode:
    """第 4 局的 France：主要来源、B 和 France 第一条含笑声的消息。"""

    source: str
    recipient: str
    first: int  # 那条消息的行号
    player: int  # France 在 ``windows.players`` 中的编号


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    return parser.parse_args()


def column(s: hs.Data, name: str) -> np.ndarray:
    return s.messages[name].to_numpy()


def episode(s: hs.Data) -> Episode:
    players = s.win.players
    player = players.index[
        (players["game_id"] == pf.GAME) & (players["owner"] == pf.PLAYER)
    ][0]
    laughs = np.flatnonzero(
        (column(s, "game_id") == pf.GAME)
        & (column(s, "speakers") == pf.PLAYER)
        & (s.values[:, LAUGHTER] == 1)
    )
    first = laughs[0]
    return Episode(
        players.loc[player, "source"],
        column(s, "receivers")[first],
        first,
        player,
    )


def badge(ax, number: int, xy, color) -> None:
    """四种解释的编号，与 poster 正文和结论里的圆形编号一致。"""
    ax.annotate(
        str(number),
        xy,
        ha="center",
        va="center",
        color="white",
        fontweight="bold",
        fontsize=6.5,
        bbox={"boxstyle": "circle,pad=0.25", "fc": color, "ec": "none"},
        zorder=6,
    )


def chip(ax, text, xy, color, **kwargs) -> None:
    """浅色圆角底的文字，同 ``paper_figures.chip``，多一种紫色底。"""
    ax.annotate(
        text,
        xy,
        color=plot.INK,
        bbox={
            "boxstyle": "round,pad=0.35,rounding_size=0.5",
            "fc": TINT[color],
            "ec": "none",
        },
        **kwargs,
    )


def messages(ax, s: hs.Data, e: Episode) -> None:
    event = column(s, "absolute_message_index")
    sender, recipient = column(s, "speakers"), column(s, "receivers")
    shown = (column(s, "game_id") == pf.GAME) & (event <= SHOWN)
    laugh = s.values[:, LAUGHTER] == 1
    emoji = s.values[:, EMOJI] == 1
    p, a, b = pf.PLAYER, e.source, e.recipient
    name = pf.EN["players"]
    # 纵坐标、消息、颜色、角色；最下一行是不涉及 France 的消息
    lanes = (
        (4, (sender == a) & (recipient == p), plot.BLUE, "A"),
        (3, (sender == b) & (recipient == p), plot.ORANGE, "B"),
        (2, (sender == p) & (recipient == b), VIOLET, "P"),
        (1, (sender == p) & (recipient != b), VIOLET, "P"),
        (0, (sender != p) & (recipient != p), plot.NEUTRAL, ""),
    )
    labels = (
        f"{name[a]} → {name[p]}",
        f"{name[b]} → {name[p]}",
        f"{name[p]} → {name[b]}",
        f"{name[p]} → others",
        "Other players",
    )
    lane = {}
    for y, rows, color, role in lanes:
        rows = np.flatnonzero(shown & rows)
        lane.update(dict.fromkeys(event[rows], y))
        if role:
            ax.vlines(event[rows], y - 0.17, y + 0.17, color=plot.AXIS, lw=0.5)
            pf.badge(ax, role, (-40, y), color)
            marks = ((laugh, "o", 24), (emoji & ~laugh, "D", 15))
        else:
            ax.plot([0, SHOWN], [y, y], color=plot.AXIS, lw=0.6)
            marks = ((laugh, "o", 16),)
        for mask, shape, size in marks:
            hit = rows[mask[rows]]
            pf.point(
                ax, event[hit], np.full(len(hit), y), color, shape, size=size
            )
    # France 第一条笑声之前的标签：A 的笑声词与那条消息本身
    first = event[e.first]
    game = s.messages[column(s, "game_id") == pf.GAME]
    text = game.set_index("absolute_message_index")["messages"]
    for k in pf.EVENTS:
        if k > first:
            continue
        y = lane[k]
        chip(
            ax,
            pf.coded(text[k], "emoji"),
            (k, y + 0.27),
            plot.BLUE if y == 4 else VIOLET,
            xytext=(3 if k == first else 0, 0),
            textcoords="offset points",
            ha="left" if k == first else "center",
            va="bottom",
            fontsize=6.5,
            fontfamily=[pf.MONO, pf.CJK],
        )
    sent = (column(s, "game_id") == pf.GAME) & (sender == p)
    before = int((sent & (event < first)).sum())
    ax.vlines(first, -0.3, 4.3, color=VIOLET, lw=0.8, ls=(0, (3, 2)))
    ax.annotate(
        f"{name[p]}'s send {before + 1}, its first written laughter",
        (first, -0.45),
        ha="right",
        va="top",
        fontsize=6.5,
        color=VIOLET,
    )
    # 四种解释的编号：A、B、France 自己的两行、其他玩家
    right = SHOWN + 55
    ax.plot([right - 34] * 2, [0.78, 2.22], color=VIOLET, lw=0.8)
    for number, y, color in (
        (1, 4, plot.BLUE),
        (2, 3, plot.ORANGE),
        (3, 1.5, VIOLET),
        (4, 0, plot.NEUTRAL),
    ):
        badge(ax, number, (right, y), color)
    ax.set_yticks(range(5), labels[::-1])
    ax.set_ylim(-0.85, 4.75)
    ax.set_xlim(-62, right + 18)
    ax.set_xticks(range(0, SHOWN + 1, 200))
    ax.set_xlabel(f"Event in game {pf.GAME}")
    ax.grid(False)
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)


def pooled(s: hs.Data, rows) -> tuple[int, int]:
    """笑声：有效消息中含笑声的条数与有效条数。"""
    v = s.values[rows, LAUGHTER]
    return int(np.nansum(v)), int(np.isfinite(v).sum())


def segments(edges, widths):
    """事件序号到横坐标的分段线性映射，各段宽度固定。"""
    starts = np.r_[0, np.cumsum(widths)]
    return lambda e: np.interp(e, edges, starts)


def windows_strip(ax, s: hs.Data, e: Episode):
    """画 France 的窗口，返回目标块的 X、Y 和块号（从 0 起）。"""
    event = column(s, "absolute_message_index")
    sender, recipient = column(s, "speakers"), column(s, "receivers")
    game = column(s, "game_id") == pf.GAME
    p, a = pf.PLAYER, e.source
    t = s.win.targets
    block = t.loc[t["row"] == e.first, "block"].iloc[0]
    rows = t.loc[(t["player"] == e.player) & (t["block"] == block), "row"]
    rows = rows.to_numpy()
    ref = s.win.reference[e.player]
    start, end = event[rows].min(), event[rows].max()
    edges = [
        -0.5,
        event[ref[0]] - 0.5,
        event[ref[-1]] + 0.5,
        start - 0.5,
        end + 0.5,
    ]
    x = segments(edges, (3.0, 2.5, 2.0, 2.5))
    names = (
        "Warm-up W",
        "Reference R",
        f"blocks 1\N{EN DASH}{block}",
        f"block {block + 1}",
    )
    for k, label in enumerate(names):
        left, right = x(edges[k]), x(edges[k + 1])
        ax.add_patch(
            Rectangle(
                (left + 0.05, -0.55),
                right - left - 0.1,
                2.1,
                fc=pf.ZEBRA if k != 3 else pf.TINT[plot.ORANGE],
                ec="none",
                zorder=0,
            )
        )
        ax.text(
            (left + right) / 2,
            1.75,
            label,
            ha="center",
            va="center",
            fontsize=6.5,
            fontweight="bold",
        )
    sent = np.flatnonzero(game & (sender == p) & (event <= end))
    got = np.flatnonzero(game & (recipient == p) & (event <= end))
    color = np.full(len(sent), plot.AXIS, dtype=object)
    color[event[sent] < event[ref[0]]] = plot.NEUTRAL
    color[np.isin(sent, ref[0::2])] = plot.ORANGE
    color[np.isin(sent, ref[1::2])] = plot.BLUE
    inside = np.isin(sent, rows)
    color[inside] = np.where(
        recipient[sent[inside]] == a, plot.NEUTRAL, plot.ORANGE
    )
    ax.vlines(x(event[sent]), 0.82, 1.18, colors=list(color), lw=0.8)
    hit = sent[s.values[sent, LAUGHTER] == 1]
    pf.point(ax, x(event[hit]), np.ones(len(hit)), plot.ORANGE, "o")
    from_a = (sender[got] == a) & (event[got] < start)
    ax.vlines(
        x(event[got]),
        -0.18,
        0.18,
        colors=[plot.BLUE if f else plot.AXIS for f in from_a],
        lw=0.8,
    )
    hit = got[from_a & (s.values[got, LAUGHTER] == 1)]
    pf.point(ax, x(event[hit]), np.zeros(len(hit)), plot.BLUE, "o")
    owner = pf.EN["players"][p]
    ax.set_yticks([0, 1], [f"{owner}'s receipts", f"{owner}'s sends"])
    ax.set_ylim(-1.45, 2.0)
    ax.set_xlim(0, 10)
    ax.set_xticks([])
    ax.grid(False)
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    # 这一块的 X 与 Y
    others = rows[recipient[rows] != a]
    before = np.flatnonzero(
        game & (sender == a) & (recipient == p) & (event < start)
    )
    (ka, na), (ke, ne), (ky, ny), (ko, no) = (
        pooled(s, before),
        pooled(s, ref[1::2]),
        pooled(s, others),
        pooled(s, ref[0::2]),
    )
    gap, change = ka / na - ke / ne, ky / ny - ko / no
    chip(
        ax,
        f"$X = a - r_e$ = {ka}/{na} − {ke}/{ne} = {gap:.3f}",
        (2.45, -1.05),
        plot.BLUE,
        ha="center",
        va="center",
        fontsize=6.5,
    )
    chip(
        ax,
        f"$Y = y - r_o$ = {ky}/{ny} − {ko}/{no} = {change:.3f}",
        (7.55, -1.05),
        plot.ORANGE,
        ha="center",
        va="center",
        fontsize=6.5,
    )
    return (gap, change), block


def slope(ax, table: pd.DataFrame, own, block: int) -> float:
    x, y = table["x"].to_numpy(), table["y"].to_numpy()
    ax.scatter(x, y, s=4, color=plot.NEUTRAL, alpha=0.35, lw=0, zorder=1)
    beta, alpha = np.polyfit(x, y, 1)
    grid = np.array([x.min(), x.max()])
    ax.plot(grid, alpha + beta * grid, color=VIOLET, lw=1.6, zorder=2)
    pf.point(ax, *own, plot.ORANGE, "o", size=34)
    ax.annotate(
        f"{pf.EN['players'][pf.PLAYER]}, block {block + 1}",
        own,
        xytext=(6, 2),
        textcoords="offset points",
        fontsize=6.5,
        va="center",
    )
    ax.annotate(
        f"β = {beta:.3f}, {len(x):,} blocks",
        (0.98, 0.94),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=7,
        color=VIOLET,
        fontweight="bold",
    )
    ax.set_ylim(-0.34, 0.54)
    ax.set_xlabel(r"Source gap $X$, written laughter")
    ax.set_ylabel(r"Change $Y$, to others")
    pf.zero(ax)
    ax.axhline(0, color=plot.INK_SECONDARY, lw=0.6, ls="--", zorder=1)
    return beta


def cases(s: hs.Data) -> list[Case]:
    players = s.win.players
    values, valid = s.values, s.valid
    sender, recipient = column(s, "speakers"), column(s, "receivers")
    order = column(s, "absolute_message_index")
    game_of = column(s, "game_id")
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
    s = hs.load()
    e = episode(s)

    fig, ax = plt.subplots(figsize=(3.3, 2.05), constrained_layout=True)
    messages(ax, s, e)
    fig.legend(
        handles=[
            Line2D([], [], color=plot.AXIS, lw=0, marker="|", ms=7),
            Line2D([], [], color=pf.TICK, lw=0, marker="o", ms=4.5),
            Line2D([], [], color=pf.TICK, lw=0, marker="D", ms=3.5),
        ],
        labels=["message", "written laughter", "emoji"],
        loc="outside upper center",
        ncol=3,
        handletextpad=0.3,
    )
    plot.save(fig, "poster-episode")

    beh, y = wo.styles(s, s.values)
    table = wo.blocks(s, beh, y)
    table = table[table["marker"] == "laughter_message"]
    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(3.3, 2.45),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1, 1.55]},
    )
    own, block = windows_strip(top, s, e)
    beta = slope(bottom, table, own, block)
    plot.save(fig, "poster-slope")

    chosen = cases(s)
    fig, axes = plt.subplots(
        4, 1, figsize=(3.3, 5.15), constrained_layout=True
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

    name = pf.EN["players"]
    print(
        f"game {pf.GAME}: P = {name[pf.PLAYER]}, A = {name[e.source]}, "
        f"B = {name[e.recipient]}; target block X = {own[0]:.3f}, "
        f"Y = {own[1]:.3f}; laughter β = {beta:.3f} over {len(table)} "
        "blocks"
    )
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
