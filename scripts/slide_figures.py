"""展示 slide 的单面板图：论文图 1、图 3 和附录图 S2 的各个面板分开
作图，S2 右图的两行之外另加等距步幅下按 A 提示的方向拆分的两行；尺寸
按 16:9 slide 的正文区安排；面板不加字母和标题，由 slide 的标题和正文
说明。

面板的作图函数、字体与配色取自 ``paper_figures.py``，读取的结果目录与
它相同，图 1 的消息和角色同样取自 Diplomacy 原始语料；图写到
``docs/assets/figures/``，文件名以 ``slides-`` 开头。slide 的其余各页
直接使用论文的图。
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt

import _plotting as plot
import paper_figures as pf
from _output import OUTPUTS, read_csv

STEMS = ("slides-history", "slides-source")
# 方向相反的预测：论文的两行，加上按 A 的预测高于或低于个人预测
# 拆分的等距步幅
CONFLICTS = pf.CONFLICTS + (
    ("conflict_source_up", "equal_step"),
    ("conflict_source_down", "equal_step"),
)
DIRECTIONS = ("Equal steps, A higher", "Equal steps, A lower")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--history-social", default="history_social")
    parser.add_argument("--within-opposition", default="within_opposition")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pf.style()
    lang = pf.EN
    part, roles = pf.example()
    fig, ax = plt.subplots(figsize=(3.45, 2.4), constrained_layout=True)
    pf.events(ax, part, roles, lang)
    plot.save(fig, "slides-case")
    fig, ax = plt.subplots(figsize=(5.3, 2.0), constrained_layout=True)
    pf.scheme(ax, lang)
    plot.save(fig, "slides-windows")
    panels = zip(
        STEMS, pf.analyses(OUTPUTS / args.history_social), strict=True
    )
    for stem, (table, games, specs, names, keys) in panels:
        fig, ax = plt.subplots(figsize=(3.55, 2.45), constrained_layout=True)
        pf.forest(ax, table, games, specs, lang[names], keys, lang)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="outside lower center",
            ncol=3,
            columnspacing=0.8,
            handletextpad=0.3,
        )
        plot.save(fig, stem)
    within = read_csv(OUTPUTS / args.within_opposition / "within.csv")
    fig, ax = plt.subplots(figsize=(3.55, 2.45), constrained_layout=True)
    pf.decomposition(ax, within, lang)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        prop={"family": lang["mixed"]},
    )
    plot.save(fig, "slides-within")
    tables = [
        read_csv(OUTPUTS / args.within_opposition / f"{name}.csv")
        for name in ("opposition", "by_game")
    ]
    fig, ax = plt.subplots(figsize=(3.55, 2.45), constrained_layout=True)
    labels = lang["steps"] + DIRECTIONS
    pf.conflicts(ax, *tables, CONFLICTS, labels, lang)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        prop={"family": lang["mixed"]},
    )
    plot.save(fig, "slides-opposition")
    print(f"图写入 {plot.FIGURES}")


if __name__ == "__main__":
    main()
