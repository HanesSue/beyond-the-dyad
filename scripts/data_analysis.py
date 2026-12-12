"""语料、内容遮盖和跨伙伴经历结构的描述统计与数据概况图。

结果写到 ``outputs/<名称>/``：``summary.json`` 是
``docs/02-data.zh.md`` 第 1 节引用的全部数字，``structure.csv``
是每条消息的经历结构。图写到
``docs/assets/figures/data-overview.{pdf,png}``。
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import _plotting as plot
from _output import output_dir, write_csv, write_json
from beyond_the_dyad import descriptives, exposure, masking
from beyond_the_dyad.diplomacy import Processor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--calibration",
        type=int,
        default=10,
        help="估计个人基线的条数 K（默认 10）",
    )
    parser.add_argument("--name", default="data_analysis", help="结果目录名")
    parser.add_argument(
        "--no-figure", action="store_true", help="不重新生成数据概况图"
    )
    return parser.parse_args()


def figure(messages, structure, summary) -> None:
    plot.setup()
    fig, axes = plot.plt.subplots(
        1,
        4,
        figsize=(plot.FULL, 1.95),
        gridspec_kw={"width_ratios": (1, 1, 1.15, 1.1)},
    )

    ax = axes[0]
    per_game = messages.groupby("game_id").size()
    ax.bar(per_game.index, per_game.values, color=plot.BLUE, width=0.72)
    ax.set_xticks(per_game.index[1::2])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Game")
    ax.set_ylabel("Messages")
    ax.grid(axis="x", visible=False)
    ax.set_title("a  Messages per game")

    ax = axes[1]
    lengths = descriptives.token_lengths(messages["messages"])
    ax.hist(
        np.minimum(lengths, 100),
        bins=np.arange(0, 105, 5),
        color=plot.BLUE,
        edgecolor="white",
        linewidth=0.6,
    )
    median = summary["corpus"]["length_tokens"]["median"]
    ax.axvline(median, color=plot.INK, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.annotate(
        f"median {median:.0f}",
        (median, 0.92),
        xycoords=("data", "axes fraction"),
        xytext=(3, 0),
        textcoords="offset points",
        fontsize=6.5,
    )
    ax.set_xlabel("Tokens (100+ pooled)")
    ax.set_ylabel("Messages")
    ax.grid(axis="x", visible=False)
    ax.set_title("b  Message length")

    ax = axes[2]
    both = (structure["n_from_recipient"] > 0) & (
        structure["n_from_others"] > 0
    )
    # 面板太窄放不下图例，名称直接标在曲线旁的空白处；中位数写在
    # summary.json 和图注里
    for column, color, name, at in (
        ("distance_from_recipient", plot.BLUE, "from B", (1.15, 0.8)),
        ("distance_from_others", plot.ORANGE, "from others", (9, 0.24)),
    ):
        values = np.sort(structure.loc[both, column].to_numpy())
        share = np.arange(1, len(values) + 1) / len(values)
        ax.step(values, share, where="post", color=color)
        plot.label(ax, name, *at, ha="left")
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100, 1000])
    ax.xaxis.set_major_formatter(plot.plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(1, 1000)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Messages back to latest input")
    ax.set_ylabel("Cumulative share")
    ax.set_title("c  Recency of inputs")

    ax = axes[3]
    between = summary["exposure"]["others_between_binned"]
    ax.bar(
        range(len(between)),
        list(between.values()),
        color=plot.BLUE,
        width=0.72,
    )
    ax.set_xticks(range(len(between)), list(between.keys()))
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Inputs from others since\nP last wrote to B")
    ax.set_ylabel("Messages")
    ax.grid(axis="x", visible=False)
    ax.set_title("d  Interleaving")

    fig.tight_layout(w_pad=1.6)
    path = plot.save(fig, "data-overview")
    print(f"图：{path}")


def main() -> None:
    args = parse_args()
    out = output_dir(args.name)
    messages = Processor().load()
    structure = exposure.structure(messages)
    masked, counts = masking.mask_many(messages["messages"])

    summary = {
        "corpus": descriptives.corpus(messages),
        "masking": descriptives.masking(messages, counts, masked),
        "exposure": descriptives.exposure(structure, args.calibration),
        "annotations": descriptives.annotations(messages),
    }
    wrote = structure["others_between"].notna()
    summary["exposure"]["others_between_binned"] = descriptives.binned(
        structure.loc[wrote, "others_between"].astype(float),
        descriptives.BETWEEN_BINS,
        descriptives.BETWEEN_LABELS,
    )
    write_json(out / "summary.json", summary | {"arguments": vars(args)})

    keys = messages[
        ["game_id", "absolute_message_index", "speakers", "receivers"]
    ]
    write_csv(out / "structure.csv", pd.concat([keys, structure], axis=1))
    if not args.no_figure:
        figure(messages, structure, summary)

    e = summary["exposure"]
    print(
        f"{summary['corpus']['messages']} 条消息；"
        f"观测 {e['observations']} 条（K={args.calibration}）；"
        f"距离中位数 B {e['distance_from_recipient']['median']:.0f}，"
        f"其他 {e['distance_from_others']['median']:.0f}；"
        f"结果在 {out}"
    )


if __name__ == "__main__":
    main()
