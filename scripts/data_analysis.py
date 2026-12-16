"""两份语料的规模、收发结构、遮盖与特征筛选，以及数据概况图。

结果写到 ``outputs/<名称>/``：``summary.json`` 是
``docs/02-data.zh.md`` 引用的数字（每份语料一项）；
``features_<语料>.csv`` 是 18 项特征的命中率、分半信度、合并与
保留，以及标准化的尺度和观测噪声；``masking_<语料>.csv`` 是遮盖
前后特征的变化。图写到 ``docs/assets/figures/data-overview.{pdf,png}``。
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import _plotting as plot
from _output import output_dir, write_csv, write_json
from beyond_the_dyad import corpus, descriptives, enron, features
from beyond_the_dyad.cognitive import observations, replay

LABELS = {"diplomacy": "Diplomacy", "enron": "Enron"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="data_analysis", help="结果目录名")
    parser.add_argument(
        "--no-figure", action="store_true", help="不重新生成数据概况图"
    )
    return parser.parse_args()


def feature_table(obs: observations.Observations) -> pd.DataFrame:
    record = obs.details["merge"]
    rows = []
    for fid, stats in record["screen"].items():
        rows.append({"feature": fid, "stage": "screen", **stats})
    for name, stats in record["merged"].items():
        rows.append(
            {
                "feature": name,
                "stage": "merged",
                **stats,
                "kept": name in record["kept"],
                **obs.details["features"].get(name, {}),
            }
        )
    return pd.DataFrame(rows)


def analyse(name: str, out) -> dict:
    data = corpus.load(name)
    rep = replay.replay(data)
    obs = observations.from_features(data)
    write_csv(out / f"features_{name}.csv", feature_table(obs))
    m = data.messages
    raw = features.extract_many(m["text"])
    masked = features.extract_many(m["masked"])
    effect = descriptives.feature_masking_effect(
        raw,
        masked,
        m["world"] + "|" + m["sender"],
        features.FEATURE_IDS,
    )
    write_csv(out / f"masking_{name}.csv", effect)
    lengths = descriptives.token_lengths(m["text"])[rep.observed]
    return {
        "corpus": descriptives.corpus(data, rep),
        "structure": descriptives.structure(rep),
        "features": {
            "kept": list(obs.names),
            "dropped": obs.details["merge"]["dropped"],
            "missing": float(np.isnan(obs.x[rep.observed]).mean()),
        },
        "masking_messages_changed": float(effect["messages_changed"].max()),
        "masking_min_sender_correlation": float(
            effect["sender_rate_correlation"].min()
        ),
        "_lengths": lengths,
        "_per_learner": pd.Series(rep.sender[rep.observed])
        .value_counts()
        .to_numpy(),
    }


def figure(results: dict) -> None:
    plot.setup()
    fig, axes = plot.plt.subplots(1, 4, figsize=(plot.FULL, 1.9))
    colors = dict(zip(results, plot.SERIES, strict=False))

    ax = axes[0]
    for name, r in results.items():
        values = np.sort(r["_per_learner"])[::-1]
        ax.plot(
            np.arange(1, len(values) + 1),
            values,
            color=colors[name],
            label=LABELS[name],
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Learner rank")
    ax.set_ylabel("Messages sent")
    ax.legend(loc="lower left")
    ax.set_title("a  Messages per learner")

    ax = axes[1]
    bins = np.arange(0, 205, 10)
    for name, r in results.items():
        ax.hist(
            np.minimum(r["_lengths"], 200),
            bins=bins,
            density=True,
            histtype="step",
            color=colors[name],
            linewidth=1.2,
            label=LABELS[name],
        )
    ax.set_xlabel("Tokens (200+ pooled)")
    ax.set_ylabel("Density")
    ax.grid(axis="x", visible=False)
    ax.set_title("b  Message length")

    for ax, key, title, xlabel in (
        (axes[2], "heard", "c  Prior messages from B", "Messages from B"),
        (
            axes[3],
            "others_between",
            "d  Interleaving",
            "Inputs from others since\nP last wrote to B",
        ),
    ):
        width = 0.38
        for i, (name, r) in enumerate(results.items()):
            counts = {
                k: v
                for k, v in r["structure"][key].items()
                if k != "quantiles"
            }
            total = sum(counts.values())
            ax.bar(
                np.arange(len(counts)) + (i - 0.5) * width,
                [v / total for v in counts.values()],
                width=width * 0.92,
                color=colors[name],
                label=LABELS[name],
            )
        ax.set_xticks(
            range(len(counts)), list(counts), rotation=35, ha="right"
        )
        ax.tick_params(axis="x", length=0, pad=1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Share of messages")
        ax.grid(axis="x", visible=False)
        ax.set_title(title)

    fig.tight_layout(w_pad=1.4)
    print(f"图：{plot.save(fig, 'data-overview')}")


def main() -> None:
    args = parse_args()
    out = output_dir(args.name)
    results = {name: analyse(name, out) for name in corpus.LOADERS}
    summary = {
        name: {k: v for k, v in r.items() if not k.startswith("_")}
        for name, r in results.items()
    }
    summary["enron"]["processing"] = enron.Processor().load().attrs["steps"]
    write_json(out / "summary.json", summary)
    if not args.no_figure:
        figure(results)
    for name, r in results.items():
        c, s = r["corpus"], r["structure"]
        print(
            f"{name}：{c['messages']} 条消息，{c['learners']} 名学习者，"
            f"{c['observations']} 条观测；首次写给 B "
            f"{s['first_message_to_recipient']['share']:.3f}，"
            f"保留特征 {len(r['features']['kept'])} 项"
        )
    print(f"结果在 {out}")


if __name__ == "__main__":
    main()
