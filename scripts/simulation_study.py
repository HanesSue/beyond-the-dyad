"""在一份语料的真实收发结构上生成数据，检验估计、对照与行为特征。

生成参数取自人类数据在 ``person`` 设置下的拟合（``simulation.
calibrate``），只改变学习者的 c 和 ρ（``TRUTHS``）。
每个世界上计算与人类数据相同的统计量：三种设置下部分汇聚、伙伴
特异和不学习模型的拟合，以及全部行为特征。另给出拟合的学习者对
输入分配的预测（A 的输入变化而 B 不变、同样多的输入分给不同数目的
来源）。结果写到 ``outputs/<名称>/``，图写到 ``docs/assets/figures/``。
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

import _plotting as plot
from _output import OUTPUTS, output_dir, read_csv, write_csv, write_json
from beyond_the_dyad import corpus
from beyond_the_dyad.cognitive import estimation as est
from beyond_the_dyad.cognitive import (
    observations,
    replay,
    signatures,
    simulation,
)

RHO = 0.15
# 真值：相对校准参数的改动。ρ = 0.15 接近 person 设置下的人类拟合，
# 0.05 接近 pair 设置下的人类拟合
TRUTHS = {
    "none": {"rho": 0.0},
    "specific": {"c": 0.0, "rho": RHO},
    "partial": {"c": 0.5, "rho": RHO},
    "pooled": {"c": 1.0, "rho": RHO},
    "pooled weak": {"c": 1.0, "rho": 0.05},
}
SETTINGS = ("person", "pair", "drift")
SPECIFICATIONS = (
    "main",
    "lead",
    "unseen",
    "thread",
    "unprompted",
    "evidence",
    "evidence_lead",
)
LABELS = {"diplomacy": "Diplomacy", "enron": "Enron"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", choices=corpus.LOADERS, default="enron")
    parser.add_argument("--worlds", type=int, default=16)
    parser.add_argument(
        "--chunk", type=int, default=4, help="每批估计的世界数，受显存限制"
    )
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--name")
    parser.add_argument(
        "--no-figure", action="store_true", help="不重新生成图"
    )
    return parser.parse_args()


def world_statistics(data: est.Data, nb) -> list[dict]:
    """每个世界的拟合和行为特征，长表。"""
    rows = []
    obs_w, person_w = est.unit_weights(data)
    base = est.baselines(data, obs_w, person_w)
    specs = {k: signatures.SPECIFICATIONS[k] for k in SPECIFICATIONS}
    for setting_name in SETTINGS:
        setting = est.SETTINGS[setting_name]
        fits = {
            m: est.estimate(data, setting, model=m)
            for m in ("none", "specific", "partial")
        }
        values = {
            "c": fits["partial"].c,
            "rho": fits["partial"].rho,
            "gain_none": fits["partial"].loglik - fits["none"].loglik,
            "gain_specific": fits["partial"].loglik - fits["specific"].loglik,
        }
        stats = signatures.statistics(data, base.b, nb, obs_w, setting, specs)
        for spec, betas in stats.items():
            for regressor, beta in betas.items():
                values[f"{spec}:{regressor}"] = beta
        values["lead:O-lead"] = stats["lead"]["O"] - stats["lead"]["lead"]
        values["unseen:seen-unseen"] = (
            stats["unseen"]["seen"] - stats["unseen"]["unseen"]
        )
        first = stats["evidence_lead"]
        values["evidence_lead:O|0-lead|0"] = first["O|0"] - first["lead|0"]
        for name, value in values.items():
            for world, v in enumerate(np.atleast_1d(value.cpu().numpy())):
                rows.append(
                    {
                        "setting": setting_name,
                        "world": world,
                        "statistic": name,
                        "value": float(v),
                    }
                )
    return rows


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    return (
        table.groupby(["truth", "setting", "statistic"])["value"]
        .agg(
            mean="mean",
            sd="std",
            low=lambda v: np.quantile(v, 0.025),
            high=lambda v: np.quantile(v, 0.975),
        )
        .reset_index()
    )


CONTRASTS = (
    ("Recent − future", "lead:O-lead", ("lead", "O-lead")),
    (
        "Seen − unseen",
        "unseen:seen-unseen",
        ("unseen", "seen-unseen"),
    ),
    (
        "Unprompted",
        "unprompted:unprompted",
        ("unprompted", "unprompted"),
    ),
    (
        "First contact: recent − future",
        "evidence_lead:O|0-lead|0",
        ("evidence_lead", "O|0-lead|0"),
    ),
)
# drift 设置的语境：Enron 为月份，Diplomacy 为游戏阶段
CONTEXTS = {"diplomacy": "phase", "enron": "month"}


def figure(name: str, summary: pd.DataFrame, human_dir) -> None:
    """人类数据与生成数据的对照之差，两种同一对象内的设置。"""
    human = read_csv(human_dir / "signatures.csv").set_index(
        ["setting", "specification", "regressor"]
    )
    sim = summary.set_index(["truth", "setting", "statistic"])
    truths = list(TRUTHS)
    y = np.arange(len(truths))[::-1]
    settings = {"pair": "Pair", "drift": f"Pair + sender-{CONTEXTS[name]}"}
    plot.setup()
    fig, axes = plot.plt.subplots(
        len(settings),
        len(CONTRASTS),
        figsize=(plot.FULL, 3.3),
        sharex="col",
    )
    for row, (setting, setting_label) in enumerate(settings.items()):
        for col, (title, statistic, key) in enumerate(CONTRASTS):
            ax = axes[row, col]
            rows = [sim.loc[(t, setting, statistic)] for t in truths]
            means = np.array([r["mean"] for r in rows])
            low = np.array([r["low"] for r in rows])
            high = np.array([r["high"] for r in rows])
            ax.errorbar(
                means,
                y,
                xerr=[means - low, high - means],
                fmt="o",
                color=plot.BLUE,
                markersize=3.5,
                elinewidth=1,
                capsize=0,
            )
            h = human.loc[(setting, *key)]
            ax.axvspan(h["low"], h["high"], color=plot.ORANGE, alpha=0.18)
            ax.axvline(h["estimate"], color=plot.ORANGE, linewidth=1.2)
            ax.axvline(0, color=plot.AXIS, linewidth=0.6)
            ax.set_yticks(y, truths if col == 0 else [])
            ax.grid(axis="y", visible=False)
            if row == 0:
                ax.set_title(f"{'abcd'[col]}  {title}", fontsize=7)
            if row == len(settings) - 1:
                ax.set_xlabel("Coefficient difference")
            if col == 0:
                ax.set_ylabel(setting_label)
    fig.tight_layout(w_pad=1.0, h_pad=0.8)
    print(f"图：{plot.save(fig, f'simulation-signatures-{name}')}")


def prediction_figure(name: str, predictions: pd.DataFrame) -> None:
    """拟合的 V 下，不同 c 的学习者对输入分配的预测。"""
    plot.setup()
    fig, axes = plot.plt.subplots(1, 2, figsize=(plot.COLUMN, 1.7))
    levels = sorted(predictions["c"].unique())
    shades = plot.plt.get_cmap("Blues")(np.linspace(0.35, 0.95, len(levels)))
    panels = (
        ("from_b", "a  Messages from B", "Messages from B (A: 10)"),
        ("spread", "b  Sources of 24 messages", "Other sources (B: 2)"),
    )
    for ax, (kind, title, xlabel) in zip(axes, panels, strict=True):
        part = predictions[predictions["kind"] == kind]
        for c, color in zip(levels, shades, strict=True):
            line = part[part["c"] == c].sort_values("x")
            ax.plot(line["x"], line["T"], color=color)
            if kind == "spread":
                # 右端各线分得开，名称只标在这一栏
                plot.label(
                    ax,
                    f"c = {c:g}",
                    line["x"].iloc[-1],
                    line["T"].iloc[-1],
                    xytext=(3, 0),
                    textcoords="offset points",
                )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        if kind == "spread":
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8, 24], ["1", "2", "4", "8", "24"])
            ax.set_xlim(0.8, 90)
        else:
            ax.set_xticks([0, 10, 20, 30])
    axes[0].set_ylabel("Transfer per unit of ρ")
    fig.tight_layout(w_pad=2.2)
    print(f"图：{plot.save(fig, f'model-predictions-{name}')}")


def main() -> None:
    args = parse_args()
    out = output_dir(args.name or f"simulation_study_{args.corpus}")
    data = corpus.load(args.corpus)
    obs = observations.from_features(data)
    rep = replay.replay(data)
    human = est.Data(
        rep,
        torch.as_tensor(obs.x, device=args.device),
        torch.as_tensor(obs.r, device=args.device),
    )
    truth = simulation.calibrate(human)
    write_json(
        out / "calibration.json",
        {
            "c": truth.c,
            "rho": truth.rho,
            "eta": truth.eta,
            "phi": truth.phi,
            "V": truth.V,
            "persistence": truth.persistence,
            "length": truth.length,
            "features": list(obs.names),
        },
    )
    predictions = simulation.allocation_predictions(truth.V, obs.r)
    write_csv(out / "predictions.csv", predictions)
    if not args.no_figure:
        prediction_figure(args.corpus, predictions)
    nb = signatures.neighbors(rep)
    rows = []
    for t, (label, changes) in enumerate(TRUTHS.items()):
        x = simulation.generate(
            rep,
            obs.x,
            obs.r,
            truth.with_(**changes),
            args.worlds,
            args.seed + 1000 * t,
            args.device,
        )
        for start in range(0, args.worlds, args.chunk):
            batch = est.Data(rep, x[start : start + args.chunk], human.r)
            for row in world_statistics(batch, nb):
                rows.append(
                    {"truth": label, **row, "world": row["world"] + start}
                )
            del batch
            torch.cuda.empty_cache()
        del x
        print(label, "done", flush=True)
    table = pd.DataFrame(rows)
    write_csv(out / "worlds.csv", table)
    summary = summarize(table)
    write_csv(out / "summary.csv", summary)
    if not args.no_figure:
        figure(
            args.corpus, summary, OUTPUTS / f"cognitive_model_{args.corpus}"
        )
    print(f"结果在 {out}")


if __name__ == "__main__":
    main()
