"""在语料的真实收发结构上生成数据，检验估计与负对照的有效性。

生成参数取自人类数据的拟合（``docs/04-experiments.zh.md``）。三组
生成数据：

- 恢复网格：ρ = 0.1 时 c 取 0 至 1 的五个值，ρ = 0.05 和 0.2 时 c 取
  0、0.5 和 1，含发信人波动；另有无学习（ρ = 0）和不含波动的对照。
  每份数据按 early、player 和 cell 三种设置估计，产出方程分别取全部
  观测、开局阶段和开局之后（开局阶段内各固定效应设置相同，只按
  player 估计），并在未见消息上重复；同时计算三种输入流上的行为
  特征；
- 与人类拟合对应的学习者：c 取 0、人类估计值和 1，ρ 取人类数据在
  该 c 处的剖面最优值；
- 模型恢复：由 none、specific、pooled、partial 四种学习者生成，用
  留一局的预测对数似然比较四种模型。

结果写到 ``outputs/<名称>/``。
"""

from __future__ import annotations

import argparse
import dataclasses

import numpy as np
import pandas as pd
import torch

import _plotting as plot
from _output import OUTPUTS, output_dir, read_csv, write_csv, write_json
from beyond_the_dyad.cognitive import estimation as est
from beyond_the_dyad.cognitive import (
    observations,
    replay,
    signatures,
    simulation,
)
from beyond_the_dyad.diplomacy import Processor

C_VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)
RHO_VALUES = (0.05, 0.1, 0.2)
SUBSETS = ("all", "opening", "rest")
# 每种设置估计的观测子集
SIM_SUBSETS = {
    "early": ("all",),
    "player": SUBSETS,
    "cell": ("all", "rest"),
}
STREAMS = ("received", "unseen", "unprompted")
RECOVERY_RHO = 0.1
BATCH = 32  # 每批同时生成的世界数，受显存限制


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--model-worlds", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--name", default="simulation_study")
    parser.add_argument(
        "--human",
        default="cognitive_model",
        help="cognitive_model.py 的结果目录名，图中与人类数据比较",
    )
    parser.add_argument(
        "--no-figure", action="store_true", help="不重新生成图"
    )
    return parser.parse_args()


def worlds(rep, r, truth, n, seed, device):
    """按批生成 n 个世界，逐批返回 ``Data``。"""
    r_t = torch.as_tensor(r, dtype=torch.float64, device=device)
    for start in range(0, n, BATCH):
        x = simulation.generate(
            rep, r, truth, min(BATCH, n - start), seed + start, device
        )
        yield start, est.Data(rep, x, r_t)
        torch.cuda.empty_cache()


def subset_mask(rep, subset):
    return {"all": None, "opening": rep.opening, "rest": ~rep.opening}[subset]


def estimate_rows(data, rep) -> list[dict]:
    """每个世界、设置和观测子集的估计。"""
    rows = []
    for name, subsets in SIM_SUBSETS.items():
        setting = est.SETTINGS[name]
        for subset in subsets:
            include = subset_mask(rep, subset)
            fit = est.estimate(data, setting, include=include)
            none = est.estimate(data, setting, model="none", include=include)
            unseen = est.estimate(
                data, setting, stream="unseen", include=include
            )
            columns = {
                "c": fit.c,
                "rho": fit.rho,
                "eta": fit.eta,
                "lambda_c0": fit.loglik - fit.profile[..., 0],
                "gain_none": fit.loglik - none.loglik,
                "unseen_c": unseen.c,
                "unseen_lambda_c0": unseen.loglik - unseen.profile[..., 0],
                "real_minus_unseen": fit.loglik - unseen.loglik,
            }
            values = {k: v.cpu().numpy() for k, v in columns.items()}
            for w in range(len(fit.c)):
                rows.append(
                    {
                        "setting": name,
                        "subset": subset,
                        "world": w,
                        **{k: float(v[w]) for k, v in values.items()},
                    }
                )
    return rows


def signature_rows(data, rep) -> list[dict]:
    base = est.baselines(data, est.SETTINGS["player"])
    labels = [*signatures.EVIDENCE_LABELS, "addressee"]
    rows = []
    for stream in STREAMS:
        for subset in SUBSETS:
            mask = subset_mask(rep, subset)
            keep = torch.as_tensor(
                np.ones(rep.n) if mask is None else mask,
                dtype=data.x.dtype,
                device=data.x.device,
            )
            stats = signatures.statistics(data, base, keep, stream)
            values = torch.cat(
                [stats["evidence"], stats["addressee"][..., None]], dim=-1
            ).cpu()
            for w in range(values.shape[0]):
                for j, label in enumerate(labels):
                    rows.append(
                        {
                            "stream": stream,
                            "subset": subset,
                            "statistic": label,
                            "world": w,
                            "value": float(values[w, j]),
                        }
                    )
    return rows


def truths(calibrated, human_data) -> list[tuple[str, simulation.Truth]]:
    """恢复网格、对照和与人类拟合对应的学习者。"""
    # 发信人波动在观测噪声中所占的部分；不含波动时并回 φ
    drift = float(
        np.nanmean(calibrated.persistence / human_data.r.cpu().numpy())
    )
    flat = dataclasses.replace(
        calibrated, persistence=None, phi=calibrated.phi + drift
    )
    out = [
        ("grid", dataclasses.replace(calibrated, c=c, rho=rho))
        for rho in RHO_VALUES
        for c in (C_VALUES if rho == RECOVERY_RHO else C_VALUES[::2])
    ]
    out.append(("null", dataclasses.replace(calibrated, c=0.0, rho=0.0)))
    out.append(("null_flat", dataclasses.replace(flat, c=0.0, rho=0.0)))
    for c in (0.0, 1.0):
        out.append(("flat", dataclasses.replace(flat, c=c, rho=0.1)))
    # ρ、η、φ 取人类数据在 player 设置下该 c 处的剖面最优值
    setting = est.SETTINGS["player"]
    base = est.baselines(human_data, setting)
    prior = est.total_variance(human_data, base)
    ones = torch.ones_like(human_data.x[:, 0])
    for c in (0.0, calibrated.c, 1.0):
        rho, eta, phi, _ = est.fit_at(
            human_data, setting, c, base, prior, ones
        )
        out.append(
            (
                "matched",
                dataclasses.replace(
                    calibrated,
                    c=float(c),
                    rho=float(rho),
                    eta=float(eta),
                    phi=float(phi) - drift,
                ),
            )
        )
    return out


def model_truths(calibrated) -> list[tuple[str, simulation.Truth]]:
    return [
        ("none", dataclasses.replace(calibrated, c=0.0, rho=0.0)),
        ("specific", dataclasses.replace(calibrated, c=0.0, rho=RECOVERY_RHO)),
        ("pooled", dataclasses.replace(calibrated, c=1.0, rho=RECOVERY_RHO)),
        ("partial", dataclasses.replace(calibrated, c=0.5, rho=RECOVERY_RHO)),
    ]


SETTING_COLORS = {
    "early": plot.NEUTRAL,
    "player": plot.BLUE,
    "cell": plot.ORANGE,
}


def _range(values) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    low, high = np.quantile(values, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def recovery_figure(sim: pd.DataFrame, human: pd.DataFrame) -> None:
    """c 的恢复、无学习时的 Λ(c0)，以及开局与开局之后的 Λ(c0)。"""
    plot.setup()
    fig, axes = plot.plt.subplots(1, 3, figsize=(plot.FULL, 1.95))
    fig.subplots_adjust(wspace=0.42)
    whole = sim[sim["subset"] == "all"]

    ax = axes[0]
    grid = whole[
        (whole["kind"] == "grid")
        & np.isclose(whole["truth_rho"], RECOVERY_RHO)
    ]
    for i, (setting, color) in enumerate(SETTING_COLORS.items()):
        rows = grid[grid["setting"] == setting].groupby("truth_c")["c"]
        x = rows.mean().index + (i - 1) * 0.025
        ax.errorbar(
            x,
            rows.mean(),
            rows.std(),
            color=color,
            marker="o",
            linewidth=1.0,
            capsize=0,
            label=setting,
        )
    ax.plot([0, 1], [0, 1], color=plot.AXIS, linestyle=(0, (3, 2)))
    ax.set_title(f"a  recovery of c (rho = {RECOVERY_RHO})")
    ax.set_xlabel("true c")
    ax.set_ylabel("estimated c")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.8))

    ax = axes[1]
    null = whole[whole["kind"] == "null"]
    for i, (setting, color) in enumerate(SETTING_COLORS.items()):
        values = null[null["setting"] == setting]["lambda_c0"]
        jitter = np.linspace(-0.15, 0.15, len(values))
        ax.scatter(i + jitter, values, s=4, color=color, alpha=0.6)
        point = human[
            (human["setting"] == setting) & (human["subset"] == "all")
        ]["lambda_c0"]
        ax.scatter(i, point, marker="D", s=14, color=plot.INK, zorder=3)
        if i == 0:
            plot.label(ax, "human", 0.15, float(point.iloc[0]))
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(range(3), list(SETTING_COLORS))
    ax.set_title("b  no learning: gain of c > 0")
    ax.set_ylabel("log-lik. gain over c = 0")

    ax = axes[2]
    player = sim[(sim["setting"] == "player") & (sim["subset"] != "all")]
    groups = {
        "no\nlearning": player[player["kind"] == "null"],
        "fitted\nc": player[
            (player["kind"] == "matched")
            & (player["truth_c"] > 0)
            & (player["truth_c"] < 1)
        ],
        "c = 1,\nrho = .2": player[
            (player["kind"] == "grid")
            & np.isclose(player["truth_c"], 1)
            & np.isclose(player["truth_rho"], 0.2)
        ],
    }
    for j, (subset, color) in enumerate(
        (("opening", plot.BLUE), ("rest", plot.ORANGE))
    ):
        for i, rows in enumerate(groups.values()):
            mean, low, high = _range(
                rows[rows["subset"] == subset]["lambda_c0"]
            )
            ax.errorbar(
                i + (j - 0.5) * 0.2,
                mean,
                [[mean - low], [high - mean]],
                color=color,
                marker="o",
                capsize=0,
                linewidth=1.0,
                label=subset if i == 0 else None,
            )
        row = human[
            (human["setting"] == "player") & (human["subset"] == subset)
        ]
        value = float(row["lambda_c0"].iloc[0])
        ax.errorbar(
            3 + (j - 0.5) * 0.2,
            value,
            [
                [value - float(row["lambda_c0_low"].iloc[0])],
                [float(row["lambda_c0_high"].iloc[0]) - value],
            ],
            color=color,
            marker="D",
            capsize=0,
            linewidth=1.0,
        )
    ax.set_xticks(range(4), [*groups, "human"])
    ax.tick_params(axis="x", labelsize=6)
    ax.set_title("c  where the gain arises (player FE)")
    ax.set_ylabel("log-lik. gain over c = 0")
    ax.legend(loc="upper left")
    plot.save(fig, "model-recovery")


def signature_figure(sim: pd.DataFrame, human: pd.DataFrame) -> None:
    """经验迁移系数 β_O 按 B 的证据分箱：人类数据与拟合的学习者。"""
    plot.setup()
    fig, axes = plot.plt.subplots(1, 2, figsize=(plot.FULL, 1.95), sharey=True)
    labels = list(signatures.EVIDENCE_LABELS)
    x = np.arange(len(labels))
    whole = human[(human["subset"] == "all") & human["stage"]]

    ax = axes[0]
    for j, (stream, color) in enumerate(
        (
            ("received", plot.BLUE),
            ("unseen", plot.NEUTRAL),
            ("unprompted", plot.ORANGE),
        )
    ):
        rows = whole[whole["stream"] == stream].set_index("statistic")
        rows = rows.loc[labels]
        ax.errorbar(
            x + (j - 1) * 0.18,
            rows["value"],
            [rows["value"] - rows["low"], rows["high"] - rows["value"]],
            color=color,
            marker="o",
            linestyle="none",
            capsize=0,
            linewidth=1.0,
            label=stream,
        )
    ax.axhline(0, color=plot.AXIS, linewidth=0.8)
    ax.set_title("a  human data, three input streams")
    ax.set_ylabel(r"transfer coefficient $\beta_O$")
    ax.set_ylim(-0.17, 0.24)
    ax.legend(loc="upper right", ncol=3)

    ax = axes[1]
    matched = sim[
        (sim["kind"] == "matched")
        & (sim["stream"] == "received")
        & (sim["subset"] == "all")
    ]
    for (c, rows), color in zip(
        matched.groupby("truth_c"), plot.SERIES, strict=True
    ):
        stats = [
            _range(rows[rows["statistic"] == label]["value"])
            for label in labels
        ]
        mean = np.array([s[0] for s in stats])
        ax.fill_between(
            x,
            [s[1] for s in stats],
            [s[2] for s in stats],
            color=color,
            alpha=0.18,
            linewidth=0,
        )
        ax.plot(x, mean, color=color, label=f"learner c = {c:.2f}")
    rows = whole[whole["stream"] == "received"].set_index("statistic")
    rows = rows.loc[labels]
    ax.errorbar(
        x,
        rows["value"],
        [rows["value"] - rows["low"], rows["high"] - rows["value"]],
        color=plot.INK,
        marker="o",
        linestyle="none",
        capsize=0,
        linewidth=1.0,
        label="human",
    )
    ax.axhline(0, color=plot.AXIS, linewidth=0.8)
    ax.set_title("b  learners fitted to the human data")
    ax.legend(loc="upper right", ncol=2)
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.set_xlabel("messages P had received from B")
    plot.save(fig, "model-signatures")


def main() -> None:
    args = parse_args()
    out = output_dir(args.name)
    device = args.device
    messages = Processor().load()
    obs = observations.from_features(messages)
    rep = replay.replay(messages, unseen=True)
    human = est.Data(
        rep,
        torch.as_tensor(obs.x, device=device),
        torch.as_tensor(obs.r, device=device),
    )
    calibrated = simulation.calibrate(human)
    write_json(
        out / "calibration.json",
        {
            "c": calibrated.c,
            "rho": calibrated.rho,
            "eta": calibrated.eta,
            "phi": calibrated.phi,
            "length": calibrated.length,
            "V": dict(zip(obs.names, calibrated.V.tolist(), strict=True)),
            "persistence": dict(
                zip(obs.names, calibrated.persistence.tolist(), strict=True)
            ),
        },
    )

    estimates, sigs = [], []
    for i, (kind, truth) in enumerate(truths(calibrated, human)):
        label = {
            "kind": kind,
            "truth_c": truth.c,
            "truth_rho": truth.rho,
            "persistence": truth.persistence is not None,
        }
        seed = args.seed + 1000 * i
        for start, data in worlds(
            rep, obs.r, truth, args.worlds, seed, device
        ):
            for row in estimate_rows(data, rep):
                row["world"] += start
                estimates.append({**label, **row})
            for row in signature_rows(data, rep):
                row["world"] += start
                sigs.append({**label, **row})
        print(kind, truth.c, round(truth.rho, 3), flush=True)
        write_csv(out / "estimates.csv", estimates)
        write_csv(out / "signatures.csv", sigs)

    scores = []
    for i, (kind, truth) in enumerate(model_truths(calibrated)):
        seed = args.seed + 500_000 + 1000 * i
        for start, data in worlds(
            rep, obs.r, truth, args.model_worlds, seed, device
        ):
            for name in ("player", "cell"):
                setting = est.SETTINGS[name]
                for model in est.MODELS:
                    total = (
                        est.predictive_score(data, setting, model)
                        .sum(-1)
                        .cpu()
                        .numpy()
                    )
                    for w, score in enumerate(total):
                        scores.append(
                            {
                                "truth": kind,
                                "setting": name,
                                "model": model,
                                "world": start + w,
                                "score": float(score),
                            }
                        )
        print("model recovery", kind, flush=True)
        write_csv(out / "model_recovery.csv", pd.DataFrame(scores))
    if not args.no_figure:
        figures(out, OUTPUTS / args.human)


def figures(out, human_dir) -> None:
    recovery_figure(
        read_csv(out / "estimates.csv"), read_csv(human_dir / "estimates.csv")
    )
    signature_figure(
        read_csv(out / "signatures.csv"),
        read_csv(human_dir / "signatures.csv"),
    )


if __name__ == "__main__":
    main()
