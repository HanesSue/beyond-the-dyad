"""在人类数据上拟合层级学习者。

四种控制设置（``docs/03-methods.zh.md``）下分别给出：主估计与整局
重抽样区间、逐局留一的范围、固定 c 或 ρ 的对照模型、未见消息负
对照，以及产出方程只取开局阶段或开局之后的估计；此外有不吸收关系
阶段截距的 ``player`` 对照（``player_nostage``）、留一局的预测对数
似然、记忆衰减 γ 的剖面、逐特征估计、弯撇号 C01 对照、环境相关
c_env、三种输入流上的行为特征（含不吸收关系阶段截距的对照）和发信
人自身的短程波动。
结果写到 ``outputs/<名称>/``。
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

import _plotting as plot
from _output import output_dir, write_csv, write_json
from beyond_the_dyad import descriptives, embeddings, features
from beyond_the_dyad.cognitive import (
    estimation as est,
)
from beyond_the_dyad.cognitive import (
    observations,
    replay,
    signatures,
    simulation,
)
from beyond_the_dyad.diplomacy import Processor

GAMMAS = (1.0, 0.98, 0.95, 0.9, 0.8, 0.6, 0.4, 0.2)
SUBSETS = ("all", "opening", "rest")
STREAMS = ("received", "unseen", "unprompted")
CHUNK = 50  # 重抽样每批的次数，受显存限制
# 不吸收关系阶段截距的对照：首次接触的体裁计入估计
NO_STAGE = {
    "player": est.Setting("full", ("player",), False),
    "cell": est.Setting("full", ("cell",), False),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--observations",
        choices=("features", "embedding"),
        default="features",
        help="遮盖后的风格特征（默认）或编码器主成分",
    )
    parser.add_argument(
        "--encoder", default="cisr", choices=list(embeddings.ENCODERS)
    )
    parser.add_argument("--components", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--name", default="cognitive_model")
    parser.add_argument(
        "--no-figure", action="store_true", help="不重新生成剖面图"
    )
    return parser.parse_args()


def build_observations(messages, args) -> observations.Observations:
    if args.observations == "features":
        return observations.from_features(messages)
    data = embeddings.load(messages, args.encoder, "masked")
    texts = embeddings.texts(messages, "masked")
    return observations.from_embedding(
        messages,
        data.vectors.astype(np.float64),
        args.components,
        descriptives.token_lengths(texts),
        f"{args.encoder}/masked",
    )


def tensor(values, device):
    return torch.as_tensor(values, dtype=torch.float64, device=device)


def subset_mask(rep: replay.Replay, subset: str):
    return {"all": None, "opening": rep.opening, "rest": ~rep.opening}[subset]


def main_fits(data: est.Data, setting: est.Setting, include) -> dict:
    """主估计、对照模型与未见消息。"""
    fit = est.estimate(data, setting, include=include)
    fixed = {
        m: est.estimate(data, setting, model=m, include=include)
        for m in est.MODELS[:3]
    }
    unseen = est.estimate(data, setting, stream="unseen", include=include)
    return {
        **fit.row(),
        "lambda_c0": float(fit.loglik - fit.profile[0]),
        "lambda_c1": float(fit.loglik - fit.profile[-1]),
        "gain_none": float(fit.loglik - fixed["none"].loglik),
        "eta_none": float(fixed["none"].eta),
        "rho_specific": float(fixed["specific"].rho),
        "rho_pooled": float(fixed["pooled"].rho),
        "unseen_c": float(unseen.c),
        "unseen_rho": float(unseen.rho),
        "unseen_lambda_c0": float(unseen.loglik - unseen.profile[0]),
        "real_minus_unseen": float(fit.loglik - unseen.loglik),
        "profile": fit.profile.cpu().numpy(),
        "unseen_profile": unseen.profile.cpu().numpy(),
    }


def resample(data, setting, draws, include) -> pd.DataFrame:
    """每组局权重重估主模型、对照模型和未见消息。"""
    rows = []
    for start in range(0, len(draws), CHUNK):
        w = tensor(draws[start : start + CHUNK], data.x.device)
        fit = est.estimate(data, setting, w, include=include)
        specific = est.estimate(
            data, setting, w, model="specific", include=include
        )
        none = est.estimate(data, setting, w, model="none", include=include)
        unseen = est.estimate(
            data, setting, w, stream="unseen", include=include
        )
        columns = {
            "c": fit.c,
            "rho": fit.rho,
            "eta": fit.eta,
            "lambda_c0": fit.loglik - fit.profile[..., 0],
            "gain_none": fit.loglik - none.loglik,
            "rho_specific": specific.rho,
            "unseen_lambda_c0": unseen.loglik - unseen.profile[..., 0],
            "real_minus_unseen": fit.loglik - unseen.loglik,
        }
        rows.append(
            pd.DataFrame({k: v.cpu().numpy() for k, v in columns.items()})
        )
        torch.cuda.empty_cache()
    return pd.concat(rows, ignore_index=True)


def interval(values) -> tuple[float, float]:
    return tuple(np.nanquantile(np.asarray(values), [0.025, 0.975]).tolist())


def learner_fits(data, rep, draws, loo, device):
    """各设置和观测子集的估计、剖面、重抽样和留一局范围。"""
    estimates, profiles, tables = [], [], []
    held_weights = tensor(loo, device)
    for name, setting in est.SETTINGS.items():
        for subset in ("all",) if name == "early" else SUBSETS:
            include = subset_mask(rep, subset)
            fits = main_fits(data, setting, include)
            boot = resample(data, setting, draws, include)
            held = est.estimate(data, setting, held_weights, include=include)
            row = {k: v for k, v in fits.items() if "profile" not in k}
            for key in boot.columns:
                row[f"{key}_low"], row[f"{key}_high"] = interval(boot[key])
            for key in ("c", "rho"):
                values = getattr(held, key)
                row[f"{key}_loo_min"] = float(values.min())
                row[f"{key}_loo_max"] = float(values.max())
            estimates.append({"setting": name, "subset": subset, **row})
            for c, real, unseen in zip(
                est.C_GRID,
                fits["profile"],
                fits["unseen_profile"],
                strict=True,
            ):
                profiles.append(
                    {
                        "setting": name,
                        "subset": subset,
                        "c": c,
                        "received": real,
                        "unseen": unseen,
                    }
                )
            boot.insert(0, "subset", subset)
            boot.insert(0, "setting", name)
            tables.append(boot)
            print(
                name,
                subset,
                {k: round(v, 3) for k, v in row.items()},
                flush=True,
            )
    for subset in SUBSETS:
        fits = main_fits(data, NO_STAGE["player"], subset_mask(rep, subset))
        row = {k: v for k, v in fits.items() if "profile" not in k}
        estimates.append(
            {"setting": "player_nostage", "subset": subset, **row}
        )
    return estimates, profiles, pd.concat(tables, ignore_index=True)


def predictive_rows(data, rep) -> list[dict]:
    rows = []
    for name, setting in est.SETTINGS.items():
        for model in est.MODELS:
            scores = est.predictive_score(data, setting, model).cpu().numpy()
            for game, score in zip(np.unique(rep.game), scores, strict=True):
                rows.append(
                    {
                        "setting": name,
                        "model": model,
                        "game": int(game),
                        "score": float(score),
                    }
                )
    return rows


def gamma_rows(data) -> list[dict]:
    rows = []
    for name in ("player", "cell"):
        setting = est.SETTINGS[name]
        none = est.estimate(data, setting, model="none")
        for i, gamma in enumerate(GAMMAS):
            for stream in ("received", "unseen"):
                fit = est.estimate(data, setting, gamma_index=i, stream=stream)
                rows.append(
                    {
                        "setting": name,
                        "gamma": gamma,
                        "stream": stream,
                        **fit.row(),
                        "gain_none": float(fit.loglik - none.loglik),
                        "lambda_c0": float(fit.loglik - fit.profile[0]),
                    }
                )
    return rows


def feature_rows(data: est.Data, rep, names, draws) -> list[dict]:
    """逐特征的学习者估计和首次接触的迁移系数 β_O(0)。

    ``player`` 设置另给整局重抽样区间。
    """
    rows = []
    for k, name in enumerate(names):
        sub = data.subset([k])
        prior = est.total_variance(
            sub, est.baselines(sub, est.SETTINGS["player"])
        )
        for setting in ("player", "cell"):
            s = est.SETTINGS[setting]
            for subset in SUBSETS:
                include = subset_mask(rep, subset)
                fits = main_fits(sub, s, include)
                row = {
                    "feature": name,
                    "setting": setting,
                    "subset": subset,
                    "V": float(prior[0]),
                    **{k: v for k, v in fits.items() if "profile" not in k},
                }
                for stream in ("received", "unseen"):
                    key = "first_contact" + (
                        "" if stream == "received" else "_unseen"
                    )
                    point, boot = signature_draws(
                        sub,
                        rep,
                        subset,
                        stream,
                        draws if setting == "player" else [],
                    )
                    row[key] = float(point[0])
                    if setting == "player":
                        row[f"{key}_low"], row[f"{key}_high"] = interval(
                            boot[:, 0]
                        )
                if setting == "player":
                    boot = resample(sub, s, draws, include)
                    for key in ("lambda_c0", "real_minus_unseen", "rho"):
                        row[f"{key}_low"], row[f"{key}_high"] = interval(
                            boot[key]
                        )
                rows.append(row)
    return rows


def control_rows(messages, rep, device) -> list[dict]:
    c01 = observations.from_features(
        messages, ids=(features.CONTROL,), apply_merge=False
    )
    control = est.Data(rep, tensor(c01.x, device), tensor(c01.r, device))
    rows = []
    for name, setting in est.SETTINGS.items():
        fit = est.estimate(control, setting)
        specific = est.estimate(control, setting, model="specific")
        none = est.estimate(control, setting, model="none")
        rows.append(
            {
                "setting": name,
                **fit.row(),
                "rho_specific": float(specific.rho),
                "gain_none": float(fit.loglik - none.loglik),
            }
        )
    return rows


def signature_draws(
    data, rep, subset, stream, draws, setting=est.SETTINGS["cell"]
):
    """行为特征的点估计 (统计量数,) 与每次重抽样的值。

    重抽样的值形状为 (次数, 统计量数)；``draws`` 为空时只算点估计。
    """
    player = est.SETTINGS["player"]
    device = data.x.device
    mask = subset_mask(rep, subset)
    keep = tensor(np.ones(rep.n) if mask is None else mask, device)

    def values(base, weights):
        stats = signatures.statistics(data, base, weights, stream, setting)
        return torch.cat(
            [stats["evidence"], stats["addressee"][..., None]], dim=-1
        )

    point = values(est.baselines(data, player), keep).cpu().numpy()
    boot = []
    for start in range(0, len(draws), CHUNK):
        w = tensor(draws[start : start + CHUNK], device)
        obs_w, player_w = est.unit_weights(data, w)
        base = est.baselines(data, player, player_w)
        boot.append(values(base, obs_w * keep).cpu().numpy())
    width = len(point)
    return point, np.concatenate(boot) if boot else np.zeros((0, width))


def signature_rows(data, rep, draws) -> list[dict]:
    """三种输入流、三个观测子集上的行为特征及整局重抽样区间。

    ``received−unseen`` 是同一组重抽样上实际输入与未见消息之差；
    ``stage`` 为 False 的行不吸收关系阶段截距。
    """
    labels = [*signatures.EVIDENCE_LABELS, "addressee"]
    rows = []
    for stage, setting in (
        (True, est.SETTINGS["cell"]),
        (False, NO_STAGE["cell"]),
    ):
        for subset in SUBSETS:
            point, boot = {}, {}
            for stream in STREAMS:
                point[stream], boot[stream] = signature_draws(
                    data, rep, subset, stream, draws, setting
                )
            point["received−unseen"] = point["received"] - point["unseen"]
            boot["received−unseen"] = boot["received"] - boot["unseen"]
            for stream in point:
                for j, label in enumerate(labels):
                    low, high = interval(boot[stream][:, j])
                    rows.append(
                        {
                            "stage": stage,
                            "stream": stream,
                            "subset": subset,
                            "statistic": label,
                            "value": float(point[stream][j]),
                            "low": low,
                            "high": high,
                        }
                    )
    return rows


def environment(data, draws, device) -> dict:
    """c_env 及其区间，基线取全部消息。"""
    player = est.SETTINGS["player"]
    base = est.baselines(data, player)
    prior = est.total_variance(data, base)
    boot = {"pair": [], "elsewhere": []}
    for start in range(0, len(draws), CHUNK):
        w = tensor(draws[start : start + CHUNK], device)
        _, player_w = est.unit_weights(data, w)
        b = est.baselines(data, player, player_w)
        v = est.total_variance(data, b, player_w)
        for stream in boot:
            boot[stream] += est.environment_correlation(
                data, b, v, stream, player_w
            ).tolist()
    out = {}
    for stream in boot:
        value = est.environment_correlation(data, base, prior, stream)
        out[f"c_env_{stream}"] = float(value)
        low, high = interval(boot[stream])
        out[f"c_env_{stream}_low"], out[f"c_env_{stream}_high"] = low, high
    return out


def profile_figure(profiles: pd.DataFrame) -> None:
    """c 的剖面似然：各子集一栏，以实际输入的最大值为 0。"""
    plot.setup()
    fig, axes = plot.plt.subplots(1, 3, figsize=(plot.FULL, 1.75), sharey=True)
    titles = {
        "all": "a  all messages",
        "opening": "b  opening phase",
        "rest": "c  after the opening",
    }
    for ax, (subset, title) in zip(axes, titles.items(), strict=True):
        for setting, color in (("player", plot.BLUE), ("cell", plot.ORANGE)):
            rows = profiles[
                (profiles["setting"] == setting)
                & (profiles["subset"] == subset)
            ]
            top = rows["received"].max()
            ax.plot(rows["c"], rows["received"] - top, color=color)
            ax.plot(
                rows["c"],
                rows["unseen"] - top,
                color=color,
                linestyle=(0, (3, 2)),
                linewidth=1.0,
            )
        ax.set_title(title)
        ax.set_xlabel("prior correlation c")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("log likelihood vs. best")
    axes[0].set_ylim(-4, 4)
    handles = [
        plot.plt.Line2D([], [], color=plot.BLUE, label="player FE"),
        plot.plt.Line2D([], [], color=plot.ORANGE, label="sender×phase FE"),
        plot.plt.Line2D([], [], color=plot.INK, label="received"),
        plot.plt.Line2D(
            [], [], color=plot.INK, linestyle=(0, (3, 2)), label="unseen"
        ),
    ]
    axes[1].legend(handles=handles, loc="lower right", ncol=2)
    plot.save(fig, "model-profile")


def main() -> None:
    args = parse_args()
    out = output_dir(args.name)
    device = args.device
    messages = Processor().load()
    obs = build_observations(messages, args)
    rep = replay.replay(messages, gammas=GAMMAS, unseen=True)
    data = est.Data(rep, tensor(obs.x, device), tensor(obs.r, device))
    draws = est.game_draws(data.n_games, args.bootstrap, args.seed)
    loo = est.leave_one_out_weights(data.n_games)

    estimates, profiles, boot = learner_fits(data, rep, draws, loo, device)
    write_csv(out / "estimates.csv", estimates)
    write_csv(out / "profile.csv", profiles)
    if not args.no_figure:
        profile_figure(pd.DataFrame(profiles))
    write_csv(out / "bootstrap.csv", boot)
    write_csv(out / "predictive.csv", predictive_rows(data, rep))
    write_csv(out / "gamma.csv", gamma_rows(data))
    write_csv(out / "features.csv", feature_rows(data, rep, obs.names, draws))
    write_csv(out / "control.csv", control_rows(messages, rep, device))
    write_csv(out / "signatures.csv", signature_rows(data, rep, draws))

    # 发信人自身的短程波动，基线取全部消息
    base = est.baselines(data, est.SETTINGS["player"])
    prior = est.total_variance(data, base)
    cov = simulation.own_covariance(
        rep, obs.x, obs.r, base.b.cpu().numpy(), simulation.LAGS
    )
    variance, length = simulation.calibrate_persistence(cov, simulation.LAGS)
    write_csv(
        out / "persistence.csv",
        [
            {"lag": lag, **dict(zip(obs.names, row, strict=True))}
            for lag, row in zip(simulation.LAGS, cov, strict=True)
        ],
    )
    write_json(
        out / "summary.json",
        {
            "observations": obs.source,
            "features": list(obs.names),
            "opening_share": float(rep.opening.mean()),
            "unprompted_share": float(rep.unprompted.mean()),
            **environment(data, draws, device),
            "persistence_length": length,
            "persistence_variance": dict(
                zip(obs.names, variance.tolist(), strict=True)
            ),
            "V": dict(
                zip(obs.names, prior.cpu().numpy().tolist(), strict=True)
            ),
        },
    )


if __name__ == "__main__":
    main()
