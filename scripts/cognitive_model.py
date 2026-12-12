"""在一份语料的人类数据上拟合层级学习者并计算行为特征。

四种控制设置（``docs/03-methods.zh.md`` 第 3 节）下分别给出：四个
模型（不学习、伙伴特异、完全汇聚、部分汇聚）的估计与 c 的剖面，
未见消息和未受提示消息两种输入流，按单位重抽样的区间和留出一折的
预测对数似然；此外有记忆衰减 γ 的剖面、逐特征（含负对照 C01）的
估计与行为特征，以及全部行为特征及其重抽样区间。结果写到
``outputs/<名称>/``。
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from _output import output_dir, write_csv, write_json
from beyond_the_dyad import corpus, features
from beyond_the_dyad.cognitive import estimation as est
from beyond_the_dyad.cognitive import observations, replay, signatures

GAMMAS = (1.0, 0.99, 0.97, 0.95, 0.9, 0.8, 0.6, 0.4)
# 负对照：弯撇号 C01 由输入设备决定。Enron 的正文导出时撇号都是
# 直撇号，C01 没有变异，只用于 Diplomacy
CONTROLS = {"diplomacy": (features.CONTROL,), "enron": ()}
# 行为特征和逐特征估计使用的设置
COMPARED = ("person", "pair", "drift")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", choices=corpus.LOADERS, default="enron")
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument(
        "--chunk", type=int, default=8, help="每批重抽样的次数，受显存限制"
    )
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--name")
    return parser.parse_args()


def load(name: str, device, gammas=(1.0,)):
    """语料、人类数据和观测。"""
    source = corpus.load(name)
    obs = observations.from_features(source)
    rep = replay.replay(source, gammas)
    human = est.Data(
        rep,
        torch.as_tensor(obs.x, device=device),
        torch.as_tensor(obs.r, device=device),
    )
    return source, human, obs


def interval(values) -> tuple[float, float]:
    return tuple(np.nanquantile(np.asarray(values), [0.025, 0.975]).tolist())


def learner_fits(data: est.Data):
    """每个设置、模型和输入流的估计，以及部分汇聚的剖面。"""
    rows, profiles = [], []
    for setting_name, setting in est.SETTINGS.items():
        fits = {m: est.estimate(data, setting, model=m) for m in est.MODELS}
        for stream in replay.STREAMS[1:]:
            fits[stream] = est.estimate(data, setting, stream=stream)
        partial = fits["partial"]
        for key, fit in fits.items():
            row = {"setting": setting_name, "fit": key, **fit.row()}
            row["V_mean"] = float(fit.V.mean())
            row["gain_none"] = row["loglik"] - float(fits["none"].loglik)
            if fit.profile is not None:
                row["lambda_c0"] = float(fit.loglik - fit.profile[0])
                row["lambda_c1"] = float(fit.loglik - fit.profile[-1])
                stream = "received" if key == "partial" else key
                for c, value in zip(
                    est.C_GRID, fit.profile.tolist(), strict=True
                ):
                    profiles.append(
                        {
                            "setting": setting_name,
                            "stream": stream,
                            "c": c,
                            "loglik": value,
                        }
                    )
            rows.append(row)
        print(
            setting_name,
            {k: round(v, 3) for k, v in partial.row().items()},
            "gain over none",
            round(float(partial.loglik - fits["none"].loglik), 1),
            "over specific",
            round(float(partial.loglik - fits["specific"].loglik), 1),
            "over unseen",
            round(float(partial.loglik - fits["unseen"].loglik), 1),
            flush=True,
        )
    return pd.DataFrame(rows), pd.DataFrame(profiles)


def resample(data: est.Data, draws, chunk) -> pd.DataFrame:
    """每组单位权重下各设置的部分汇聚、伙伴特异和不学习模型。"""
    tables = []
    for setting_name, setting in est.SETTINGS.items():
        for start in range(0, len(draws), chunk):
            w = data.tensor(draws[start : start + chunk])
            fit = est.estimate(data, setting, w)
            specific = est.estimate(data, setting, w, model="specific")
            none = est.estimate(data, setting, w, model="none")
            columns = {
                "c": fit.c,
                "rho": fit.rho,
                "lambda_c0": fit.loglik - fit.profile[..., 0],
                "gain_none": fit.loglik - none.loglik,
                "gain_specific": fit.loglik - specific.loglik,
                "rho_specific": specific.rho,
            }
            table = pd.DataFrame(
                {k: v.cpu().numpy() for k, v in columns.items()}
            )
            table.insert(0, "setting", setting_name)
            tables.append(table)
            torch.cuda.empty_cache()
        print("resampled", setting_name, flush=True)
    return pd.concat(tables, ignore_index=True)


def scores(data: est.Data) -> pd.DataFrame:
    rows = []
    for setting_name, setting in est.SETTINGS.items():
        for model in est.MODELS:
            values = est.predictive_score(data, setting, model)
            for fold, value in enumerate(values.tolist()):
                rows.append(
                    {
                        "setting": setting_name,
                        "model": model,
                        "fold": fold,
                        "score": value,
                    }
                )
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def gamma_profile(name: str, device) -> pd.DataFrame:
    _, data, _ = load(name, device, GAMMAS)
    rows = []
    for setting_name in ("person", "pair"):
        setting = est.SETTINGS[setting_name]
        _, fits = est.estimate_gamma(data, setting)
        none = est.estimate(data, setting, model="none")
        for gamma, fit in zip(GAMMAS, fits, strict=True):
            rows.append(
                {
                    "setting": setting_name,
                    "gamma": gamma,
                    **fit.row(),
                    "gain_none": float(fit.loglik - none.loglik),
                }
            )
    return pd.DataFrame(rows)


def per_feature(items, nb) -> pd.DataFrame:
    """每项特征（以及负对照 C01）单独的拟合和行为特征。"""
    specs = {k: signatures.SPECIFICATIONS[k] for k in ("lead", "evidence")}
    rows = []
    for feature, sub in items:
        obs_w, person_w = est.unit_weights(sub)
        base = est.baselines(sub, obs_w, person_w)
        for setting_name in COMPARED:
            setting = est.SETTINGS[setting_name]
            fit = est.estimate(sub, setting)
            none = est.estimate(sub, setting, model="none")
            specific = est.estimate(sub, setting, model="specific")
            stats = signatures.statistics(
                sub, base.b, nb, obs_w, setting, specs
            )
            rows.append(
                {
                    "feature": feature,
                    "setting": setting_name,
                    **fit.row(),
                    "gain_none": float(fit.loglik - none.loglik),
                    "gain_specific": float(fit.loglik - specific.loglik),
                    "O": float(stats["lead"]["O"]),
                    "lead": float(stats["lead"]["lead"]),
                    "O_first": float(stats["evidence"]["O|0"]),
                }
            )
    return pd.DataFrame(rows)


DIFFERENCES = (
    ("lead", "O", "lead"),
    ("unseen", "seen", "unseen"),
    ("evidence_lead", "O|0", "lead|0"),
)


def human_signatures(data: est.Data, draws, chunk) -> pd.DataFrame:
    """各设置下的行为特征：点估计与按单位重抽样的区间。

    另给出对照之差（O − lead，seen − unseen，首次接触时的 O − lead）
    的区间。
    """
    nb = signatures.neighbors(data.rep)
    rows = []
    for setting_name in COMPARED:
        setting = est.SETTINGS[setting_name]
        obs_w, person_w = est.unit_weights(data)
        base = est.baselines(data, obs_w, person_w)
        point = signatures.statistics(data, base.b, nb, obs_w, setting)
        boot = {}
        for start in range(0, len(draws), chunk):
            w = data.tensor(draws[start : start + chunk])
            obs_w, person_w = est.unit_weights(data, w)
            base = est.baselines(data, obs_w, person_w)
            stats = signatures.statistics(data, base.b, nb, obs_w, setting)
            for spec, values in stats.items():
                for regressor, beta in values.items():
                    boot.setdefault((spec, regressor), []).append(
                        beta.cpu().numpy()
                    )
            torch.cuda.empty_cache()
        boot = {k: np.concatenate(v) for k, v in boot.items()}
        estimates = {
            (spec, regressor): (float(beta), boot[(spec, regressor)])
            for spec, values in point.items()
            for regressor, beta in values.items()
        }
        for spec, a, b in DIFFERENCES:
            estimates[(spec, f"{a}-{b}")] = (
                estimates[(spec, a)][0] - estimates[(spec, b)][0],
                boot[(spec, a)] - boot[(spec, b)],
            )
        for (spec, regressor), (value, values) in estimates.items():
            low, high = interval(values)
            rows.append(
                {
                    "setting": setting_name,
                    "specification": spec,
                    "regressor": regressor,
                    "estimate": value,
                    "low": low,
                    "high": high,
                    "se": float(np.nanstd(values)),
                }
            )
        print("signatures", setting_name, flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    out = output_dir(args.name or f"cognitive_model_{args.corpus}")
    source, data, obs = load(args.corpus, args.device)
    draws = est.cluster_draws(data.n_clusters, args.bootstrap, args.seed)

    fits, profiles = learner_fits(data)
    write_csv(out / "fits.csv", fits)
    write_csv(out / "profiles.csv", profiles)
    signature_table = human_signatures(data, draws, args.chunk)
    write_csv(out / "signatures.csv", signature_table)
    folds = scores(data)
    write_csv(out / "scores.csv", folds)
    boot = resample(data, draws, args.chunk)
    write_csv(out / "bootstrap.csv", boot)
    items = [(n, data.subset([k])) for k, n in enumerate(obs.names)]
    for control_id in CONTROLS[args.corpus]:
        control = observations.from_features(
            source, (control_id,), apply_merge=False
        )
        items.append(
            (
                control_id,
                est.Data(
                    data.rep, data.tensor(control.x), data.tensor(control.r)
                ),
            )
        )
    nb = signatures.neighbors(data.rep)
    write_csv(out / "per_feature.csv", per_feature(items, nb))
    del data
    torch.cuda.empty_cache()
    write_csv(out / "gamma.csv", gamma_profile(args.corpus, args.device))

    summary = {"corpus": args.corpus, "features": list(obs.names)}
    for setting_name, group in boot.groupby("setting"):
        summary[setting_name] = {
            column: interval(group[column])
            for column in group.columns
            if column != "setting"
        }
    totals = folds.groupby(["setting", "model"])["score"].sum()
    summary["held_out"] = {
        s: {m: float(totals[s, m]) for m in est.MODELS} for s in est.SETTINGS
    }
    summary["arguments"] = vars(args)
    write_json(out / "summary.json", summary)
    print(f"结果在 {out}")


if __name__ == "__main__":
    main()
