"""Diplomacy 上十三个候选机制的留出比较、行为重现与输入替换。

一种风格表示（forms20 或作者文本的 CISR、StyleDistance 向量）一次运行。
每个机制在整局留出的 12 折和留未来的 1 折上拟合，按折的重拟合参数
预测测试目标，计算逐条指标。forms20 另计算跨对象斜率 β：人类值及其
按局聚类的野自助检验、模型预测均值轨迹与 32 次条件重放的 β；并在
固定参数下做两种输入替换：只把主要来源 A 发给 P 的有效坐标换成
该折的训练均值（M1、M9–M13），以及把全部收信换成训练均值（线性
读取输入的机制）。嵌入只做后一种替换。M5 只用于 forms20。
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from _output import output_dir, write_csv, write_json
from beyond_the_dyad import embeddings, forms
from beyond_the_dyad.cognitive import evaluation as ev
from beyond_the_dyad.cognitive import fitting, mechanisms, streams, windows
from beyond_the_dyad.diplomacy import Processor

REPRESENTATIONS = ("forms20", "cisr", "styledistance")
SOURCE_MODELS = ("M1", "M9", "M10", "M11", "M12", "M13")
INPUT_MODELS = ("M3", "M4", "M6", "M7", "M11", "M12", "M13")
CONTROLS = ("M1", "M9", "M10")  # 不读取来信的风格值
ABLATION_METRICS = ("scrps", "smae", "smse", "brier7", "logloss7", "energy")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--representation", choices=REPRESENTATIONS, default="forms20"
    )
    parser.add_argument("--models", nargs="*", default=list(mechanisms.NAMES))
    parser.add_argument("--schemes", nargs="*", default=list(windows.SCHEMES))
    parser.add_argument("--name")
    parser.add_argument("--seed", type=int, default=fitting.SEED)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def load(messages, representation, device):
    """(values, valid, binary, embedding, weights, minimum, axes)。"""
    if representation == "forms20":
        m = forms.matrix(forms.extract(t) for t in messages["messages"])
        valid = m.value_valid
        return (
            m.values,
            valid,
            np.array([f.unit == "message" for f in forms.FORMS]),
            False,
            np.where(valid, m.opportunities, 0).astype(float),
            np.array([f.minimum_opportunities for f in forms.FORMS]),
            list(forms.FORM_IDS),
        )
    vectors = embeddings.load(
        messages, representation, "author", device=device
    )
    _, rows = embeddings.author_rows(messages, representation)
    d = vectors.vectors.shape[1]
    return (
        vectors.vectors.astype(float),
        np.repeat(rows[:, None], d, axis=1),
        np.zeros(d, bool),
        True,
        None,
        None,
        [f"z{j:03d}" for j in range(d)],
    )


def scalar_parameters(parameters: dict) -> dict:
    out = {}
    for k, v in parameters.items():
        if np.ndim(v):
            out[f"{k}_mean"] = float(np.mean(v))
            out[f"{k}_absmax"] = float(np.max(np.abs(v)))
        else:
            out[k] = v
    return out


def main() -> None:
    args = parse_args()
    out = output_dir(args.name or f"mechanisms_{args.representation}")
    torch.manual_seed(args.seed)
    messages = Processor().load()
    win = windows.windows(messages)
    t = win.targets
    values, valid, binary, embedded, weight, minimum, axes = load(
        messages, args.representation, args.device
    )
    data = fitting.data(values, valid, binary, embedded, args.device)
    s = streams.build(
        messages,
        windows.phase(messages),
        data.values,
        data.valid,
        win.players,
        t["row"],
        t["player"],
        embedded,
        args.device,
    )
    models = [m for m in args.models if not (embedded and m == "M5")]
    source = ev.from_source(s, win)
    every = torch.ones_like(source)
    to_source = t["to_source"].to_numpy()
    usable = data.valid.any(1)[t["row"]]
    scorable = t["primary"].to_numpy() & usable
    write_json(
        out / "design.json",
        {
            "representation": args.representation,
            "players": len(win.players),
            "blocks": int(win.players["blocks"].sum()),
            "primary_to_source": int((t["primary"] & to_source).sum()),
            "primary_to_others": int((t["primary"] & ~to_source).sum()),
            "tail": int((~t["primary"]).sum()),
            "scorable_to_source": int((scorable & to_source).sum()),
            "scorable_to_others": int((scorable & ~to_source).sum()),
            "receipts": len(source),
            "receipts_from_source": int(source.sum()),
            "pairs": len(s.pair_target),
            "players_table": win.players,
        },
    )

    index = messages["absolute_message_index"].to_numpy()
    game = messages["game_id"].to_numpy()
    write_csv(
        out / "targets.csv",
        t.assign(
            message_id=[f"g{game[r]}-m{index[r]}" for r in t["row"]],
            game_id=game[t["row"]],
            scorable=scorable,
        ),
    )
    behavior = None
    if not embedded:
        behavior = ev.behavior(messages, win, data.values, weight, minimum)
        real = data.values[t["row"]]
    tables = {
        name: []
        for name in (
            "fits",
            "scores",
            "by_game",
            "by_axis",
            "behavior",
            "human",
            "source_ablation_by_game",
            "source_ablation_behavior",
            "input_ablation_by_game",
            "input_ablation_behavior",
        )
    }
    checks, fit_records = [], []
    (out / "predictions").mkdir(exist_ok=True)
    for scheme in args.schemes:
        folds = windows.folds(messages, win, scheme)
        tested = np.any([f.test for f in folds], axis=0)
        if behavior is not None:
            blocks = np.ones(len(behavior.x), bool)
            if scheme == "leave_future_out":
                blocks = (
                    pd.Series(tested[behavior.block >= 0])
                    .groupby(behavior.block[behavior.block >= 0])
                    .all()
                    .to_numpy()
                )
            human = ev.slopes(behavior, real, blocks)[0]
            n_blocks = ev.counts(behavior, real, blocks)
            y = ev.block_styles(behavior, real)[0]
            for c, scope in enumerate(ev.SCOPES):
                tests = [
                    ev.bootstrap_p(
                        np.where(blocks, behavior.x[:, j], np.nan),
                        y[c][:, j],
                        behavior.game,
                        args.seed + j,
                    )
                    for j in range(len(axes))
                ]
                p = np.array([q for _, q in tests])
                adjusted = ev.holm(p)
                for j, axis in enumerate(axes):
                    tables["human"].append(
                        {
                            "scheme": scheme,
                            "scope": scope,
                            "axis": axis,
                            "beta": human[c, j],
                            "t": tests[j][0],
                            "p": p[j],
                            "holm": adjusted[j],
                            "blocks": n_blocks[c, j],
                        }
                    )
        for model in models:
            start = time.time()
            fits = [
                fitting.fit_fold(model, s, data, f, args.seed + k)
                for k, f in enumerate(folds)
            ]
            for f, ff in zip(folds, fits, strict=True):
                for i, fit in enumerate([*ff.starts, ff.refit]):
                    stage = "refit" if i == len(ff.starts) else f"start{i}"
                    tables["fits"].append(
                        {
                            "scheme": scheme,
                            "model": model,
                            "fold": f.id,
                            "stage": stage,
                            "chosen": i in (ff.chosen, len(ff.starts)),
                            "loss": fit.loss,
                            "validation": ff.validation[i]
                            if i < len(ff.starts)
                            else None,
                            "iterations": fit.iterations,
                            "converged": fit.converged,
                            "boundary": " ".join(fit.boundary),
                            **scalar_parameters(fit.parameters),
                        }
                    )
                fit_records.append(
                    {
                        "scheme": scheme,
                        "model": model,
                        "fold": f.id,
                        "parameters": ff.refit.parameters,
                    }
                )
            mean = ev.predict(model, s, folds, fits)
            save(out, f"{scheme}__{model}", mean)
            table = ev.scores(s, data, win, folds, fits, mean, axes)
            columns = [
                c
                for c in ev.METRICS + ("brier6",)
                if c in table and table[c].notna().any()
            ]
            for scope, part in (
                ("all", table),
                ("to_others", table[~table["to_source"]]),
                ("to_source", table[table["to_source"]]),
            ):
                tables["scores"].append(
                    {
                        "scheme": scheme,
                        "model": model,
                        "scope": scope,
                        "messages": len(part),
                        "games": part["game"].nunique(),
                        **ev.summary(part, columns),
                    }
                )
            by_game = table.groupby("game")[columns].mean().reset_index()
            tables["by_game"].append(
                by_game.assign(scheme=scheme, model=model)
            )
            if not embedded:
                per_axis = [c for c in table if ":" in c]
                means = table.groupby("game")[per_axis].mean().mean()
                for c, value in means.items():
                    kind, axis = c.split(":")
                    tables["by_axis"].append(
                        {
                            "scheme": scheme,
                            "model": model,
                            "axis": axis,
                            "metric": kind,
                            "value": value,
                        }
                    )
                draws = ev.replays(
                    model, s, data, folds, fits, mean, ev.REPLAYS, args.seed
                )
                beta_mean = ev.slopes(behavior, mean, blocks)[0]
                beta_draws = ev.slopes(behavior, draws, blocks)
                for c, scope in enumerate(ev.SCOPES):
                    for j, axis in enumerate(axes):
                        tables["behavior"].append(
                            {
                                "scheme": scheme,
                                "model": model,
                                "scope": scope,
                                "axis": axis,
                                "human": human[c, j],
                                "mean_trajectory": beta_mean[c, j],
                                "replay_mean": np.nanmean(beta_draws[:, c, j]),
                                "replay_low": np.nanpercentile(
                                    beta_draws[:, c, j], 2.5
                                ),
                                "replay_high": np.nanpercentile(
                                    beta_draws[:, c, j], 97.5
                                ),
                            }
                        )
            ablations = []
            if model in SOURCE_MODELS and not embedded:
                ablations.append(("source", source))
            if model in INPUT_MODELS:
                ablations.append(("input", every))
            for kind, replaced in ablations:
                other = ev.predict(model, s, folds, fits, replaced)
                save(out, f"{scheme}__{model}__{kind}", other)
                table_n = ev.scores(s, data, win, folds, fits, other, axes)
                metric_columns = [
                    c
                    for c in (*ABLATION_METRICS, "brier6")
                    if c in table and table[c].notna().any()
                ] + [c for c in table if ":" in c]
                gains = ev.gains(table, table_n, metric_columns)
                tables[f"{kind}_ablation_by_game"].append(
                    gains.assign(scheme=scheme, model=model)
                )
                diff = np.abs(other - mean)[tested]
                check = {
                    "scheme": scheme,
                    "model": model,
                    "ablation": kind,
                    "max_change": float(np.nanmax(diff)),
                    "max_change_to_others": float(
                        np.nanmax(diff[~to_source[tested]])
                    ),
                }
                if kind == "source":
                    check["control"] = (
                        "all"
                        if model in CONTROLS
                        else "to_others"
                        if model == "M12"
                        else None
                    )
                checks.append(check)
                if embedded:
                    continue
                beta_n = ev.slopes(behavior, other, blocks)[0]
                for c, scope in enumerate(ev.SCOPES):
                    for j, axis in enumerate(axes):
                        h = human[c, j]
                        tables[f"{kind}_ablation_behavior"].append(
                            {
                                "scheme": scheme,
                                "model": model,
                                "scope": scope,
                                "axis": axis,
                                "human": h,
                                "real": beta_mean[c, j],
                                "neutral": beta_n[c, j],
                                "gain": abs(beta_n[c, j] - h)
                                - abs(beta_mean[c, j] - h),
                            }
                        )
            print(
                f"{scheme} {model}: {time.time() - start:.0f} s，"
                f"sCRPS {ev.summary(table, ['scrps'])['scrps']:.5f}",
                flush=True,
            )
            write_tables(out, tables, checks, fit_records)
    print(f"结果写入 {out}")


def save(out, name, mean) -> None:
    """测试目标的预测均值，行与 ``targets.csv`` 一致。"""
    np.savez_compressed(
        out / "predictions" / f"{name}.npz", mean=mean.astype(np.float32)
    )


def write_tables(out, tables, checks, fit_records) -> None:
    for name, rows in tables.items():
        if not rows:
            continue
        if isinstance(rows[0], pd.DataFrame):
            frame = pd.concat(rows, ignore_index=True)
        else:
            frame = pd.DataFrame(rows)
        write_csv(out / f"{name}.csv", frame)
        if name.endswith("_by_game"):
            keys = ["scheme", "model", "scope", "metric"]
            summary = ev.gain_summary(frame[keys + list(ev.GAME_COLUMNS)])
            write_csv(out / f"{name.removesuffix('_by_game')}.csv", summary)
    write_json(out / "checks.json", checks)
    (out / "fits.json").write_text(
        json.dumps(
            [
                {
                    **r,
                    "parameters": {
                        k: np.asarray(v).tolist()
                        for k, v in r["parameters"].items()
                    },
                }
                for r in fit_records
            ],
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
