"""在 Diplomacy 的真实收发结构上用已知机制生成 forms20 目标，再拟合。

生成参数取自全部数据上的拟合（默认起点），吸收类机制的 alpha 另设为
已知值。每个生成机制生成若干份数据：P 的目标消息由观察层依次生成，
来信和收件日程保持真实。每份数据上，候选机制在按局分成的 4 折上
拟合，用测试局的复合负对数似然（各局等权）选择机制，同时记录拟合
的参数和生成数据上的跨对象斜率 β。人类数据以 ``human`` 为生成机制，
经过同样的拟合与选择。
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from _output import output_dir, write_csv, write_json
from beyond_the_dyad import forms
from beyond_the_dyad.cognitive import evaluation as ev
from beyond_the_dyad.cognitive import fitting, streams, windows
from beyond_the_dyad.cognitive import mechanisms as mech
from beyond_the_dyad.diplomacy import Processor

# (生成机制, 已知 alpha)；None 表示取全部数据上的拟合值
GENERATORS = (
    ("M1", None),
    ("M9", None),
    ("M10", None),
    ("M11", 0.005),
    ("M11", 0.05),
    ("M12", 0.05),
    ("M13", 0.05),
)
CANDIDATES = ("M1", "M9", "M10", "M11", "M12", "M13")
GROUPS = 4
AXES = ("laughter_message", "terminal_period_message")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="mechanism_recovery")
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--seed", type=int, default=fitting.SEED)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = output_dir(args.name)
    messages = Processor().load()
    win = windows.windows(messages)
    t = win.targets
    m = forms.matrix(forms.extract(text) for text in messages["messages"])
    binary = np.array([f.unit == "message" for f in forms.FORMS])
    data = fitting.data(m.values, m.value_valid, binary, False, args.device)
    phase = windows.phase(messages)

    def build(values):
        return streams.build(
            messages,
            phase,
            values,
            data.valid,
            win.players,
            t["row"],
            t["player"],
            False,
            args.device,
        )

    s = build(data.values)
    weight = np.where(m.value_valid, m.opportunities, 0).astype(float)
    minimum = np.array([f.minimum_opportunities for f in forms.FORMS])
    behavior = ev.behavior(messages, win, data.values, weight, minimum)
    usable = data.valid.any(1)[t["row"]]
    scorable = t["primary"].to_numpy() & usable
    folds = windows.game_groups(messages, win, GROUPS)
    every = np.ones(len(messages), bool)
    ctx = fitting.training_context(
        data.values, data.valid, every, binary, False, args.device
    )
    fitted = {}
    for model in dict.fromkeys(g for g, _ in GENERATORS):
        z0 = fitting.starts(model, ctx, np.random.default_rng(args.seed))[0]
        fitted[model] = fitting.fit(
            model,
            s.select(scorable),
            ctx,
            data.values_t,
            data.valid_t,
            z0,
        ).parameters
    write_json(out / "generators.json", fitted)
    axes = [forms.FORM_IDS.index(a) for a in AXES]
    real = data.values[t["row"]]
    rows, slopes = [], []
    human = ev.slopes(behavior, real)[0]
    game = s.target_game[torch.as_tensor(scorable)].cpu()

    def select(generator, alpha, replicate, streams_, data_) -> None:
        for candidate in CANDIDATES:
            nll, fits = fitting.heldout(
                candidate, streams_, data_, folds, scorable
            )
            score = fitting.game_mean(torch.as_tensor(nll[scorable]), game)
            rows.append(
                {
                    "generator": generator,
                    "alpha": alpha,
                    "replicate": replicate,
                    "candidate": candidate,
                    "nll": score.item(),
                    **{
                        f"fitted_{k}": np.mean([f.parameters[k] for f in fits])
                        for k in fits[0].parameters
                    },
                }
            )

    select("human", None, 0, s, data)
    for model, alpha in GENERATORS:
        params = dict(fitted[model])
        if alpha is not None:
            params["alpha"] = alpha
        theta = fitting.tensors(params, args.device)
        with torch.no_grad():
            mean = mech.means(model, s, ctx, theta)
        for r in range(args.replicates):
            start = time.time()
            seed = args.seed + 100 * r
            generated = (
                ev.generate(model, s, data, ctx, theta, mean, 1, seed)[0]
                .cpu()
                .numpy()
            )
            values = data.values.copy()
            values[t["row"]] = np.where(
                data.valid[t["row"]], generated, np.nan
            )
            sim = fitting.data(values, data.valid, binary, False, args.device)
            sim_s = build(sim.values).with_receipts(s.receipt_values)
            beta = ev.slopes(behavior, values[t["row"]])[0]
            for c, scope in enumerate(ev.SCOPES):
                for j in axes:
                    slopes.append(
                        {
                            "generator": model,
                            "alpha": alpha,
                            "replicate": r,
                            "scope": scope,
                            "axis": forms.FORM_IDS[j],
                            "beta": beta[c, j],
                            "human": human[c, j],
                        }
                    )
            select(model, alpha, r, sim_s, sim)
            print(
                f"{model} alpha={alpha} #{r}: {time.time() - start:.0f} s",
                flush=True,
            )
            write_csv(out / "recovery.csv", rows)
            write_csv(out / "slopes.csv", slopes)
    table = pd.DataFrame(rows).fillna({"alpha": -1})
    keys = ["generator", "alpha", "replicate"]
    best = table.loc[table.groupby(keys)["nll"].idxmin()]
    confusion = (
        best.groupby(["generator", "alpha"])["candidate"]
        .value_counts(normalize=True)
        .rename("share")
        .reset_index()
    )
    confusion["alpha"] = confusion["alpha"].replace(-1, np.nan)
    write_csv(out / "confusion.csv", confusion)
    print(f"结果写入 {out}")


if __name__ == "__main__":
    main()
