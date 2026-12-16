"""十三个候选机制的比较、行为重现、输入替换与恢复检验的图。

读取 ``mechanism_comparison.py``（三种表示）和 ``mechanism_recovery.py``
的结果，图写到 ``docs/assets/figures/``。模型的身份由纵轴位置表示；
颜色只区分留出方式或收件分组，每个系列都有图例。
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import _plotting as plot
from _output import OUTPUTS, read_csv
from beyond_the_dyad.cognitive import mechanisms as mech

MODELS = list(mech.NAMES)
LABEL = {m: f"{m} {mech.NAMES[m]}" for m in MODELS}
SCHEMES = {
    "leave_game_out": "Leave game out",
    "leave_future_out": "Leave future out",
}
SCOPES = {"to_others": "P to other partners", "to_source": "P to source A"}
REPRESENTATIONS = {
    "forms20": "forms20",
    "cisr": "CISR",
    "styledistance": "StyleDistance",
}
AXIS_LABEL = {
    "first_person_singular": "1st sg.",
    "first_person_plural": "1st pl.",
    "second_person": "2nd person",
    "other_pronoun_forms": "other pron.",
    "article_forms": "article",
    "preposition_forms": "preposition",
    "conjunction_forms": "conjunction",
    "auxiliary_word_forms": "auxiliary",
    "quantifier_forms": "quantifier",
    "negation_forms": "negation",
    "exclamation_message": "exclamation",
    "emphatic_punctuation_message": "emphatic !?",
    "ellipsis_message": "ellipsis",
    "terminal_period_message": "final period",
    "question_message": "question",
    "lowercase_starts": "lowercase start",
    "lowercase_i": "lowercase i",
    "contraction_choice": "contraction",
    "laughter_message": "laughter",
    "emoticon_message": "emoticon",
}
DIVERGING = LinearSegmentedColormap.from_list(
    "diverging", ["#ec4647", "#efefef", "#257de0"]
)
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "sequential", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in REPRESENTATIONS:
        parser.add_argument(f"--{name}", default=f"mechanisms_{name}")
    parser.add_argument("--recovery", default="mechanism_recovery")
    return parser.parse_args()


def rows(ax, labels) -> np.ndarray:
    y = np.arange(len(labels))
    ax.set_yticks(y, labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    return y


def zero(ax) -> None:
    ax.axvline(0, color=plot.INK_SECONDARY, lw=0.6, ls="--", zorder=1)


def below(fig, *axes) -> None:
    """各 ``axes`` 的图例合并放在整张图下方，一行排开。"""
    pairs = [ax.get_legend_handles_labels() for ax in axes]
    handles = [h for hs, _ in pairs for h in hs]
    labels = [lab for _, ls in pairs for lab in ls]
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels))


def scores(dirs) -> None:
    """各表示下相对 M1 的 sCRPS 差（逐局与各局等权的平均）。"""
    fig, axes = plt.subplots(
        1, 3, figsize=(plot.FULL, 3.0), sharey=True, constrained_layout=True
    )
    for ax, (rep, folder) in zip(axes, dirs.items(), strict=True):
        table = read_csv(folder / "scores.csv").query("scope == 'all'")
        games = read_csv(folder / "by_game.csv")
        y = rows(ax, [LABEL[m] for m in MODELS])
        for k, (scheme, name) in enumerate(SCHEMES.items()):
            part = table[table["scheme"] == scheme].set_index("model")
            base = part.loc["M1", "scrps"]
            g = games[games["scheme"] == scheme]
            ref = g[g["model"] == "M1"].set_index("game")["scrps"]
            for i, model in enumerate(MODELS):
                if model not in part.index:
                    continue
                if scheme == "leave_game_out":
                    d = g[g["model"] == model].set_index("game")["scrps"]
                    ax.scatter(
                        1e3 * (d - ref.reindex(d.index)),
                        np.full(len(d), i),
                        s=6,
                        color=plot.NEUTRAL,
                        alpha=0.6,
                        lw=0,
                        zorder=2,
                        label="Game" if i == 0 else None,
                    )
                ax.scatter(
                    1e3 * (part.loc[model, "scrps"] - base),
                    y[i] + (0.18 if k else 0),
                    s=16,
                    color=plot.SERIES[k],
                    marker="D" if k == 0 else "o",
                    zorder=3,
                    label=name if i == 1 else None,
                )
        zero(ax)
        ax.set_title(REPRESENTATIONS[rep])
        ax.set_xlabel("sCRPS − M1 (×10⁻³)")
    below(fig, axes[0])
    plot.save(fig, "mechanism-scores")


def behavior_heatmap(folder) -> None:
    """各模型预测均值轨迹的 β 与人类 β 之差（整局留出）。"""
    table = read_csv(folder / "behavior.csv").query(
        "scheme == 'leave_game_out'"
    )
    human = read_csv(folder / "human.csv").query("scheme == 'leave_game_out'")
    axes_order = list(AXIS_LABEL)
    fig, axs = plt.subplots(
        1, 2, figsize=(plot.FULL, 3.4), sharey=True, constrained_layout=True
    )
    limit = 0.6
    for ax, scope in zip(axs, SCOPES, strict=True):
        part = table[table["scope"] == scope]
        grid = part.pivot(
            index="model", columns="axis", values="mean_trajectory"
        )
        grid = grid.reindex(index=MODELS, columns=axes_order)
        h = human[human["scope"] == scope].set_index("axis")["beta"]
        diff = grid - h.reindex(axes_order).to_numpy()
        image = ax.imshow(
            diff.to_numpy(),
            cmap=DIVERGING.reversed(),
            vmin=-limit,
            vmax=limit,
            aspect="auto",
        )
        ax.set_xticks(
            range(len(axes_order)),
            [AXIS_LABEL[a] for a in axes_order],
            rotation=90,
        )
        rows(ax, [LABEL[m] for m in MODELS])
        ax.grid(False)
        ax.set_title(SCOPES[scope])
    bar = fig.colorbar(image, ax=axs, shrink=0.8, pad=0.01)
    bar.set_label("Model β − human β")
    plot.save(fig, "mechanism-behavior")


def slopes(folder) -> None:
    """笑声与单句点结尾的跨对象 β：人类值、模型预测均值轨迹和 32 次
    条件重放的均值与 95% 范围。"""
    table = read_csv(folder / "behavior.csv").query(
        "scheme == 'leave_game_out' and scope == 'to_others'"
    )
    fig, axs = plt.subplots(
        1, 2, figsize=(plot.FULL, 3.0), sharey=True, constrained_layout=True
    )
    for ax, axis in zip(
        axs, ("laughter_message", "terminal_period_message"), strict=True
    ):
        part = table[table["axis"] == axis].set_index("model").loc[MODELS]
        y = rows(ax, [LABEL[m] for m in MODELS])
        ax.hlines(
            y,
            part["replay_low"],
            part["replay_high"],
            color=plot.NEUTRAL,
            lw=1.2,
            label="Replay 95% range",
        )
        ax.scatter(
            part["replay_mean"], y, s=14, color=plot.BLUE, label="Replay mean"
        )
        ax.scatter(
            part["mean_trajectory"],
            y,
            s=18,
            marker="x",
            color=plot.ORANGE,
            label="Mean trajectory",
            zorder=3,
        )
        ax.axvline(
            part["human"].iloc[0],
            color=plot.INK,
            lw=0.8,
            ls="--",
            label="Human",
        )
        ax.set_title(AXIS_LABEL[axis])
        ax.set_xlabel("Cross-partner slope β (P to other partners)")
    below(fig, axs[0])
    plot.save(fig, "mechanism-slopes")


def human(folder) -> None:
    """人类 β 与不读取输入的 M9 的 β（整局留出）。"""
    h = read_csv(folder / "human.csv").query("scheme == 'leave_game_out'")
    m9 = read_csv(folder / "behavior.csv").query(
        "scheme == 'leave_game_out' and model == 'M9'"
    )
    axes_order = list(AXIS_LABEL)
    fig, axs = plt.subplots(
        1, 2, figsize=(plot.FULL, 3.2), sharey=True, constrained_layout=True
    )
    for ax, scope in zip(axs, SCOPES, strict=True):
        part = h[h["scope"] == scope].set_index("axis").loc[axes_order]
        ref = m9[m9["scope"] == scope].set_index("axis").loc[axes_order]
        y = rows(ax, [AXIS_LABEL[a] for a in axes_order])
        ax.hlines(
            y,
            ref["replay_low"],
            ref["replay_high"],
            color=plot.NEUTRAL,
            lw=1.2,
            label="M9 replay 95% range",
        )
        ax.scatter(
            ref["mean_trajectory"],
            y,
            s=14,
            marker="x",
            color=plot.ORANGE,
            label="M9 mean trajectory",
        )
        strong = part["p"] < 0.05
        ax.scatter(
            part["beta"][~strong],
            y[~strong.to_numpy()],
            s=16,
            facecolors="white",
            edgecolors=plot.BLUE,
            label="Human, one-sided p ≥ .05",
            zorder=3,
        )
        ax.scatter(
            part["beta"][strong],
            y[strong.to_numpy()],
            s=16,
            color=plot.BLUE,
            label="Human, one-sided p < .05",
            zorder=3,
        )
        zero(ax)
        ax.set_title(SCOPES[scope])
        ax.set_xlabel("Cross-partner slope β")
    below(fig, axs[1])
    plot.save(fig, "mechanism-human-slopes")


def source(folder) -> None:
    """只替换 A 的输入：七项 Brier 分的增益和两项 β 的行为增益。"""
    games = read_csv(folder / "source_ablation_by_game.csv").query(
        "scheme == 'leave_game_out' and metric == 'brier7'"
    )
    summary = read_csv(folder / "source_ablation.csv").query(
        "scheme == 'leave_game_out' and metric == 'brier7'"
    )
    gains = read_csv(folder / "source_ablation_behavior.csv").query(
        "scheme == 'leave_game_out'"
    )
    models = ["M1", "M9", "M10", "M11", "M12", "M13"]
    fig, axs = plt.subplots(
        1,
        3,
        figsize=(plot.FULL, 2.6),
        sharey=True,
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.6, 1, 1]},
    )
    ax = axs[0]
    y = rows(ax, [LABEL[m] for m in models])
    for k, scope in enumerate(SCOPES):
        offset = 0.18 * k
        g = games[games["scope"] == scope]
        s = summary[summary["scope"] == scope].set_index("model")
        for i, model in enumerate(models):
            d = g[g["model"] == model]["gain"]
            ax.scatter(
                1e4 * d,
                np.full(len(d), i + offset),
                s=6,
                color=plot.SERIES[k],
                alpha=0.35,
                lw=0,
            )
            ax.scatter(
                1e4 * s.loc[model, "gain"],
                i + offset,
                s=18,
                marker="D",
                color=plot.SERIES[k],
                label=SCOPES[scope] if i == 0 else None,
                zorder=3,
            )
    zero(ax)
    ax.set_xlabel("Brier7 gain Δ ×10⁻⁴")
    ax.set_title("Held-out prediction")
    for ax, axis in zip(
        axs[1:], ("laughter_message", "terminal_period_message"), strict=True
    ):
        for k, scope in enumerate(SCOPES):
            part = gains[(gains["axis"] == axis) & (gains["scope"] == scope)]
            part = part.set_index("model").loc[models]
            ax.scatter(
                1e3 * part["gain"],
                y + 0.18 * k,
                s=16,
                marker="D",
                color=plot.SERIES[k],
            )
        zero(ax)
        ax.set_title(f"β, {AXIS_LABEL[axis]}")
        ax.set_xlabel("Behavior gain D ×10⁻³")
    below(fig, axs[0])
    plot.save(fig, "source-ablation")


def inputs(dirs) -> None:
    """全部收信换成训练均值：sCRPS 的增益（整局留出）。"""
    models = ["M3", "M4", "M6", "M7", "M11", "M12", "M13"]
    fig, axs = plt.subplots(
        1, 3, figsize=(plot.FULL, 2.6), sharey=True, constrained_layout=True
    )
    for ax, (rep, folder) in zip(axs, dirs.items(), strict=True):
        games = read_csv(folder / "input_ablation_by_game.csv").query(
            "scheme == 'leave_game_out' and metric == 'scrps'"
        )
        rows(ax, [LABEL[m] for m in models])
        for k, scope in enumerate(SCOPES):
            g = games[games["scope"] == scope]
            for i, model in enumerate(models):
                d = g[g["model"] == model]["gain"]
                ax.scatter(
                    1e4 * d,
                    np.full(len(d), i + 0.18 * k),
                    s=6,
                    color=plot.SERIES[k],
                    alpha=0.35,
                    lw=0,
                )
                ax.scatter(
                    1e4 * d.mean(),
                    i + 0.18 * k,
                    s=18,
                    marker="D",
                    color=plot.SERIES[k],
                    label=SCOPES[scope] if i == 0 else None,
                    zorder=3,
                )
        zero(ax)
        ax.set_title(REPRESENTATIONS[rep])
        ax.set_xlabel("sCRPS gain Δ ×10⁻⁴")
    below(fig, axs[0])
    plot.save(fig, "input-ablation")


def parameters(folder) -> None:
    """整局留出各折重拟合的 alpha 与 s（forms20）。"""
    fits = read_csv(folder / "fits.csv").query(
        "scheme == 'leave_game_out' and stage == 'refit'"
    )
    panels = (
        ("alpha", ["M3", "M4", "M6", "M11", "M12", "M13"]),
        ("s", ["M9", "M10", "M11", "M12", "M13"]),
        ("w", ["M3", "M4", "M5", "M6", "M7"]),
    )
    fig, axs = plt.subplots(
        1, 3, figsize=(plot.FULL, 2.4), constrained_layout=True
    )
    for ax, (name, models) in zip(axs, panels, strict=True):
        rows(ax, [LABEL[m] for m in models])
        for i, model in enumerate(models):
            v = fits.loc[fits["model"] == model, name].to_numpy()
            ax.scatter(
                v,
                np.full(len(v), i),
                s=8,
                color=plot.BLUE,
                alpha=0.6,
                lw=0,
            )
            ax.scatter(
                np.median(v), i, s=22, marker="|", color=plot.INK, lw=1.2
            )
        if name == "alpha":
            ax.set_xscale("symlog", linthresh=1e-3)
        ax.set_xlabel(name)
        ax.set_title(f"Refit {name}, 12 folds")
    plot.save(fig, "mechanism-parameters")


def recovery(folder) -> None:
    """生成数据上的机制选择与参数恢复。"""
    confusion = read_csv(folder / "confusion.csv")
    table = read_csv(folder / "recovery.csv")
    slopes_ = read_csv(folder / "slopes.csv").query("scope == 'to_others'")

    def name(row):
        if row["generator"] == "human":
            return "Human data"
        a = row["alpha"]
        return row["generator"] + ("" if np.isnan(a) else f" α={a:g}")

    confusion["label"] = confusion.apply(name, axis=1)
    table["label"] = table.apply(name, axis=1)
    slopes_["label"] = slopes_.apply(name, axis=1)
    generators = list(dict.fromkeys(table["label"]))
    candidates = list(dict.fromkeys(table["candidate"]))
    grid = (
        confusion.pivot(index="label", columns="candidate", values="share")
        .reindex(index=generators, columns=candidates)
        .fillna(0)
    )
    fig, axs = plt.subplots(
        1,
        3,
        figsize=(plot.FULL, 2.7),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.3, 1, 1]},
    )
    ax = axs[0]
    ax.imshow(grid.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
    for i in range(len(generators)):
        for j in range(len(candidates)):
            v = grid.iloc[i, j]
            if v > 0:
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if v > 0.5 else plot.INK,
                )
    ax.set_xticks(range(len(candidates)), candidates)
    rows(ax, generators)
    ax.grid(False)
    ax.set_xlabel("Selected by held-out likelihood")
    ax.set_title("Model recovery")
    ax = axs[1]
    part = table[table["candidate"] == table["generator"]]
    part = part[part["generator"].isin(list(mech.TRANSFER))]
    people = table[
        (table["generator"] == "human")
        & table["candidate"].isin(list(mech.TRANSFER))
    ]
    labels = ["Human data", *dict.fromkeys(part["label"])]
    rows(ax, labels)
    order = {lab: i for i, lab in enumerate(labels)}
    ax.scatter(
        people["fitted_alpha"],
        [order["Human data"]] * len(people),
        s=16,
        marker="D",
        color=plot.ORANGE,
        label="Human data",
    )
    ax.scatter(
        part["fitted_alpha"],
        part["label"].map(order),
        s=12,
        color=plot.BLUE,
        label="Generated data",
    )
    truth = part.drop_duplicates("label")
    ax.scatter(
        truth["alpha"],
        truth["label"].map(order),
        s=40,
        marker="|",
        color=plot.INK,
        label="True α",
    )
    ax.set_xscale("log")
    ticks = [0.0005, 0.005, 0.05]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Fitted α (own candidate)")
    ax.set_title("Parameter recovery")
    ax = axs[2]
    lab = slopes_[slopes_["axis"] == "laughter_message"]
    rows(ax, generators)
    order = {g: i for i, g in enumerate(generators)}
    ax.scatter(
        lab["beta"],
        lab["label"].map(order),
        s=12,
        color=plot.BLUE,
    )
    ax.scatter(
        lab["human"].iloc[0],
        order["Human data"],
        s=16,
        marker="D",
        color=plot.ORANGE,
    )
    ax.axvline(lab["human"].iloc[0], color=plot.INK, lw=0.6, ls="--")
    ax.set_xlabel("Laughter β")
    ax.set_title("Cross-partner slope")
    below(fig, axs[1])
    plot.save(fig, "mechanism-recovery")


def main() -> None:
    args = parse_args()
    plot.setup()
    dirs = {rep: OUTPUTS / getattr(args, rep) for rep in REPRESENTATIONS}
    forms20 = dirs["forms20"]
    scores(dirs)
    behavior_heatmap(forms20)
    slopes(forms20)
    human(forms20)
    source(forms20)
    inputs(dirs)
    parameters(forms20)
    recovery(OUTPUTS / args.recovery)
    print(f"图写入 {plot.FIGURES}")


if __name__ == "__main__":
    main()
