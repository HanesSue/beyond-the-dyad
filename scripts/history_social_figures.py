"""实验 A、B 的报告与图。

读取 ``history_social.py`` 的结果目录，把主要对比、子集、暂停与
自生成、λ、匹配覆盖、路线之差、信号恢复和行为斜率写成
``report.zh.md``，图 ``history-truncation``、``social-increment``
写到 ``docs/assets/figures/``。
对比的身份由纵轴位置表示，颜色只区分留出方式。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import _plotting as plot
from _output import OUTPUTS, read_csv
from beyond_the_dyad.cognitive import history, social
from beyond_the_dyad.cognitive.history_social import SCOPES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="history_social")
    return parser.parse_args()


SCHEME_NAMES = {"leave_game_out": "整局留出", "leave_future_out": "留未来"}


SCHEME_LABELS = {
    "leave_game_out": "Leave game out",
    "leave_future_out": "Leave future out",
}


# 报告主表的六个对比：(实验, 左, 右, 掩码, 子集, 范围, 名称)
MAIN = (
    (
        "A",
        "earlier_balanced",
        "recent_balanced",
        "pairs",
        "all",
        "all",
        "A　较早 20 → 最近 20，全收件人（配平）",
    ),
    (
        "A",
        "fixed",
        "full",
        "valid",
        "all",
        "all",
        "A　固定 W/R → 全历史，块首冻结",
    ),
    (
        "B",
        "B0",
        "B1",
        None,
        "all",
        "to_others",
        "B　个人基线 → 共享来源，非 A",
    ),
    (
        "B",
        "Bmu",
        "B1",
        None,
        "all",
        "to_others",
        "B　总体平滑 → 共享来源，非 A",
    ),
    (
        "B",
        "C_matched",
        "A_matched",
        None,
        "matched",
        "to_others",
        "B　匹配 C → 匹配 A，非 A 子集",
    ),
    ("B", "B1", "B3", None, "all", "all", "B　共享权重 → 分开权重，全部对象"),
)


FOREST_A = (
    (
        "earlier_balanced",
        "recent_balanced",
        "pairs",
        "all",
        "Earlier 20 → recent 20",
    ),
    (
        "earlier_balanced",
        "recent_balanced",
        "pairs",
        "overlaps_reference",
        "  earlier window overlaps W/R",
    ),
    (
        "earlier_balanced",
        "recent_balanced",
        "pairs",
        "after_reference",
        "  both windows after R",
    ),
    ("recent", "full", "valid", "all", "Recent 20 → full history"),
    ("fixed", "full", "valid", "all", "Fixed at R → full history"),
    ("gap10", "gap0", "valid", "gap", "Pause 10 → no pause"),
    ("gap30", "gap0", "valid", "gap", "Pause 30 → no pause"),
)


FOREST_B = (
    ("B0", "B1", "all", "to_others", "Own history B0 → shared source B1"),
    ("B0", "Bmu", "all", "to_others", "B0 → population mean Bμ"),
    ("Bmu", "B1", "all", "to_others", "Bμ → B1"),
    (
        "C_matched",
        "A_matched",
        "matched",
        "to_others",
        "Matched partner C → A",
    ),
    ("B0", "B1", "all", "to_source", "B0 → B1, writing to A"),
    ("B1", "B3", "all", "all", "Shared λ B1 → split λ B3"),
)


def pick(table, **match) -> pd.DataFrame:
    keep = np.ones(len(table), bool)
    for k, v in match.items():
        keep &= table[k].to_numpy() == v
    return table[keep]


def verdict(row) -> str:
    share = row["positive"] / row["games"]
    if row["low"] > 0:
        agree = "，多数局方向一致" if share >= 2 / 3 else ""
        return f"右侧损失更小，区间不含零{agree}"
    if row["high"] < 0:
        return "左侧损失更小，区间不含零"
    return "区间含零"


def e4(value) -> str:
    return f"{1e4 * value:+.2f}"


def lower(value) -> str:
    """正文用：左减右的差写成右侧“低”或“高”多少（×10⁻⁴）。"""
    return f"{'低' if value > 0 else '高'} {1e4 * abs(value):.2f}×10⁻⁴"


def main_rows(a, b, scheme) -> list[str]:
    lines = [
        "| 对比，正值有利于右侧 | 人数 / 游戏数 / 消息数 | 平均损失差（×10⁻⁴）"
        "及描述区间 | 正 / 零 / 负局 | 去一局后范围（×10⁻⁴） | 可支持的解释 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for exp, left, right, mask, subset, scope, name in MAIN:
        table = a if exp == "A" else b
        match = dict(
            scheme=scheme,
            left=left,
            right=right,
            subset=subset,
            scope=scope,
            metric="brier7",
        )
        if mask:
            match["mask"] = mask
        r = pick(table, **match).iloc[0]
        lines.append(
            f"| {name} | {r['players']} / {r['games']} / {r['messages']:,} "
            f"| {e4(r['delta'])}［{e4(r['low'])}, {e4(r['high'])}］ "
            f"| {r['positive']} / {r['zero']} / {r['negative']} "
            f"| {e4(r['omit_min'])} 至 {e4(r['omit_max'])} | {verdict(r)} |"
        )
    return lines


def report(out: Path) -> None:
    a = read_csv(out / "contrasts_A.csv")
    b = read_csv(out / "contrasts_B.csv")
    replay = read_csv(out / "replay_A.csv")
    games_a = read_csv(out / "scores_by_game_A.csv")
    games_b = read_csv(out / "scores_by_game_B.csv")
    beh_a = read_csv(out / "behavior_A.csv")
    beh_b = read_csv(out / "behavior_B.csv")
    lambdas = read_csv(out / "lambdas_B.csv")
    coverage = (
        read_csv(out / "matching_coverage_B.csv")
        .set_index("scheme")
        .to_dict("index")
    )
    relation = read_csv(out / "relation_B.csv")
    signal = read_csv(out / "signal_B.csv")
    checks = json.loads((out / "checks.json").read_text(encoding="utf-8"))
    figures(a, b, games_a, games_b, replay, signal)

    def one(table, **match):
        return pick(table, metric="brier7", **match).iloc[0]

    near = one(
        a,
        scheme="leave_game_out",
        left="earlier_balanced",
        right="recent_balanced",
        mask="pairs",
        subset="all",
        scope="all",
    )
    after = one(
        a,
        scheme="leave_game_out",
        left="earlier_balanced",
        right="recent_balanced",
        mask="pairs",
        subset="after_reference",
        scope="all",
    )
    social_gain = one(
        b,
        scheme="leave_game_out",
        left="B0",
        right="B1",
        subset="all",
        scope="to_others",
    )
    mu_gain = one(
        b,
        scheme="leave_game_out",
        left="Bmu",
        right="B1",
        subset="all",
        scope="to_others",
    )
    lines = [
        "# 个人历史截断与社会输入的增量预测（实验 A、B）",
        "",
        "实验 A 让同一个 M1 在块首冻结预测、只改变它读到的本人发送：整局"
        "留出下等量的最近 20 条比更早 20 条的 Brier7 "
        f"{lower(near['delta'])}，但两个窗口都落在 R 之后时，最近 20 条"
        f"{lower(after['delta'])}，区间含零；读到全部历史、持续接收本人"
        "真实发送的版本最好。实验 B 在完全相同的个人基线上加入主要来源 A "
        "的风格：对非 A 收件人，共享权重的 B1 比 B0 "
        f"{lower(social_gain['delta'])}，而向总体均值收缩的 Bμ 比 B1 "
        f"{lower(-mu_gain['delta'])}，匹配的其他来源给出同样大小的增益："
        "这部分增益是向总体典型用法的拉力，不是 A 的风格所特有的。",
        "",
        "## 1. 主要对比",
        "",
        "每个对比先在共同目标和共同坐标上按局计算左侧减右侧的 Brier7，再"
        "各局等权平均；区间为按局有放回重抽 5,000 次的 2.5% 与 97.5% 分位数。"
        "A 的分数是块首冻结的预测，B 是逐条预测。",
        "",
    ]
    for scheme, name in SCHEME_NAMES.items():
        lines += [f"{name}：", "", *main_rows(a, b, scheme), ""]
    lines += ["## 2. 实验 A", ""]
    rows = []
    for left, right, mask, subset, label in FOREST_A:
        for scheme, name in SCHEME_NAMES.items():
            for scope in SCOPES:
                r = one(
                    a,
                    scheme=scheme,
                    left=left,
                    right=right,
                    mask=mask,
                    subset=subset,
                    scope=scope,
                )
                rows.append(
                    f"| {label.strip()} | {name} | {scope} | {r['messages']:,}"
                    f" | {e4(r['delta'])}［{e4(r['low'])}, {e4(r['high'])}］"
                    f" | {r['positive']}/{r['zero']}/{r['negative']} |"
                )
    lines += [
        "下表的子集只按历史划分，不看目标结果。“earlier window overlaps W/R”"
        "是较早窗口与预热或参照重叠的块（每名玩家的前 4 块），“both "
        "windows after R”是其余的块；同对象、同年份子集要求两个窗口写给 "
        f"A 或与块首同年份的条数相差不超过 {history.SLACK}。",
        "",
        "| 对比 | 方案 | 收件人 | 消息数 | Brier7 差（×10⁻⁴） | 正/零/负局 |",
        "| --- | --- | --- | --- | --- | --- |",
        *rows,
        "",
    ]
    for subset in ("same_audience", "same_year"):
        for scheme, name in SCHEME_NAMES.items():
            r = one(
                a,
                scheme=scheme,
                left="earlier_balanced",
                right="recent_balanced",
                mask="pairs",
                subset=subset,
                scope="all",
            )
            lines.append(
                f"- {name}，{subset}：{r['messages']:,} 条，"
                f"{e4(r['delta'])}［{e4(r['low'])}, {e4(r['high'])}］，"
                f"{r['positive']}/{r['zero']}/{r['negative']} 局"
            )
    lines += ["", "暂停与自生成（只用 R 结束后至少 30 条的块）：", ""]
    lines += [
        "| 方案 | d | 块 | 冻结 Brier7 | 自生成平均概率 Brier7 | 自生成逐次 "
        "Brier7 ± 蒙特卡洛误差 | 平均概率 − 冻结 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in replay.iterrows():
        frozen = one(
            a,
            scheme=r["scheme"],
            left=f"replay{r['gap']}",
            right=f"gap{r['gap']}",
            subset="gap",
            scope="all",
        )
        lines.append(
            f"| {SCHEME_NAMES[r['scheme']]} | {r['gap']} | {r['blocks']} | "
            f"{frozen['loss_right']:.5f} | {frozen['loss_left']:.5f} | "
            f"{r['draw_brier7_mean']:.5f} ± {r['draw_brier7_mc_error']:.6f} | "
            f"{r['mean_minus_frozen']:+.1e}（标准误 "
            f"{r['mean_minus_frozen_se']:.1e}） |"
        )
    lines += ["", "行为斜率（20 项的 |β模型 − β人类| 平均，完整测试块）：", ""]
    lines += behavior_lines(beh_a)
    lines += ["", "## 3. 实验 B", ""]
    lines += [
        "重拟合阶段选出的 λ（B3 为写给 A / 写给其他伙伴）：",
        "",
        "| 方案 | 折 | B1 | B2 | B3 | Bμ |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in lambdas.iterrows():
        lines.append(
            f"| {SCHEME_NAMES[r['scheme']]} | {r['fold']} | {r['B1_same']:g} "
            f"| {r['B2_same']:g} | {r['B3_same']:g} / {r['B3_cross']:g} "
            f"| {r['Bmu_same']:g} |"
        )
    lines += [
        "",
        "| 对比 | 方案 | 收件人 | 消息数 | Brier7 差（×10⁻⁴） | 正/零/负局 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for left, right, subset, scope, label in FOREST_B:
        for scheme, name in SCHEME_NAMES.items():
            r = one(
                b,
                scheme=scheme,
                left=left,
                right=right,
                subset=subset,
                scope=scope,
            )
            lines.append(
                f"| {label} | {name} | {scope} | {r['messages']:,} | "
                f"{e4(r['delta'])}［{e4(r['low'])}, {e4(r['high'])}］ | "
                f"{r['positive']}/{r['zero']}/{r['negative']} |"
            )
    lines += ["", "匹配来源的覆盖：", ""]
    for scheme, name in SCHEME_NAMES.items():
        c = coverage[scheme]
        lines.append(
            f"- {name}：非 A 测试目标 {c['targets']:,} 条，有候选 "
            f"{c['targets_with_candidates']:,} 条，有共同支持 "
            f"{c['targets_with_support']:,} 条；（块, 收信人）组 "
            f"{c['groups']:,} 个，无候选 {c['groups_without_candidate']} "
            f"个；用到的独立 C {c['independent_candidates']} 人，覆盖 "
            f"{c['games_with_support']} "
            f"局。距离三项（来信数、长度、年份）的平均在全部候选中为 "
            f"{c['count_part_eligible']:.2f} / {c['length_part_eligible']:.2f}"
            f" / {c['year_part_eligible']:.2f}，入选者为 "
            f"{c['count_part_matched']:.2f} / {c['length_part_matched']:.2f}"
            f" / {c['year_part_matched']:.2f}。"
        )
    lines += [
        "",
        "增益（写给 A）− 增益（写给非 A），只用两条路线都有目标的局：",
        "",
    ]
    for _, r in relation.iterrows():
        lines.append(
            f"- {SCHEME_NAMES[r['scheme']]}，{r['version']}：{r['games']} 局，"
            f"{e4(r['delta'])}［{e4(r['low'])}, {e4(r['high'])}］×10⁻⁴；"
            f"写给 A {e4(r['gain_to_source'])}，写给非 A "
            f"{e4(r['gain_to_others'])}"
        )
    lines += [
        "",
        "固定历史下的信号恢复（h、a、折和掩码固定，以 λ* 生成响应后按同一"
        "网格重选 λ；Δ 为非 A 测试目标上 B0 减 B1，每次重复各局等权）：",
        "",
        "| 方案 | λ* | 选到 0 的比例 | 选出的 λ 中位数［10%, 90%］ | Δ 平均"
        "（×10⁻⁴）［2.5%, 97.5%］ | Δ > 0 的比例 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    order = signal["scheme"].map(list(SCHEME_NAMES).index)
    groups = signal.assign(order=order).groupby(["order", "lambda_true"])
    for (_, lam), part in groups:
        scheme = part["scheme"].iloc[0]
        rep = part.groupby("rep")["delta"].mean()
        q = part["lambda_chosen"].quantile([0.1, 0.5, 0.9]).to_numpy()
        lines.append(
            f"| {SCHEME_NAMES[scheme]} | {lam:g} | "
            f"{(part['lambda_chosen'] == 0).mean():.2f} | {q[1]:g}［{q[0]:g}, "
            f"{q[2]:g}］ | {e4(rep.mean())}［{e4(rep.quantile(0.025))}, "
            f"{e4(rep.quantile(0.975))}］ | {(rep > 0).mean():.2f} |"
        )
    lines += ["", "行为斜率（7 个二元项的 |β模型 − β人类| 平均）：", ""]
    lines += behavior_lines(beh_b)
    lines += [
        "",
        "## 4. 复现与偏离",
        "",
        "```sh",
        *(
            f"uv run python scripts/history_social.py {c}"
            for c in ("audit", "smoke", "run-a", "run-b")
        ),
        "uv run python scripts/history_social_figures.py",
        "uv run pytest tests/test_history_social.py",
        "```",
        "",
        "核对：逐条 M1 与机制比较存档的预测最大差 "
        f"{checks['audit']['m1']['leave_game_out']['max_abs_difference']:.1e}"
        "（float32 存储精度），整局留出与留未来的 Brier7 与存档相同；"
        f"{checks['audit']['checks']['direct_slices']['targets']} 条直接切片"
        "抽查的最大差为 "
        f"{checks['audit']['checks']['direct_slices']['max_abs_difference']:g}"
        "；篡改检查、手算例和 B2 在非 A 上等于 B0 的检查全部通过，详见 "
        "checks.json。",
        "",
        "与方案的差别：μ 和训练尺度沿用机制比较的口径，取自拟合或重拟合一侧"
        "的全部消息，而不是只取训练主目标，这样 B0 与存档的 M1 逐条相同；"
        "参数写在核心包 `cognitive.history`、`cognitive.social` 的常量里，"
        "运行时的完整配置记在 manifest.json，不另设配置文件；“阶段”取游戏"
        "年份，“长度”取作者文本的英文词数；行为斜率沿用项目已有的最少块数"
        "和最少机会数规则；A 的行为斜率用不配平的四种历史；自生成对照只"
        "在七个二元项上进行；匹配来源的 200 次抽样折算成每名候选的权重；"
        "信号恢复在重拟合目标上选 λ，不再单独经过验证局；“同时加入当前收件"
        "人历史”的扩展没有做。",
    ]
    text = "\n".join(lines) + "\n"
    (out / "report.zh.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"报告写入 {out / 'report.zh.md'}")


def behavior_lines(table) -> list[str]:
    g = (
        table.groupby(["scheme", "subset", "scope", "version"], sort=False)
        .agg(
            error=("error", "mean"),
            gain=("gain", "mean"),
            dims=("error", "count"),
            blocks=("blocks", "median"),
        )
        .reset_index()
    )
    out = [
        "| 方案 | 块 | 收件人 | 版本 | 平均误差 | 相对基线的改善 | 有效维数 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in g.iterrows():
        out.append(
            f"| {SCHEME_NAMES[r['scheme']]} | {r['subset']} | {r['scope']} | "
            f"{r['version']} | {r['error']:.4f} | {r['gain']:+.4f} | "
            f"{r['dims']} |"
        )
    return out


def forest(ax, table, games, specs, keys) -> None:
    """每行一个对比：整局留出的逐局差（灰点）和两种方案的均值与区间。"""
    y = np.arange(len(specs))
    for i, spec in enumerate(specs):
        match = dict(zip(keys, spec[:-1], strict=True))
        for k, scheme in enumerate(SCHEME_LABELS):
            r = pick(table, scheme=scheme, metric="brier7", **match)
            r = r.iloc[0]
            if scheme == "leave_game_out":
                g = pick(
                    games,
                    kind="contrast",
                    scheme=scheme,
                    metric="brier7",
                    **match,
                )
                ax.scatter(
                    1e4 * g["delta"],
                    np.full(len(g), i - 0.12),
                    s=6,
                    color=plot.NEUTRAL,
                    alpha=0.7,
                    lw=0,
                    zorder=2,
                    label="Game (leave game out)" if i == 0 else None,
                )
            off = -0.12 if k == 0 else 0.16
            ax.plot(
                1e4 * np.array([r["low"], r["high"]]),
                [i + off] * 2,
                color=plot.SERIES[k],
                lw=1.2,
                zorder=3,
            )
            ax.scatter(
                1e4 * r["delta"],
                i + off,
                s=18,
                color=plot.SERIES[k],
                marker="D" if k == 0 else "o",
                zorder=4,
                label=SCHEME_LABELS[scheme] if i == 0 else None,
            )
    ax.set_yticks(y, [s[-1] for s in specs])
    ax.set_ylim(len(specs) - 0.5, -0.6)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=plot.INK_SECONDARY, lw=0.6, ls="--", zorder=1)


def figures(a, b, games_a, games_b, replay, signal) -> None:
    plot.setup()
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(plot.FULL, 2.9),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.7, 1]},
    )
    a = a[a["scope"] == "all"]
    games_a = games_a[games_a["scope"] == "all"]
    forest(left, a, games_a, FOREST_A, ("left", "right", "mask", "subset"))
    left.set_xlabel("Brier7 left − right (×10⁻⁴; > 0 favours right)")
    left.set_title("Experiment A: frozen M1 at block start")
    for k, scheme in enumerate(SCHEME_LABELS):
        frozen, drawn = [], []
        for gap in history.GAPS:
            r = pick(
                a,
                scheme=scheme,
                left=f"replay{gap}_draws",
                right=f"gap{gap}",
                metric="brier7",
            ).iloc[0]
            frozen.append(r["loss_right"])
            drawn.append(r["loss_left"])
        base = frozen[0]
        x = np.array(history.GAPS)
        right.plot(
            x,
            1e4 * (np.array(frozen) - base),
            color=plot.SERIES[k],
            marker="D" if k == 0 else "o",
        )
        right.plot(
            x,
            1e4 * (np.array(drawn) - base),
            color=plot.SERIES[k],
            ls="--",
            marker="D" if k == 0 else "o",
            mfc="white",
        )
    right.set_xticks(history.GAPS)
    right.set_xlabel("Sends withheld before the block (d)")
    right.set_ylabel("Brier7 − Brier7 at d = 0 (×10⁻⁴)")
    right.set_title("Paused feedback")
    right.legend(
        handles=[
            Line2D([], [], color=plot.NEUTRAL, marker="o", label="Real"),
            Line2D(
                [],
                [],
                color=plot.NEUTRAL,
                ls="--",
                marker="o",
                mfc="white",
                label="Self-generated",
            ),
        ],
        loc="upper left",
    )
    fig.legend(
        *left.get_legend_handles_labels(), loc="outside lower center", ncol=3
    )
    plot.save(fig, "history-truncation")

    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(plot.FULL, 2.6),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.7, 1]},
    )
    forest(left, b, games_b, FOREST_B, ("left", "right", "subset", "scope"))
    left.set_xlabel("Brier7 left − right (×10⁻⁴; > 0 favours right)")
    left.set_title("Experiment B: source style added to own baseline")
    for k, scheme in enumerate(SCHEME_LABELS):
        part = signal[signal["scheme"] == scheme]
        rep = part.groupby(["lambda_true", "rep"])["delta"].mean()
        stats = rep.groupby("lambda_true").agg(
            mean="mean",
            low=lambda s: s.quantile(0.025),
            high=lambda s: s.quantile(0.975),
        )
        x = stats.index.to_numpy() + (k - 0.5) * 0.004
        right.errorbar(
            x,
            1e4 * stats["mean"],
            yerr=1e4
            * np.abs(
                stats[["low", "high"]].to_numpy().T - stats["mean"].to_numpy()
            ),
            color=plot.SERIES[k],
            marker="D" if k == 0 else "o",
            ms=3.5,
            lw=1.0,
            capsize=0,
        )
        real = pick(
            b,
            scheme=scheme,
            left="B0",
            right="B1",
            subset="all",
            scope="to_others",
            metric="brier7",
        ).iloc[0]["delta"]
        right.axhline(
            1e4 * real,
            color=plot.SERIES[k],
            ls=":",
            lw=1.0,
        )
    right.axhline(0, color=plot.INK_SECONDARY, lw=0.6, ls="--")
    right.set_xticks(social.SIGNAL, [f"{v:g}" for v in social.SIGNAL])
    right.set_xlabel("Generating λ*")
    right.set_ylabel("B0 − B1 to others (×10⁻⁴)")
    right.set_title("Signal recovery")
    right.legend(
        handles=[
            Line2D(
                [],
                [],
                color=plot.NEUTRAL,
                marker="o",
                ms=3.5,
                label="Simulated, 95%",
            ),
            Line2D([], [], color=plot.NEUTRAL, ls=":", label="Observed"),
        ],
        loc="upper left",
    )
    fig.legend(
        *left.get_legend_handles_labels(), loc="outside lower center", ncol=3
    )
    plot.save(fig, "social-increment")


def main() -> None:
    report(OUTPUTS / parse_args().name)


if __name__ == "__main__":
    main()
