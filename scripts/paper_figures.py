"""论文的七张图，英文版与中文版各一套：研究设计、重放斜率、历史与
来源对比、斜率误差剖面、人类数据的斜率、恢复检验和玩家内斜率与
方向相反的预测。

读取 ``mechanism_comparison.py``（forms20）、``mechanism_recovery.py``、
``history_social.py`` 和 ``within_opposition.py`` 的结果目录，图 1 的
消息和角色取自 Diplomacy 原始语料与 ``cognitive.windows``；图写到
``docs/assets/figures/``，中文版的文件名加 ``-zh``。颜色沿用
``_plotting``，字体换成 Linux Biolinum 与 Inconsolata，汉字用 FandolHei
（均经 ``kpsewhich`` 取自 TeX Live），图中文字沿用论文的术语。两种留出
方式在各图中的编码相同：蓝色菱形是整局留出，橙色圆点是留未来。
"""

from __future__ import annotations

import argparse
import dataclasses
import subprocess

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, transforms
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

import _plotting as plot
from _output import OUTPUTS, read_csv
from beyond_the_dyad import diplomacy, forms
from beyond_the_dyad.cognitive import windows

FONTS = (
    "LinBiolinum_R.otf",
    "LinBiolinum_RB.otf",
    "LinBiolinum_RI.otf",
    "Inconsolatazi4-Regular.otf",
    "FandolHei-Regular.otf",
    "FandolHei-Bold.otf",
)
SANS, MONO, CJK = "Linux Biolinum O", "Inconsolatazi4", "FandolHei"
TICK = "#4d4d4d"  # 刻度与轴标签，比 _plotting 的次要文字深一级
ZEBRA = "#f4f5f7"  # 隔行与分组底纹
TINT = {plot.BLUE: "#e3eefc", plot.ORANGE: "#fde8dd"}

SCHEMES = ("leave_game_out", "leave_future_out")
SHAPES = {"leave_game_out": "D", "leave_future_out": "o"}
# 论文“风格测量”一节的顺序：十项功能词、三项选择率、七个二元标记
FEATURES = (
    "first_person_singular",
    "first_person_plural",
    "second_person",
    "other_pronoun_forms",
    "article_forms",
    "preposition_forms",
    "conjunction_forms",
    "auxiliary_word_forms",
    "quantifier_forms",
    "negation_forms",
    "lowercase_starts",
    "lowercase_i",
    "contraction_choice",
    "laughter_message",
    "emoticon_message",
    "question_message",
    "exclamation_message",
    "emphatic_punctuation_message",
    "ellipsis_message",
    "terminal_period_message",
)
GROUPS = ((0, 10), (10, 13), (13, 20))
MARKERS = FEATURES[13:]
REPLAYED = ("laughter_message", "terminal_period_message")
MODELS = ("M1", "M9", "M11")
# 图 1：第 4 局里 France 收发的五条消息
GAME, PLAYER = 4, "france"
EVENTS = (182, 498, 585, 665, 668)
LAUGHTER = forms.FORM_IDS.index("laughter_message")
EMOJI = forms.FORM_IDS.index("emoticon_message")
# 历史分析：(左, 右, 掩码, 子集)，块首冻结，全部收件人
HISTORY = (
    ("fixed", "full", "valid", "all"),
    ("recent", "full", "valid", "all"),
    ("earlier_balanced", "recent_balanced", "pairs", "all"),
    ("earlier_balanced", "recent_balanced", "pairs", "after_reference"),
)
# 来源分析：(左, 右, 子集)，逐条更新，写给 A 以外的收件人
SOURCE = (
    ("B0", "B1", "all"),
    ("B0", "Bmu", "all"),
    ("Bmu", "B1", "all"),
    ("C_matched", "A_matched", "matched"),
)
# 方向相反的预测：(子集, 比较)，拟合步幅与等距步幅
CONFLICTS = (("conflict", "main"), ("conflict", "equal_step"))

# 图中文字，各元组与上面的常量逐项对应。含数学式的标签由 mathtext
# 排版，不走字体回退，中文版以 FandolHei 为其基础字体（mixed）
EN = {
    "schemes": ("Held-out games", "Held-out future"),
    "features": (
        "First person singular",
        "First person plural",
        "Second person",
        "Other pronouns",
        "Articles",
        "Prepositions",
        "Coordinating conjunctions",
        "Auxiliaries",
        "Quantifiers",
        "Negation",
        "Lowercase sentence starts",
        "Lowercase i",
        "Contractions",
        "Written laughter",
        "Emoji or emoticons",
        "Question marks",
        "Exclamation marks",
        "Repeated or mixed !?",
        "Ellipses",
        "Single final period",
    ),
    "groups": ("Function words", "Choice rates", "Binary markers"),
    "models": (
        "M1 personal history",
        "M9 static shrinkage",
        "M11 global uptake",
    ),
    "history": (
        "Frozen at R → full history",
        "Recent 20 → full history",
        "Earlier 20 → recent 20",
        "Same, both windows after R",
    ),
    "source": (
        "Personal → + A",
        "Personal → + population",
        "Population → A",
        "Matched C → A",
    ),
    "players": {"england": "England", "france": "France", "russia": "Russia"},
    "emoji": "emoji",
    "mixed": SANS,
    "game": "Messages in game 4",
    "event": "Event number",
    "windows": "Observation windows",
    "spans": ("Warm-up W", "Reference R", "Target block T"),
    "rows": ("P's sends", "P's receipts"),
    "finds": "finds A",
    "alternate": "alternate sends: $r_e$, $r_o$",
    "to_b": "sends to B: $y$",
    "from_a": "A's messages before the block: $a$",
    "gap": r"Source gap  $X = a - r_e$",
    "change": r"Change  $Y = y - r_o$",
    "enters": ("Enters X", "Enters Y", "In neither"),
    "short": ("Laughter", "Final period"),
    "observed": "observed {:.3f}",
    "slope": "Convergence slope β",
    "replay": ("Replays", "Sequential forecasts", "Observed"),
    "better": ("← left better", "right better →"),
    "reduction": "Reduction in Brier7 (×10⁻⁴)",
    "single": "Single game (held-out games)",
    "panels": (
        "History analysis, all recipients",
        "Source analysis, other recipients",
    ),
    "mean": "Mean",
    "error": "Slope error, predicted − observed β",
    "versions": ("Personal", "Personal + A"),
    "holm": "Holm P",
    "others": "Convergence slope β, messages to others",
    "recovery": "Model recovery",
    "generating": "Generating model",
    "selected": "Selected model",
    "signal": "Fixed-history signal recovery",
    "weight": "Injected source weight λ*",
    "gain": "Positive gain (%)",
    "slopes": (r"Pooled $\beta$ (Eq. 1)", r"Within-player $\beta_\mathrm{W}$"),
    "decomposition": "Pooled and within-player slopes",
    "steps": ("Fitted steps", "Equal steps"),
    "favors": ("← better with population", "better with A →"),
    "conflict": "Loss difference on conflict coordinates (×10⁻⁴)",
    "conflicts": "Conflict coordinates, other recipients",
    "over_games": "Mean over games",
}
ZH = {
    "schemes": ("整局留出", "留未来"),
    "features": (
        "第一人称单数",
        "第一人称复数",
        "第二人称",
        "其他代词",
        "冠词",
        "介词",
        "并列连词",
        "助动词",
        "数量词",
        "否定",
        "小写句首",
        "小写 i",
        "缩约",
        "文字笑声",
        "表情",
        "问号",
        "感叹号",
        "重复或混合的 !?",
        "省略号",
        "单句点结尾",
    ),
    "groups": ("功能词", "选择率", "二元标记"),
    "models": ("M1 个人历史", "M9 静态收缩", "M11 全局吸收"),
    "history": (
        "冻结于 R → 全部历史",
        "最近 20 条 → 全部历史",
        "较早 20 条 → 最近 20 条",
        "同上，两窗口均在 R 之后",
    ),
    "source": (
        "个人 → + A",
        "个人 → + 总体",
        "总体 → A",
        "匹配的 C → A",
    ),
    "players": {"england": "英国", "france": "法国", "russia": "俄罗斯"},
    "emoji": "表情",
    "mixed": CJK,
    "game": "第 4 局中的消息",
    "event": "事件序号",
    "windows": "观测窗口",
    "spans": ("预热 W", "参照 R", "目标块 T"),
    "rows": ("P 的发送", "P 的接收"),
    "finds": "确定 A",
    "alternate": "交替发送：$r_e$、$r_o$",
    "to_b": r"发给 $\mathrm{B}$：$y$",
    "from_a": r"块首之前 $\mathrm{A}$ 的来信：$a$",
    "gap": r"来源差  $X = a - r_e$",
    "change": r"变化  $Y = y - r_o$",
    "enters": ("计入 X", "计入 Y", "均不计入"),
    "short": ("笑声", "单句点结尾"),
    "observed": "观测值 {:.3f}",
    "slope": "趋同斜率 β",
    "replay": ("条件重放", "预测均值轨迹", "观测值"),
    "better": ("← 左侧更好", "右侧更好 →"),
    "reduction": "Brier7 的降低（×10⁻⁴）",
    "single": "单局（整局留出）",
    "panels": ("历史分析，全部收信人", "来源分析，其他收信人"),
    "mean": "平均",
    "error": "斜率误差：预测 β − 观测 β",
    "versions": ("个人", "个人 + A"),
    "holm": "Holm P",
    "others": "趋同斜率 β，写给其他伙伴的消息",
    "recovery": "模型恢复",
    "generating": "生成模型",
    "selected": "选中模型",
    "signal": "固定历史下的信号恢复",
    "weight": "注入的来源权重 λ*",
    "gain": "正增益比例（%）",
    "slopes": (r"汇总 $\beta$（式 1）", r"玩家内 $\beta_\mathrm{W}$"),
    "decomposition": "汇总斜率与玩家内斜率",
    "steps": ("拟合步幅", "等距步幅"),
    "favors": ("← 总体更好", "A 更好 →"),
    "conflict": "冲突坐标上的损失差（×10⁻⁴）",
    "conflicts": "冲突坐标，其他收信人",
    "over_games": "各局平均",
}
LANGUAGES = {"": EN, "-zh": ZH}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--forms20", default="mechanisms_forms20")
    parser.add_argument("--recovery", default="mechanism_recovery")
    parser.add_argument("--history-social", default="history_social")
    parser.add_argument("--within-opposition", default="within_opposition")
    return parser.parse_args()


def style() -> None:
    plot.setup()
    for name in FONTS:
        found = subprocess.run(
            ["kpsewhich", name], capture_output=True, text=True, check=True
        )
        font_manager.fontManager.addfont(found.stdout.strip())
    # FandolHei-Bold 的字重被读成常规，改登记为粗体
    entries = font_manager.fontManager.ttflist
    for i, entry in enumerate(entries):
        if entry.fname.endswith("FandolHei-Bold.otf"):
            entries[i] = dataclasses.replace(entry, weight=700)
    plt.rcParams.update(
        {
            "font.family": [SANS, CJK],
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "axes.labelcolor": TICK,
            "xtick.color": TICK,
            "ytick.color": TICK,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "legend.handletextpad": 0.5,
            "legend.columnspacing": 1.4,
            "mathtext.fontset": "custom",
            "mathtext.rm": SANS,
            "mathtext.it": f"{SANS}:italic",
            "mathtext.bf": f"{SANS}:bold",
            # 两种字体是 CFF 轮廓的 OpenType，type 42 会把它们误标为
            # TrueType 嵌入，严格的阅读器拒绝显示
            "pdf.fonttype": 3,
        }
    )


def rows(ax, labels) -> np.ndarray:
    y = np.arange(len(labels))
    ax.set_yticks(y, labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    return y


def stripes(ax, n: int) -> None:
    for i in range(0, n, 2):
        ax.axhspan(i - 0.5, i + 0.5, color=ZEBRA, lw=0, zorder=0)


def zero(ax) -> None:
    ax.axvline(0, color=plot.INK_SECONDARY, lw=0.6, ls="--", zorder=1)


def title(ax, letter: str, text: str) -> None:
    """面板字母放在深色圆角标签里，标题跟在右边。"""
    common = {
        "xycoords": "axes fraction",
        "textcoords": "offset points",
        "va": "baseline",
        "fontweight": "bold",
    }
    ax.annotate(
        letter,
        (0, 1),
        xytext=(2, 9),
        color="white",
        fontsize=7.5,
        bbox={
            "boxstyle": "round,pad=0.3,rounding_size=0.35",
            "fc": plot.INK,
            "ec": "none",
        },
        **common,
    )
    ax.annotate(text, (0, 1), xytext=(14, 9), fontsize=8.5, **common)


def interval(ax, low, high, y, color) -> None:
    """区间画成半透明的粗带加一条细线。"""
    ax.plot(
        [low, high],
        [y, y],
        color=color,
        lw=5,
        alpha=0.2,
        solid_capstyle="round",
        zorder=2,
    )
    ax.plot([low, high], [y, y], color=color, lw=1.0, zorder=3)


def point(ax, x, y, color, marker, size=26, filled=True, **kwargs) -> None:
    """实心点带白色描边，空心点为白底彩边。"""
    ax.scatter(
        x,
        y,
        s=size,
        marker=marker,
        facecolors=color if filled else "white",
        edgecolors="white" if filled else color,
        linewidths=0.7 if filled else 1.1,
        zorder=4,
        **kwargs,
    )


def chip(ax, text, xy, color, **kwargs) -> None:
    """浅色圆角底的文字。"""
    ax.annotate(
        text,
        xy,
        ha="center",
        color=plot.INK,
        bbox={
            "boxstyle": "round,pad=0.35,rounding_size=0.5",
            "fc": TINT[color],
            "ec": "none",
        },
        **kwargs,
    )


def badge(ax, text, xy, color) -> None:
    """彩色圆角底的白字。"""
    ax.annotate(
        text,
        xy,
        ha="center",
        va="center",
        color="white",
        fontweight="bold",
        fontsize=7,
        bbox={
            "boxstyle": "round,pad=0.3,rounding_size=0.35",
            "fc": color,
            "ec": "none",
        },
    )


def label_width(fig, ax) -> float:
    """纵轴刻度标签的最大宽度（点）。"""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    widths = [
        t.get_window_extent(renderer).width for t in ax.get_yticklabels()
    ]
    return max(widths) * 72 / fig.dpi


def select(table, match):
    keep = np.ones(len(table), bool)
    for k, v in match.items():
        keep &= table[k].to_numpy() == v
    return table[keep]


def coded(message: str, emoji: str) -> str:
    """消息里按 forms20 记为笑声的词（原样加引号）和表情。"""
    words = [
        f"“{w}”"
        for w in message.split()
        if forms.extract(w).counts[LAUGHTER] > 0
    ]
    if forms.extract(message).counts[EMOJI] > 0:
        words.append(emoji)
    return "\n+ ".join(words)


def example():
    """图 1 的五条消息，以及 P 的主要来源 A 和其中的收件人 B。"""
    messages = diplomacy.Processor().load()
    players = windows.windows(messages).players
    source = players.set_index(["game_id", "owner"]).loc[
        (GAME, PLAYER), "source"
    ]
    game = messages[messages["game_id"] == GAME]
    part = game.set_index("absolute_message_index").loc[list(EVENTS)]
    other = part.loc[part["speakers"] == PLAYER, "receivers"].iloc[0]
    return part, (source, PLAYER, other)


def events(ax, part, roles, lang) -> None:
    lanes = dict(
        zip(
            roles,
            ((2, "A", plot.BLUE), (1, "P", plot.INK), (0, "B", plot.ORANGE)),
            strict=True,
        )
    )
    for y, role, color in lanes.values():
        ax.axhline(y, xmin=0.08, color=plot.AXIS, lw=0.9, zorder=1)
        badge(ax, role, (-0.55, y), color)
    for i, (_, m) in enumerate(part.iterrows()):
        color = plot.ORANGE if m["speakers"] == PLAYER else plot.BLUE
        start, end = lanes[m["speakers"]][0], lanes[m["receivers"]][0]
        ax.plot([i, i], [start, 2.6], color=plot.AXIS, lw=0.6, ls=":")
        ax.annotate(
            "",
            (i, end),
            (i, start),
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 1.4,
                "shrinkA": 0,
                "shrinkB": 2,
                "mutation_scale": 8,
            },
            zorder=3,
        )
        point(ax, i, start, color, "o", size=30)
        chip(
            ax,
            coded(m["messages"], lang["emoji"]),
            (i, 2.75),
            color,
            va="bottom",
            fontsize=7,
            fontfamily=[MONO, CJK],
        )
    ax.set_xticks(range(len(EVENTS)), [str(e) for e in EVENTS])
    ax.set_xlim(-0.85, len(EVENTS) - 0.5)
    ax.set_yticks(
        [y for y, _, _ in lanes.values()],
        [lang["players"][p] for p in lanes],
    )
    ax.set_ylim(-0.35, 3.3)
    ax.grid(False)
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_xlabel(lang["event"])


def ticks(ax, xs, y, colors) -> None:
    for x, color in zip(xs, colors, strict=True):
        ax.plot(
            [x, x],
            [y - 0.16, y + 0.16],
            color=color,
            lw=1.4,
            solid_capstyle="round",
            zorder=3,
        )


def scheme(ax, lang) -> None:
    """观测窗口示意：W 找出 A，R 的交替两半给出基线，块首之前 A 的
    来信给出 a，块内写给 B 的发送给出 y。各条消息的位置只是示意。"""
    ax.set_axis_off()
    ax.set_xlim(-2.6, 10.4)
    ax.set_ylim(-0.1, 4.5)
    spans = ((0.0, 3.0), (3.2, 6.8), (7.0, 10.4))
    for name, (a, b) in zip(lang["spans"], spans, strict=True):
        ax.add_patch(
            FancyBboxPatch(
                (a, 1.9),
                b - a,
                2.45,
                boxstyle="round,pad=0,rounding_size=0.18",
                mutation_aspect=0.75,
                fc=ZEBRA,
                ec="none",
                zorder=1,
            )
        )
        ax.text(
            (a + b) / 2, 4.05, name, ha="center", va="center", weight="bold"
        )
    for y, name in zip((3.45, 2.6), lang["rows"], strict=True):
        ax.text(-2.6, y, name, va="center", color=TICK)
    grey, blue, orange = plot.NEUTRAL, plot.BLUE, plot.ORANGE
    ticks(ax, np.linspace(0.2, 2.8, 8), 3.45, [grey] * 8)
    ticks(ax, np.linspace(3.4, 6.6, 20), 3.45, [orange, blue] * 10)
    to_b = [grey if i in (2, 6) else orange for i in range(10)]
    ticks(ax, np.linspace(7.2, 10.2, 10), 3.45, to_b)
    from_a = [blue, grey, blue, blue, grey, blue, grey, blue] * 2
    ticks(ax, np.linspace(0.2, 6.6, 16), 2.6, from_a)
    small = {"ha": "center", "va": "center", "fontsize": 7, "color": TICK}
    math = {**small, "fontfamily": lang["mixed"]}
    ax.text(1.5, 3.02, lang["finds"], **small)
    ax.text(5.0, 3.02, lang["alternate"], **math)
    ax.text(8.7, 3.02, lang["to_b"], **math)
    ax.text(3.4, 2.17, lang["from_a"], **math)
    for key, x, color in (("gap", 3.4, blue), ("change", 8.7, orange)):
        chip(
            ax,
            lang[key],
            (x, 1.25),
            color,
            va="center",
            fontfamily=lang["mixed"],
        )
    ax.legend(
        handles=[
            Line2D([], [], color=c, lw=1.4) for c in (blue, orange, grey)
        ],
        labels=list(lang["enters"]),
        loc="lower center",
        bbox_to_anchor=(0.6, 0.0),
        ncol=3,
    )


def design(part, roles, lang):
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(plot.FULL, 2.15),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1, 1.3]},
    )
    events(left, part, roles, lang)
    title(left, "a", lang["game"])
    scheme(right, lang)
    title(right, "b", lang["windows"])
    return fig


def replay(folder, lang):
    """笑声与单句点结尾：人类斜率、序列均值预测和 32 次条件重放。"""
    table = read_csv(folder / "behavior.csv").query(
        "scheme == 'leave_game_out' and scope == 'to_others'"
    )
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(plot.COLUMN, 1.95),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    panels = zip(axs, "ab", REPLAYED, lang["short"], strict=True)
    for ax, letter, axis, name in panels:
        part = table[table["axis"] == axis].set_index("model").loc[[*MODELS]]
        y = rows(ax, lang["models"])
        stripes(ax, len(y))
        for i, (_, r) in enumerate(part.iterrows()):
            interval(
                ax, r["replay_low"], r["replay_high"], i + 0.14, plot.BLUE
            )
            point(ax, r["replay_mean"], i + 0.14, plot.BLUE, "D")
            ax.scatter(
                r["mean_trajectory"],
                i - 0.14,
                s=30,
                marker="X",
                color=TICK,
                edgecolors="white",
                linewidths=0.6,
                zorder=4,
            )
        observed = part["human"].iloc[0]
        ax.axvline(observed, color=plot.INK, lw=0.9, ls="--", zorder=1)
        ax.annotate(
            lang["observed"].format(observed),
            (observed, -0.78),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize=6.5,
            fontstyle="italic",
            color=plot.INK,
        )
        ax.set_ylim(len(y) - 0.5, -0.95)
        title(ax, letter, name)
    fig.supxlabel(lang["slope"], fontsize=8, color=TICK)
    band = Line2D(
        [], [], color=plot.BLUE, lw=5, alpha=0.2, solid_capstyle="round"
    )
    mean = Line2D([], [], color=plot.BLUE, marker="D", ls="", mec="white")
    cross = Line2D([], [], color=TICK, marker="X", ls="", mec="white", ms=6)
    dash = Line2D([], [], color=plot.INK, lw=0.9, ls="--")
    fig.legend(
        [(band, mean), cross, dash],
        list(lang["replay"]),
        loc="outside upper center",
        ncol=3,
        handlelength=1.6,
        columnspacing=0.9,
    )
    return fig


def hint(ax, labels) -> None:
    """零线两侧标出哪一边更好。"""
    common = {
        "textcoords": "offset points",
        "va": "center",
        "fontsize": 6.5,
        "fontstyle": "italic",
        "color": TICK,
    }
    left, right = labels
    ax.annotate(left, (0, -0.75), xytext=(-4, 0), ha="right", **common)
    ax.annotate(right, (0, -0.75), xytext=(4, 0), ha="left", **common)


def forest(ax, table, games, specs, names, keys, lang) -> None:
    """每行一个对比：整局留出的逐局差（灰点，稍作错开）和两种留出
    方式的均值与重抽样区间。"""
    y = rows(ax, names)
    stripes(ax, len(y))
    for i, spec in enumerate(specs):
        match = dict(zip(keys, spec, strict=True))
        for k, key in enumerate(SCHEMES):
            sel = {**match, "scheme": key, "metric": "brier7"}
            r = select(table, sel).iloc[0]
            at = y[i] + (-0.14 if k == 0 else 0.16)
            if k == 0:
                g = 1e4 * np.sort(
                    select(games, {**sel, "kind": "contrast"})["delta"]
                )
                jitter = 0.07 * (np.arange(len(g)) % 3 - 1)
                ax.scatter(
                    g,
                    at + jitter,
                    s=7,
                    color=plot.NEUTRAL,
                    alpha=0.8,
                    lw=0,
                    zorder=2,
                    label=lang["single"] if i == 0 else None,
                )
            interval(ax, 1e4 * r["low"], 1e4 * r["high"], at, plot.SERIES[k])
            point(
                ax,
                1e4 * r["delta"],
                at,
                plot.SERIES[k],
                SHAPES[key],
                size=32,
                label=lang["schemes"][k] if i == 0 else None,
            )
    ax.set_ylim(len(specs) - 0.5, -0.95)
    zero(ax)
    hint(ax, lang["better"])
    ax.set_xlabel(lang["reduction"])


def analyses(folder):
    """图 3 两个面板的输入：历史分析在全部收信人上、来源分析在其他
    收信人上的对比与逐局值，以及各自的行、行名的键和匹配列。"""
    a = read_csv(folder / "contrasts_A.csv").query("scope == 'all'")
    b = read_csv(folder / "contrasts_B.csv").query("scope == 'to_others'")
    games_a = read_csv(folder / "scores_by_game_A.csv").query("scope == 'all'")
    games_b = read_csv(folder / "scores_by_game_B.csv").query(
        "scope == 'to_others'"
    )
    return (
        (a, games_a, HISTORY, "history", ("left", "right", "mask", "subset")),
        (b, games_b, SOURCE, "source", ("left", "right", "subset")),
    )


def contrasts(folder, lang):
    fig, axes = plt.subplots(
        1, 2, figsize=(plot.FULL, 2.15), constrained_layout=True
    )
    panels = zip(axes, analyses(folder), "ab", lang["panels"], strict=True)
    for ax, (table, games, specs, names, keys), letter, name in panels:
        forest(ax, table, games, specs, lang[names], keys, lang)
        title(ax, letter, name)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    return fig


def profile(folder, lang):
    """七个二元标记的斜率误差（预测 β − 人类 β）：箭头从个人历史
    （空心）指向加入 A（实心）。"""
    table = read_csv(folder / "behavior_B.csv").query(
        "subset == 'all' and scope == 'to_others'"
    )
    fig, ax = plt.subplots(
        figsize=(plot.COLUMN, 2.45), constrained_layout=True
    )
    y = rows(ax, [*lang["features"][13:], lang["mean"]])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    stripes(ax, len(y))
    for k, key in enumerate(SCHEMES):
        part = table[table["scheme"] == key]
        error = {}
        for version in ("B0", "B1"):
            v = part[part["version"] == version].set_index("axis")
            e = (v["model"] - v["human"]).loc[list(MARKERS)].to_numpy()
            error[version] = np.r_[e, e.mean()]
        color, shape = plot.SERIES[k], SHAPES[key]
        pairs = zip(error["B0"], error["B1"], strict=True)
        for i, (b0, b1) in enumerate(pairs):
            at = y[i] + (-0.16 if k == 0 else 0.16)
            ax.annotate(
                "",
                (b1, at),
                (b0, at),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "lw": 0.9,
                    "shrinkA": 3,
                    "shrinkB": 3.5,
                    "mutation_scale": 6,
                },
                zorder=3,
            )
            point(ax, b0, at, color, shape, size=20, filled=False)
            point(ax, b1, at, color, shape, size=24)
    ax.axhline(len(MARKERS) - 0.5, color=plot.AXIS, lw=0.7)
    zero(ax)
    ax.set_xlabel(lang["error"])
    handles = [
        Line2D([], [], ls="", marker=SHAPES[key], color=plot.SERIES[k])
        for k, key in enumerate(SCHEMES)
    ]
    handles += [
        Line2D([], [], ls="", marker="o", mfc="white", color=plot.NEUTRAL),
        Line2D([], [], ls="", marker="o", color=plot.NEUTRAL),
    ]
    fig.legend(
        handles,
        [*lang["schemes"], *lang["versions"]],
        loc="outside lower center",
        ncol=2,
    )
    return fig


def human(folder, lang):
    """20 项的人类斜率（写给其他伙伴），左侧标出三组，右列为
    整局留出的 Holm 校正单侧 P。"""
    table = read_csv(folder / "human.csv").query("scope == 'to_others'")
    fig, ax = plt.subplots(
        figsize=(plot.COLUMN, 3.45), constrained_layout=True
    )
    y = rows(ax, lang["features"])
    for k, (start, stop) in enumerate(GROUPS):
        if k % 2 == 0:
            ax.axhspan(start - 0.5, stop - 0.5, color=ZEBRA, lw=0, zorder=0)
    beta = {
        key: table[table["scheme"] == key]
        .set_index("axis")["beta"]
        .loc[list(FEATURES)]
        .to_numpy()
        for key in SCHEMES
    }
    ax.hlines(y, *beta.values(), color=plot.NEUTRAL, lw=0.8, zorder=2)
    for k, key in enumerate(SCHEMES):
        point(
            ax,
            beta[key],
            y,
            plot.SERIES[k],
            SHAPES[key],
            size=24,
            label=lang["schemes"][k],
        )
    zero(ax)
    holm = (
        table[table["scheme"] == "leave_game_out"]
        .set_index("axis")["holm"]
        .loc[list(FEATURES)]
    )
    right = ax.secondary_yaxis("right")
    right.set_yticks(y, [f"{p:.3f}" for p in holm])
    right.tick_params(length=0)
    right.spines["right"].set_visible(False)
    for text, p in zip(right.get_yticklabels(), holm, strict=True):
        text.set_color(plot.INK if p < 1 else plot.NEUTRAL)
        text.set_fontweight("bold" if p < 1 else "normal")
    ax.annotate(
        lang["holm"],
        (1.0, 1.0),
        xycoords="axes fraction",
        xytext=(4, 3),
        textcoords="offset points",
        va="bottom",
        fontweight="bold",
    )
    ax.set_xlabel(lang["others"])
    fig.legend(
        *ax.get_legend_handles_labels(), loc="outside lower center", ncol=2
    )
    width = label_width(fig, ax)
    line = transforms.offset_copy(
        ax.get_yaxis_transform(), fig=fig, x=-(width + 8), units="points"
    )
    text = transforms.offset_copy(
        ax.get_yaxis_transform(), fig=fig, x=-(width + 11), units="points"
    )
    for name, (start, stop) in zip(lang["groups"], GROUPS, strict=True):
        ax.plot(
            [0, 0],
            [start - 0.3, stop - 0.7],
            transform=line,
            color=plot.AXIS,
            lw=0.9,
            clip_on=False,
        )
        ax.text(
            0,
            (start + stop - 1) / 2,
            name,
            transform=text,
            rotation=90,
            ha="right",
            va="center",
            fontsize=7,
            fontstyle="italic",
            color=TICK,
        )
    return fig


def tiles(fig, ax, grid, highlight) -> None:
    """选择比例画成圆角方块：0 为浅灰，非零为蓝色并标数值；
    ``highlight`` 的格子加橙色描边。"""
    n, m = grid.shape
    ax.set_xlim(-0.5, m - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    fig.canvas.draw()
    box = ax.get_window_extent()
    aspect = (box.width / m) / (box.height / n)
    for i in range(n):
        for j in range(m):
            v = grid[i, j]
            ax.add_patch(
                FancyBboxPatch(
                    (j - 0.42, i - 0.38),
                    0.84,
                    0.76,
                    boxstyle="round,pad=0,rounding_size=0.12",
                    mutation_aspect=aspect,
                    fc=plot.BLUE if v > 0 else ZEBRA,
                    ec=plot.ORANGE if (i, j) == highlight else "none",
                    lw=1.8,
                    zorder=2,
                )
            )
            if v > 0:
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold",
                    fontsize=7,
                    zorder=3,
                )
    ax.grid(False)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)


def recovery(folder, social, lang):
    """生成数据上的模型选择，以及固定历史下加入 A 得到正增益的比例。"""

    def name(row) -> str:
        a = row["alpha"]
        return row["generator"] + ("" if np.isnan(a) else f", α = {a:g}")

    table = read_csv(folder / "recovery.csv").query("generator != 'human'")
    confusion = read_csv(folder / "confusion.csv")
    order = list(dict.fromkeys(table.apply(name, axis=1)))
    candidates = list(dict.fromkeys(table["candidate"]))
    confusion["label"] = confusion.apply(name, axis=1)
    grid = (
        confusion.pivot(index="label", columns="candidate", values="share")
        .reindex(index=order, columns=candidates)
        .fillna(0)
    )
    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(plot.COLUMN, 3.7),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.15, 1]},
    )
    rows(top, order)
    top.set_xticks(range(len(candidates)), candidates)
    top.set_xlabel(lang["selected"])
    top.set_ylabel(lang["generating"])
    title(top, "a", lang["recovery"])
    miss = (order.index("M9"), candidates.index("M11"))
    tiles(fig, top, grid.to_numpy(), miss)
    signal = read_csv(social / "signal_B.csv")
    # 不透明的浅色填充依次叠放，后画的盖住先画的，避免两层半透明混色
    bottom.set_axisbelow(False)
    for k, key in enumerate(SCHEMES):
        part = signal[signal["scheme"] == key]
        gain = part.groupby(["lambda_true", "rep"])["delta"].mean()
        share = 100 * (gain > 0).groupby("lambda_true").mean()
        x, v = share.index.to_numpy(), share.to_numpy()
        color = plot.SERIES[k]
        bottom.fill_between(x, 0, v, color=TINT[color], lw=0, zorder=1)
        bottom.plot(x, v, color=color, lw=1.4, zorder=3)
        point(
            bottom,
            x,
            v,
            color,
            SHAPES[key],
            size=30,
            label=lang["schemes"][k],
        )
        for xi, vi in zip(x, v, strict=True):
            bottom.annotate(
                f"{vi:.0f}",
                (xi, vi),
                xytext=(0, 7 if k == 0 else -8),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=6.5,
                color=plot.INK,
            )
    bottom.set_xticks(x, [f"{v:g}" for v in x])
    bottom.set_xlim(-0.006, 0.106)
    bottom.set_ylim(-9, 112)
    bottom.set_yticks([0, 25, 50, 75, 100])
    bottom.set_xlabel(lang["weight"])
    bottom.set_ylabel(lang["gain"])
    bottom.legend(loc="lower right")
    title(bottom, "b", lang["signal"])
    return fig


def decomposition(ax, slopes, lang) -> None:
    """七个标记的汇总斜率与玩家内斜率。"""
    names = [lang["features"][FEATURES.index(m)] for m in slopes["marker"]]
    y = rows(ax, names)
    stripes(ax, len(y))
    series = (
        ("beta_pool", plot.BLUE, "D", -0.15),
        ("beta_within", plot.AQUA, "s", 0.15),
    )
    for (key, color, marker, shift), label in zip(
        series, lang["slopes"], strict=True
    ):
        bounds = zip(
            y + shift,
            slopes[f"{key}_low"],
            slopes[f"{key}_high"],
            strict=True,
        )
        for at, low, high in bounds:
            interval(ax, low, high, at, color)
        point(ax, slopes[key], y + shift, color, marker, label=label)
    zero(ax)
    ax.set_xlabel(lang["others"])


def conflicts(ax, opposition, games, cases, labels, lang) -> None:
    """冲突坐标上 L(Bμ) − L(B1) 的逐局值与各局平均；``cases`` 的每个
    (子集, 比较) 占一行，``labels`` 是各行的名称。"""
    games = games[games["analysis"] == "D"]
    y = rows(ax, labels)
    stripes(ax, len(y))
    for i, (subset, role) in enumerate(cases):
        r = opposition[
            (opposition["subset"] == subset) & (opposition["role"] == role)
        ].iloc[0]
        g = games.loc[games["subset"] == subset, f"d_{role}"].to_numpy()
        g = 1e4 * np.sort(g)
        jitter = 0.07 * (np.arange(len(g)) % 3 - 1)
        ax.scatter(
            g,
            y[i] + 0.18 + jitter,
            s=7,
            color=plot.NEUTRAL,
            alpha=0.8,
            lw=0,
            zorder=2,
            label=lang["single"] if i == 0 else None,
        )
        interval(ax, 1e4 * r["low"], 1e4 * r["high"], y[i], plot.INK)
        point(
            ax,
            1e4 * r["delta"],
            y[i],
            plot.INK,
            "D",
            size=32,
            label=lang["over_games"] if i == 0 else None,
        )
    ax.set_ylim(len(cases) - 0.4, -0.95)
    zero(ax)
    hint(ax, lang["favors"])
    ax.set_xlabel(lang["conflict"])


def opposed(slopes, opposition, games, lang):
    """左：玩家内斜率的分解；右：方向相反的预测。只运行了分析 C 时
    ``opposition`` 为 None，只画左图。"""
    width = (1.45, 1.0) if opposition is not None else (1.0,)
    fig, axes = plt.subplots(
        1,
        len(width),
        figsize=(plot.FULL if opposition is not None else plot.COLUMN, 2.35),
        gridspec_kw={"width_ratios": width},
        constrained_layout=True,
        squeeze=False,
    )
    left = axes[0, 0]
    decomposition(left, slopes, lang)
    title(left, "a", lang["decomposition"])
    handles, labels = left.get_legend_handles_labels()
    if opposition is not None:
        right = axes[0, 1]
        conflicts(right, opposition, games, CONFLICTS, lang["steps"], lang)
        title(right, "b", lang["conflicts"])
        more = right.get_legend_handles_labels()
        handles, labels = handles + more[0], labels + more[1]
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=4,
        prop={"family": lang["mixed"]},
    )
    return fig


def main() -> None:
    args = parse_args()
    style()
    forms20 = OUTPUTS / args.forms20
    social = OUTPUTS / args.history_social
    within = OUTPUTS / args.within_opposition
    tables = [
        read_csv(within / f"{name}.csv")
        for name in ("within", "opposition", "by_game")
    ]
    part, roles = example()
    for suffix, lang in LANGUAGES.items():
        figures = {
            "study-design": design(part, roles, lang),
            "replay-slopes": replay(forms20, lang),
            "history-source-contrasts": contrasts(social, lang),
            "slope-profile": profile(social, lang),
            "human-slopes": human(forms20, lang),
            "recovery-checks": recovery(OUTPUTS / args.recovery, social, lang),
            "within-opposition": opposed(*tables, lang),
        }
        for name, fig in figures.items():
            plot.save(fig, name + suffix)
    print(f"图写入 {plot.FIGURES}")


if __name__ == "__main__":
    main()
