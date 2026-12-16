"""趋同斜率的玩家内与玩家间分解（分析 C），以及主要来源与总体均值
方向相反时的预测比较（分析 D）。

两项分析只用 forms20 的七个二元标记、整局留出和写给其他伙伴的消息，
不重新拟合任何模型。

分析 C 的单位是玩家 × 块 × 标记。X、Y 是论文式 (1) 的来源差与变化
（``evaluation.behavior``）：X 为块首之前 A 发给 P 的累计率减 R 偶数位
一半，Y 为块内写给其他伙伴的率减 R 奇数位一半，各率至少要有 2 条
有效消息。玩家 i 有 n_i 块，块均值为 X̄_i、Ȳ_i，全体块均值为 X̄、Ȳ：

    SS_W = Σ (X − X̄_i)²，          SP_W = Σ (X − X̄_i)(Y − Ȳ_i)，
    SS_B = Σ_i n_i (X̄_i − X̄)²，    SP_B = Σ_i n_i (X̄_i − X̄)(Ȳ_i − Ȳ)。

玩家内斜率 β_W = SP_W / SS_W，玩家间斜率 β_B = SP_B / SS_B，
w_W = SS_W / (SS_W + SS_B)，汇总斜率
β = (SP_W + SP_B) / (SS_W + SS_B) = w_W β_W + (1 − w_W) β_B。
w_W 是 X 的样本变异中玩家内的份额。按局重抽时，
每份副本里的玩家算作不同的玩家，等价于以抽中次数作局的频数权重。

分析 D 的单位是消息 × 标记，读取实验 B 存档的逐条预测：p₀ 是个人
基线 B0，p_A 是 B1，p_μ 是 Bμ。d_A = p_A − p₀ 与 d_μ = p_μ − p₀ 异号
且绝对值都超过 10⁻¹² 的坐标构成冲突集合，它只由预测决定。损失
(y − p)² 先在一条消息的冲突坐标上平均，再在局内按消息平均，最后
各局等权；主比较为 L(Bμ) − L(B1)，正值表示加入 A 的预测更好。等距
敏感性取 s = min(|d_A|, |d_μ|)、q_A = p₀ + sign(d_A) s、
q_μ = p₀ − sign(d_A) s，比较 (y − q_μ)² − (y − q_A)²，它等于
4 s sign(d_A) (y − p₀)。

两项分析的区间都按局有放回重抽，C 与 D 在局数相同时用同一组抽样。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import forms
from . import evaluation as ev
from . import history, social, windows
from . import history_social as hs
from .mechanisms import EPS as EPS_CLIP

# 论文“风格测量”一节的次序
MARKERS = (
    "laughter_message",
    "emoticon_message",
    "question_message",
    "exclamation_message",
    "emphatic_punctuation_message",
    "ellipsis_message",
    "terminal_period_message",
)
SCHEME = "leave_game_out"
SEED = 20261215
DRAWS = 5000
MOVE = 1e-12  # 预测移动的绝对值不超过此数记为不动
FLAT = 1e-12  # 平方和不超过此数记为不可识别
SLOPE_TOL, BRIER_TOL, IDENTITY_TOL, EXACT_TOL = 1e-6, 1e-7, 1e-8, 1e-12
VERSIONS = ("B0", "B1", "Bmu")
COMPARISONS = (
    # 角色、左、右；差为左减右，正值表示右侧损失更小
    ("main", "Bmu", "B1"),
    ("personal_vs_source", "B0", "B1"),
    ("personal_vs_mean", "B0", "Bmu"),
)
EQUAL_STEP = ("equal_step", "qmu", "qA")
STATISTICS = (
    "beta_pool",
    "beta_within",
    "beta_between",
    "w_within",
    "within_part",
    "between_part",
)
SUMS = ("n", "sx", "sy", "sxx", "sxy", "ssw", "spw")
# 分析说明给出的旧索引计数；可评分指七个标记中至少一项有效
PROTOCOL_COUNTS = {
    "events": 17289,
    "games": 12,
    "players": 67,
    "blocks": 1352,
    "primary_targets": 13520,
    "scorable": 13338,
    "scorable_to_source": 3568,
    "scorable_to_others": 9770,
}


# ---------- 分析 C ----------


def styles(s: hs.Data, values) -> tuple[ev.Behavior, np.ndarray]:
    """``values`` 是 (N, 20) 的消息风格（无效为 NaN）；返回行为统计的
    块结构和 (块, 20) 的 Y（写给其他伙伴）。"""
    beh = ev.behavior(s.messages, s.win, values, s.weight, s.minimum)
    rows = s.win.targets["row"].to_numpy()
    return beh, ev.block_styles(beh, values[rows])[0, 0]


def blocks(s: hs.Data, beh: ev.Behavior, y) -> pd.DataFrame:
    """X、Y 都有定义的块，每块每标记一行；number 是块在玩家内的
    序号。"""
    number = s.win.targets["block"].to_numpy()[s.tl.block_targets[:, 0]]
    parts = []
    for marker in MARKERS:
        j = forms.FORM_IDS.index(marker)
        k = np.flatnonzero(np.isfinite(beh.x[:, j]) & np.isfinite(y[:, j]))
        parts.append(
            pd.DataFrame(
                {
                    "marker": marker,
                    "block": k,
                    "game_id": beh.game[k],
                    "player": beh.player[k],
                    "number": number[k],
                    "x": beh.x[k, j],
                    "y": y[k, j],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def sums(frame: pd.DataFrame) -> pd.DataFrame:
    """一个标记的块按局汇总：块数 n、Σx、Σy、Σx²、Σxy，玩家内的
    SS_W、SP_W，玩家数和有玩家内变异（SS_W > 0）的玩家数。"""
    by = frame.groupby("player")
    dx = frame["x"] - by["x"].transform("mean")
    dy = frame["y"] - by["y"].transform("mean")
    f = frame.assign(
        xx=frame["x"] ** 2,
        xy=frame["x"] * frame["y"],
        ssw=dx**2,
        spw=dx * dy,
    )
    out = f.groupby("game_id").agg(
        n=("x", "size"),
        sx=("x", "sum"),
        sy=("y", "sum"),
        sxx=("xx", "sum"),
        sxy=("xy", "sum"),
        ssw=("ssw", "sum"),
        spw=("spw", "sum"),
        players=("player", "nunique"),
    )
    player = f.groupby(["game_id", "player"])["ssw"].sum()
    out["informative"] = (player > FLAT).groupby(level=0).sum()
    return out


def decompose(g: pd.DataFrame, weight) -> dict[str, np.ndarray]:
    """``weight`` 是 (局,) 或 (重复, 局) 的频数权重。"""
    w = np.asarray(weight, float)
    n, sx, sy, sxx, sxy, ssw, spw = (w @ g[c].to_numpy(float) for c in SUMS)
    sst = sxx - sx**2 / n
    spt = sxy - sx * sy / n
    ssb, spb = sst - ssw, spt - spw
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "ss_within": ssw,
            "ss_between": ssb,
            "w_within": ssw / sst,
            "beta_pool": spt / sst,
            "beta_within": np.where(ssw > FLAT, spw / ssw, np.nan),
            "beta_between": np.where(ssb > FLAT, spb / ssb, np.nan),
            "within_part": spw / sst,
            "between_part": spb / sst,
        }


def draws(n_games: int, seed: int = SEED, n: int = DRAWS) -> np.ndarray:
    """(n, 局) 的频数权重：每次有放回地抽 n_games 局。"""
    pick = np.random.default_rng(seed).integers(0, n_games, (n, n_games))
    weight = np.zeros((n, n_games))
    np.add.at(weight, (np.arange(n)[:, None], pick), 1.0)
    return weight


def within(frame: pd.DataFrame, seed: int, n: int) -> dict:
    """一个标记的分解、重抽区间和逐次去掉一局的范围。"""
    g = sums(frame)
    point = decompose(g, np.ones(len(g)))
    boot = decompose(g, draws(len(g), seed, n))
    omit = decompose(g, 1.0 - np.eye(len(g)))
    share = g["ssw"] / g["ssw"].sum()
    out = {
        "games": len(g),
        "players": int(g["players"].sum()),
        "blocks": int(g["n"].sum()),
        "informative_players": int(g["informative"].sum()),
        "informative_games": int((g["informative"] > 0).sum()),
        "ss_within": float(point["ss_within"]),
        "ss_between": float(point["ss_between"]),
        "max_game_share": float(share.max()),
        "max_game": int(share.idxmax()),
    }
    for key in STATISTICS:
        b = boot[key]
        ok = np.isfinite(b)
        out[key] = float(point[key])
        out[f"{key}_low"] = float(np.percentile(b[ok], 2.5))
        out[f"{key}_high"] = float(np.percentile(b[ok], 97.5))
        out[f"{key}_reps"] = int(ok.sum())
        out[f"{key}_omit_min"] = float(np.nanmin(omit[key]))
        out[f"{key}_omit_max"] = float(np.nanmax(omit[key]))
    return out


# ---------- 分析 D ----------


@dataclass(frozen=True)
class Forecasts:
    """整局留出中写给其他伙伴、可评分的测试目标（M 条）在七个标记上
    的预测，列按 ``MARKERS`` 的次序。"""

    target: np.ndarray  # (M,) 目标在 windows.targets 中的行
    message_id: np.ndarray  # (M,)
    fold: np.ndarray  # (M,)
    game: np.ndarray  # (M,) 局号 game_id
    player: np.ndarray  # (M,)
    p0: np.ndarray  # (M, 7) B0
    pa: np.ndarray  # (M, 7) B1
    pmu: np.ndarray  # (M, 7) Bμ
    y: np.ndarray  # (M, 7)，无效为 0
    valid: np.ndarray  # (M, 7)
    evidence: np.ndarray  # (M, 7) 此前 A 在该标记上的有效来信数


def stored(table: pd.DataFrame, s: hs.Data) -> Forecasts:
    """``predictions_B.csv.gz`` 中整局留出、写给其他伙伴的逐条预测，
    按消息编号和标记名称对齐；重复的键使 ``pivot`` 报错。"""
    t = table[(table["scheme"] == SCHEME) & ~table["to_source"]]
    t = t[t["version"].isin(VERSIONS)]
    wide = t.pivot(
        index="message_id", columns=["version", "axis"], values="prediction"
    )
    base = t[t["version"] == "B0"].pivot(
        index="message_id",
        columns="axis",
        values=["truth", "valid", "source_evidence"],
    )
    target = pd.Index(s.message_id).get_indexer(wide.index)
    order = np.argsort(target)
    ids = wide.index[order]
    target = target[order]
    wide, base = wide.loc[ids], base.loc[ids]
    meta = t[t["version"] == "B0"].groupby("message_id")["fold"].first()

    def columns(frame, name):
        return np.stack([frame[(name, m)].to_numpy() for m in MARKERS], axis=1)

    valid = columns(base, "valid").astype(bool)
    return Forecasts(
        target,
        s.message_id[target],
        meta.loc[wide.index].to_numpy(),
        s.game_id[target],
        s.player[target],
        columns(wide, "B0").astype(float),
        columns(wide, "B1").astype(float),
        columns(wide, "Bmu").astype(float),
        np.where(valid, columns(base, "truth").astype(float), 0.0),
        valid,
        columns(base, "source_evidence").astype(float),
    )


def rebuild(s: hs.Data, lambdas: pd.DataFrame, values=None):
    """从事件流重放实验 B 的整局留出预测：μ 取各折重拟合一侧的全部
    消息，λ 按折编号取自存档的 ``lambdas_B.csv``，不重新选择。

    ``values`` 给出时代替 ``s.values``（篡改检查用）。返回
    ``Forecasts`` 和 (M, 7) 的 h、a、μ。
    """
    values = s.values if values is None else values
    t = s.win.targets
    rows = t["row"].to_numpy()
    b = [forms.FORM_IDS.index(m) for m in MARKERS]
    vb, mask_all = values[:, b], s.valid[:, b]
    y = np.nan_to_num(vb[rows])
    mask = mask_all[rows]
    scorable = t["primary"].to_numpy() & mask.any(1)
    pre = history.prefix(s.tl, values, s.valid)
    pre = history.Prefix(pre.total[:, b], pre.count[:, b], pre.offset)
    inp = social.inputs(s.messages, s.win, s.tl, pre, vb, mask_all)
    lam = lambdas[lambdas["scheme"] == SCHEME].set_index("fold")
    k_all, fold_all, parts = [], [], {"p0": [], "pa": [], "pmu": []}
    extra = {"h": [], "a": [], "mu": []}
    for f in windows.folds(s.messages, s.win, SCHEME):
        k = np.flatnonzero(f.test & scorable & ~s.same)
        mu = hs.context(s, f.refit_messages)[0][b]
        r = social.rates(inp, k, mu, s.same, y, mask, s.game, "cpu")
        pairs = {
            v: (lam.loc[f.id, f"{v}_same"], lam.loc[f.id, f"{v}_cross"])
            for v in ("B1", "Bmu")
        }
        parts["p0"].append(social.mix(r, [(0.0, 0.0)])[0].numpy())
        parts["pa"].append(social.mix(r, [pairs["B1"]])[0].numpy())
        parts["pmu"].append(social.mix(r, [pairs["Bmu"]], True)[0].numpy())
        for name, v in (("h", r.h), ("a", r.a), ("mu", r.mu)):
            extra[name].append(v.numpy())
        k_all.append(k)
        fold_all.append(np.full(len(k), f.id, object))
    k = np.concatenate(k_all)
    order = np.argsort(k)
    k = k[order]

    def cat(x):
        return np.concatenate(x)[order]

    forecasts = Forecasts(
        k,
        s.message_id[k],
        cat(fold_all),
        s.game_id[k],
        s.player[k],
        cat(parts["p0"]),
        cat(parts["pa"]),
        cat(parts["pmu"]),
        np.where(mask[k], y[k], 0.0),
        mask[k],
        inp.source_count[k],
    )
    return forecasts, {name: cat(v) for name, v in extra.items()}


def moves(f: Forecasts) -> dict[str, np.ndarray]:
    """(M, 7) 的坐标分类：缺失（目标无效）、无证据（此前没有 A 的
    有效来信）、冲突、同向和至少一侧不动；后三类只含有证据的有效
    坐标。另给出 d_A 的方向（冲突坐标上 +1 表示 A 向上、μ 向下）。"""
    d_a, d_mu = f.pa - f.p0, f.pmu - f.p0
    sa = np.where(d_a > MOVE, 1, np.where(d_a < -MOVE, -1, 0))
    sm = np.where(d_mu > MOVE, 1, np.where(d_mu < -MOVE, -1, 0))
    known = f.valid & (f.evidence > 0)
    return {
        "missing": ~f.valid,
        "no_evidence": f.valid & (f.evidence == 0),
        "conflict": known & (sa * sm < 0),
        "same": known & (sa * sm > 0),
        "still": known & (sa * sm == 0),
        "direction": sa,
    }


def subsets(m: dict) -> dict[str, np.ndarray]:
    """评分子集：全部有效坐标、冲突坐标，以及按 A 的方向拆开的冲突
    坐标。"""
    conflict = m["conflict"]
    return {
        "all": ~m["missing"],
        "conflict": conflict,
        "conflict_source_up": conflict & (m["direction"] > 0),
        "conflict_source_down": conflict & (m["direction"] < 0),
    }


def game_losses(f: Forecasts, mask) -> pd.DataFrame:
    """``mask`` 坐标上各局的平均损失：先在消息内平均，再在局内按消息
    平均；没有坐标的消息不计入，没有消息的局不出现。qA、qmu 是等距
    敏感性的两个预测，closed 是其差的闭式，只在冲突坐标上有意义。"""
    d_a, d_mu = f.pa - f.p0, f.pmu - f.p0
    step = np.minimum(np.abs(d_a), np.abs(d_mu))
    sign = np.sign(d_a)
    predictions = {
        "B0": f.p0,
        "B1": f.pa,
        "Bmu": f.pmu,
        "qA": f.p0 + sign * step,
        "qmu": f.p0 - sign * step,
    }
    per = {
        k: history.message_mean((p - f.y) ** 2, mask)
        for k, p in predictions.items()
    }
    per["closed"] = history.message_mean(4 * step * sign * (f.y - f.p0), mask)
    keep = mask.any(1)
    frame = pd.DataFrame(
        {
            "game_id": f.game[keep],
            "player": f.player[keep],
            "coordinates": mask.sum(1)[keep],
            **{k: v[keep] for k, v in per.items()},
        }
    )
    return frame.groupby("game_id").agg(
        messages=("player", "size"),
        players=("player", "nunique"),
        coordinates=("coordinates", "sum"),
        **{k: (k, "mean") for k in per},
    )


def summary(delta, weight) -> dict:
    """各局配对差的等权均值、重抽区间（``weight`` 为频数权重）、正零
    负局数和逐次去掉一局的范围。"""
    d = np.asarray(delta, float)
    boot = weight @ d / weight.sum(1)
    omit = (d.sum() - d) / (len(d) - 1)
    mean = d.mean()
    return {
        "games": len(d),
        "delta": mean,
        "low": np.percentile(boot, 2.5),
        "high": np.percentile(boot, 97.5),
        "reps": int(np.isfinite(boot).sum()),
        "positive": int((d > history.TOLERANCE).sum()),
        "zero": int((np.abs(d) <= history.TOLERANCE).sum()),
        "negative": int((d < -history.TOLERANCE).sum()),
        "omit_min": omit.min(),
        "omit_max": omit.max(),
        "omit_flips_sign": bool(np.any(np.sign(omit) != np.sign(mean))),
    }


def opposition(f: Forecasts, seed: int, n: int):
    """各子集与对比的汇总行和逐局行。"""
    rows, games = [], []
    for name, mask in subsets(moves(f)).items():
        by = game_losses(f, mask)
        weight = draws(len(by), seed, n)
        pairs = COMPARISONS + ((EQUAL_STEP,) if name != "all" else ())
        for role, left, right in pairs:
            d = by[left] - by[right]
            rows.append(
                {
                    "subset": name,
                    "score": "Brier7"
                    if name == "all"
                    else ("conflict-subset Brier"),
                    "role": role,
                    "left": left,
                    "right": right,
                    "messages": int(by["messages"].sum()),
                    "coordinates": int(by["coordinates"].sum()),
                    "players": int(len(np.unique(f.player[mask.any(1)]))),
                    "loss_left": by[left].mean(),
                    "loss_right": by[right].mean(),
                    **summary(d.to_numpy(), weight),
                }
            )
        games.append(by.reset_index().assign(subset=name))
    return pd.DataFrame(rows), pd.concat(games, ignore_index=True)


def coverage(f: Forecasts) -> dict:
    """冲突筛选前后的消息、坐标、玩家和局数，各标记的分类计数，以及
    冲突坐标键的 SHA256。"""
    m = moves(f)
    conflict = m["conflict"]
    keep = conflict.any(1)
    per_marker = {
        marker: {
            name: int(m[name][:, j].sum())
            for name in ("missing", "no_evidence", "conflict", "same", "still")
        }
        | {
            "conflict_source_up": int(
                (conflict & (m["direction"] > 0))[:, j].sum()
            ),
            "conflict_source_down": int(
                (conflict & (m["direction"] < 0))[:, j].sum()
            ),
        }
        for j, marker in enumerate(MARKERS)
    }
    k, j = np.nonzero(conflict)
    keys = sorted(
        f"{f.fold[a]}|{f.game[a]}|{f.message_id[a]}|{MARKERS[b]}"
        for a, b in zip(k, j, strict=True)
    )
    return {
        "before": {
            "messages": len(f.target),
            "valid_coordinates": int(f.valid.sum()),
            "players": len(np.unique(f.player)),
            "games": len(np.unique(f.game)),
        },
        "after": {
            "messages": int(keep.sum()),
            "coordinates": int(conflict.sum()),
            "players": len(np.unique(f.player[keep])),
            "games": len(np.unique(f.game[keep])),
            "source_up": int((conflict & (m["direction"] > 0)).sum()),
            "source_down": int((conflict & (m["direction"] < 0)).sum()),
        },
        "valid_coordinates_by_class": {
            name: int(m[name].sum())
            for name in ("no_evidence", "conflict", "same", "still")
        },
        "missing_coordinates": int(m["missing"].sum()),
        "markers": per_marker,
        "conflict_keys_sha256": hashlib.sha256(
            "\n".join(keys).encode("utf-8")
        ).hexdigest(),
    }


# ---------- 核对 ----------


def check(name, analysis, value, expected, tol, gating=True) -> dict:
    """``tol`` 为 None 时要求完全相等。"""
    if tol is None:
        passed = value == expected
    else:
        passed = bool(abs(float(value) - float(expected)) <= tol)
    return {
        "name": name,
        "analysis": analysis,
        "value": value,
        "expected": expected,
        "tolerance": tol,
        "passed": bool(passed),
        "gating": gating,
    }


def common_counts(s: hs.Data) -> dict:
    """共同样本的逐级计数；可评分按七个二元标记中至少一项有效。"""
    t = s.win.targets
    rows = t["row"].to_numpy()
    b = [forms.FORM_IDS.index(m) for m in MARKERS]
    primary = t["primary"].to_numpy()
    scorable = primary & s.valid[rows][:, b].any(1)
    return {
        "events": len(s.messages),
        "games": int(s.messages["game_id"].nunique()),
        "players": len(s.win.players),
        "blocks": len(s.tl.block_sent),
        "targets": len(t),
        "tail_targets": int((~primary).sum()),
        "primary_targets": int(primary.sum()),
        "primary_without_valid_marker": int((primary & ~scorable).sum()),
        "scorable": int(scorable.sum()),
        "scorable_to_source": int((scorable & s.same).sum()),
        "scorable_to_others": int((scorable & ~s.same).sum()),
        "players_with_tied_source": int((s.win.players["tied"] > 1).sum()),
    }


def sample_path(s: hs.Data, beh: ev.Behavior, y) -> dict:
    """每个标记的块从 1,352 个完整块到 C 样本的逐级计数。"""
    rows = s.win.targets["row"].to_numpy()
    k = s.tl.block_targets
    out = {}
    for marker in MARKERS:
        j = forms.FORM_IDS.index(marker)
        to_others = (s.valid[rows][k][..., j] & ~s.same[k]).sum(1)
        out[marker] = {
            "blocks": len(k),
            "x_defined": int(np.isfinite(beh.x[:, j]).sum()),
            "reference_odd_defined": int(
                np.isfinite(beh.reference[:, j]).sum()
            ),
            "to_others_valid_at_least_minimum": int(
                (to_others >= s.minimum[j]).sum()
            ),
            "sample": int(
                (np.isfinite(beh.x[:, j]) & np.isfinite(y[:, j])).sum()
            ),
        }
    return out


def flip(values, row, marker) -> np.ndarray:
    out = values.copy()
    j = forms.FORM_IDS.index(marker)
    out[row, j] = 1.0 - out[row, j]
    return out


def later_receipt(s: hs.Data, beh: ev.Behavior) -> dict:
    """改动一条在块内到达的 A 来信的笑声：该块块首的 X 不变，下一块
    的 X 改变。"""
    m = s.messages
    index = m["absolute_message_index"].to_numpy()
    game, sender = m["game_id"].to_numpy(), m["speakers"].to_numpy()
    recipient = m["receivers"].to_numpy()
    rows = s.win.targets["row"].to_numpy()
    start = index[rows[s.tl.block_targets[:, 0]]]
    j = forms.FORM_IDS.index("laughter_message")
    player = s.tl.block_player
    for b in np.flatnonzero(player[:-1] == player[1:]):
        g, owner, source = s.win.players.loc[
            player[b], ["game_id", "owner", "source"]
        ]
        hit = np.flatnonzero(
            (game == g)
            & (sender == source)
            & (recipient == owner)
            & (index >= start[b])
            & (index < start[b + 1])
            & s.valid[:, j]
        )
        if len(hit):
            break
    changed, _ = styles(s, flip(s.values, hit[0], "laughter_message"))
    return {
        "block": int(b),
        "message_row": int(hit[0]),
        "block_start_x_unchanged": bool(
            np.array_equal(changed.x[b], beh.x[b], equal_nan=True)
        ),
        "next_block_x_changed": bool(changed.x[b + 1, j] != beh.x[b + 1, j]),
    }


def own_outcome(s: hs.Data, lambdas, f: Forecasts) -> dict:
    """改动一条测试目标自己的笑声：它的三个预测与冲突标记不变，同一
    玩家下一条目标的个人基线改变。"""
    j = MARKERS.index("laughter_message")
    mine = f.player == f.player[0]
    first = np.flatnonzero(mine & f.valid[:, j])[0]
    later = np.flatnonzero(mine)[np.flatnonzero(mine) > first][0]
    row = s.win.targets["row"].to_numpy()[f.target[first]]
    g, _ = rebuild(s, lambdas, flip(s.values, row, "laughter_message"))
    before, after = moves(f)["conflict"], moves(g)["conflict"]
    same = all(
        np.array_equal(getattr(g, p)[first], getattr(f, p)[first])
        for p in ("p0", "pa", "pmu")
    )
    return {
        "message_id": str(f.message_id[first]),
        "own_forecasts_unchanged": bool(same),
        "own_conflict_unchanged": bool(
            np.array_equal(before[first], after[first])
        ),
        "next_target_baseline_changed": bool(g.p0[later, j] != f.p0[later, j]),
    }


def reference_halves(s: hs.Data) -> bool:
    """R 按局内顺序排列，奇偶两半交错且不重叠。"""
    index = s.messages["absolute_message_index"].to_numpy()
    ok = True
    for r in s.win.reference:
        ok &= bool(np.all(np.diff(index[r]) > 0))
        ok &= not set(r[0::2]) & set(r[1::2])
        ok &= len(r[0::2]) == len(r[1::2]) == len(r) // 2
    return ok


def identities(frame: pd.DataFrame, beta_original) -> dict:
    """真人块上的分解恒等式：β 与原汇总 OLS、w_W β_W + (1 − w_W) β_B
    的最大差，以及 SS_B 的派生值与直接公式之差。"""
    worst = {"original": 0.0, "weighted": 0.0, "between": 0.0}
    for marker, part in frame.groupby("marker", sort=False):
        g = sums(part)
        d = decompose(g, np.ones(len(g)))
        j = forms.FORM_IDS.index(marker)
        worst["original"] = max(
            worst["original"], abs(d["beta_pool"] - beta_original[j])
        )
        mix = (
            d["w_within"] * d["beta_within"]
            + (1 - d["w_within"]) * d["beta_between"]
        )
        worst["weighted"] = max(worst["weighted"], abs(mix - d["beta_pool"]))
        means = part.groupby("player")["x"].agg(["size", "mean"])
        direct = (
            means["size"] * (means["mean"] - part["x"].mean()) ** 2
        ).sum()
        worst["between"] = max(worst["between"], abs(direct - d["ss_between"]))
    return {k: float(v) for k, v in worst.items()}


def static_within(frame: pd.DataFrame, s: hs.Data, beh, m9) -> dict:
    """每名玩家的 Y 固定为常数（任意常数，或 M9 的存档预测）时的
    玩家内斜率；M9 的汇总斜率另行给出。"""
    constant = np.random.default_rng(SEED).random(len(s.win.players))
    y9 = ev.block_styles(beh, m9)[0, 0]
    out = {"constant_max_abs": 0.0, "m9_max_abs": 0.0, "m9_pool": {}}
    for marker, part in frame.groupby("marker", sort=False):
        j = forms.FORM_IDS.index(marker)
        fixed = part.assign(y=constant[part["player"]])
        d = decompose(sums(fixed), np.ones(fixed["game_id"].nunique()))
        out["constant_max_abs"] = max(
            out["constant_max_abs"], abs(float(d["beta_within"]))
        )
        model = part.assign(y=y9[part["block"], j])
        d = decompose(sums(model), np.ones(model["game_id"].nunique()))
        out["m9_max_abs"] = max(
            out["m9_max_abs"], abs(float(d["beta_within"]))
        )
        out["m9_pool"][marker] = float(d["beta_pool"])
    return out


def full_sample(f: Forecasts, seed: int) -> dict:
    """完整非 A 样本上的 Brier7 对比，区间用原实验的种子与抽法。"""
    by = game_losses(f, f.valid)
    out = {}
    for _, left, right in COMPARISONS:
        d = (by[left] - by[right]).to_numpy()
        out[left, right] = {
            "loss_left": by[left].mean(),
            "loss_right": by[right].mean(),
            "messages": int(by["messages"].sum()),
            **history.summarize(d, seed),
        }
    return out


C_LABEL = "（{}，整局留出，写给其他伙伴）"
D_SUFFIX = "（整局留出，写给其他伙伴，全部测试目标）"
D_MODELS = {
    "B0 个人基线 → B1 共享来源权重": ("B0", "B1"),
    "Bμ 向总体均值收缩 → B1 共享来源权重": ("Bmu", "B1"),
    "B0 个人基线 → Bμ 向总体均值收缩": ("B0", "Bmu"),
}
D_METRICS = {
    "Brier7 差（左减右，正值表示右侧更好）": ("delta", BRIER_TOL, True),
    "Brier7 差，按局重抽 2.5% 分位": ("low", BRIER_TOL, False),
    "Brier7 差，按局重抽 97.5% 分位": ("high", BRIER_TOL, False),
    "Brier7，左侧": ("loss_left", BRIER_TOL, True),
    "Brier7，右侧": ("loss_right", BRIER_TOL, True),
    "Brier7 差为正的局数": ("positive", None, True),
    "Brier7 差为零的局数": ("zero", None, True),
    "Brier7 差为负的局数": ("negative", None, True),
    "Brier7 差，逐次去掉一局的最小值": ("omit_min", BRIER_TOL, True),
    "Brier7 差，逐次去掉一局的最大值": ("omit_max", BRIER_TOL, True),
}
LAMBDA_MODELS = {"B1 共享来源权重": "B1", "Bμ 向总体均值收缩": "Bmu"}


def against_reference(reference, beta, n_blocks, full, lambdas) -> list:
    """把校验表的每一行对到这里的重算值；区间行只作参照。"""
    labels = {m: forms.FORMS[forms.FORM_IDS.index(m)].name for m in MARKERS}
    slope = {f"跨对象斜率 β{C_LABEL.format(labels[m])}": m for m in MARKERS}
    count = {f"可用块数{C_LABEL.format(labels[m])}": m for m in MARKERS}
    lam = lambdas[lambdas["scheme"] == SCHEME].set_index("fold")
    out = []
    for r in reference.itertuples(index=False):
        name = f"reference:{r.check}:{r.source_csv_record_including_header}"
        if r.check == "C_blocks" and r.metric in slope:
            j = forms.FORM_IDS.index(slope[r.metric])
            out.append(check(name, "C", beta[j], r.value, SLOPE_TOL))
        elif r.check == "C_blocks":
            j = forms.FORM_IDS.index(count[r.metric])
            out.append(check(name, "C", int(n_blocks[j]), int(r.value), None))
        elif r.check == "D_all":
            key, tol, gating = D_METRICS[r.metric.removesuffix(D_SUFFIX)]
            value = full[D_MODELS[r.model]][key]
            expected = r.value if tol is not None else int(r.value)
            out.append(check(name, "D", value, expected, tol, gating))
        else:
            fold = r.metric.split("，")[-1].removesuffix("）")
            v = LAMBDA_MODELS[r.model]
            value = float(lam.loc[fold, f"{v}_cross"])
            out.append(check(name, "D", value, float(r.value), None))
    return out


def provenance(reference: pd.DataFrame, results: pd.DataFrame) -> bool:
    """校验表的每一行与它所摘自的结果表在同一记录号上一致（记录号
    含表头，结果表第 r 条记录是 DataFrame 的第 r − 2 行）。"""
    rows = results.iloc[reference["source_csv_record_including_header"] - 2]
    return bool(
        (rows["实验"].to_numpy() == reference["experiment"].to_numpy()).all()
        and (rows["模型"].to_numpy() == reference["model"].to_numpy()).all()
        and (rows["指标"].to_numpy() == reference["metric"].to_numpy()).all()
        and np.array_equal(
            rows["值"].to_numpy(float), reference["value"].to_numpy(float)
        )
    )


def direction_rule(f: Forecasts, extra: dict) -> dict:
    """有证据、三个预测都未裁剪时，冲突与 (a − h)(μ − h) < 0 是否
    一致；不一致的坐标数和参与比较的坐标数。"""
    m = moves(f)
    inside = np.ones_like(f.valid)
    for p in (f.p0, f.pa, f.pmu):
        inside &= (p > EPS_CLIP) & (p < 1 - EPS_CLIP)
    known = f.valid & (f.evidence > 0) & inside
    rule = (extra["a"] - extra["h"]) * (extra["mu"] - extra["h"]) < 0
    return {
        "coordinates": int(known.sum()),
        "mismatches": int((known & (m["conflict"] != rule)).sum()),
    }


def audit(s, human, contrasts, lambdas, table, m9, reference, results):
    """第 1 节的核对：共同样本、C 的人类斜率与样本路径、D 的存档预测
    与重放、旧结果校验表，以及两项分析的不变量。返回各级计数、
    核对列表和每项分析的状态（verified 或 variant）。"""
    beh, y = styles(s, s.values)
    frame = blocks(s, beh, y)
    real = s.values[s.win.targets["row"].to_numpy()]
    beta = ev.slopes(beh, real)[0][0]
    n_blocks = ev.counts(beh, real)[0]
    f = stored(table, s)
    g, extra = rebuild(s, lambdas)
    full = full_sample(f, history.SEED + 2)
    counts = common_counts(s)
    checks = [
        check(f"count:{k}", "common", counts[k], v, None)
        for k, v in PROTOCOL_COUNTS.items()
    ]
    checks.append(
        check(
            "reference_rows_match_results",
            "common",
            provenance(reference, results),
            True,
            None,
        )
    )

    # C：人类斜率、样本与恒等式
    old = human[(human["scheme"] == SCHEME) & (human["scope"] == "to_others")]
    old = old.set_index("axis")
    for m in MARKERS:
        j = forms.FORM_IDS.index(m)
        checks += [
            check(f"stored_beta:{m}", "C", beta[j], old.loc[m, "beta"], 1e-12),
            check(
                f"stored_blocks:{m}",
                "C",
                int(n_blocks[j]),
                int(old.loc[m, "blocks"]),
                None,
            ),
            check(
                f"sample_blocks:{m}",
                "C",
                int((frame["marker"] == m).sum()),
                int(n_blocks[j]),
                None,
            ),
        ]
    ident = identities(frame, beta)
    static = static_within(frame, s, beh, m9)
    later = later_receipt(s, beh)
    checks += [
        check(
            "identity:pool_vs_original_ols",
            "C",
            ident["original"],
            0.0,
            IDENTITY_TOL,
        ),
        check(
            "identity:weighted_parts",
            "C",
            ident["weighted"],
            0.0,
            IDENTITY_TOL,
        ),
        check(
            "identity:between_direct", "C", ident["between"], 0.0, IDENTITY_TOL
        ),
        check(
            "static:constant_within_slope",
            "C",
            static["constant_max_abs"],
            0.0,
            IDENTITY_TOL,
        ),
        check(
            "static:m9_within_slope",
            "C",
            static["m9_max_abs"],
            0.0,
            IDENTITY_TOL,
        ),
        check(
            "keys_unique:C",
            "C",
            not frame.duplicated(["marker", "player", "number"]).any(),
            True,
            None,
        ),
        check(
            "block_order_matches_timeline",
            "C",
            bool(np.array_equal(beh.player, s.tl.block_player)),
            True,
            None,
        ),
        check(
            "reference_halves_interleaved_disjoint",
            "C",
            reference_halves(s),
            True,
            None,
        ),
        check(
            "later_receipt:block_start_x_unchanged",
            "C",
            later["block_start_x_unchanged"],
            True,
            None,
        ),
        check(
            "later_receipt:next_block_x_changed",
            "C",
            later["next_block_x_changed"],
            True,
            None,
        ),
    ]

    # D：存档预测、重放、全样本 Brier7 与 λ
    keys = ["scheme", "fold", "game_id", "message_id", "axis", "version"]
    checks += [
        check(
            "keys_unique:D", "D", not table.duplicated(keys).any(), True, None
        ),
        check(
            "count:D_messages",
            "D",
            len(f.target),
            PROTOCOL_COUNTS["scorable_to_others"],
            None,
        ),
        check(
            "rebuild:targets",
            "D",
            bool(np.array_equal(g.target, f.target)),
            True,
            None,
        ),
        check(
            "rebuild:folds",
            "D",
            bool(np.array_equal(g.fold, f.fold)),
            True,
            None,
        ),
        check(
            "rebuild:truth_valid_evidence",
            "D",
            bool(
                np.array_equal(g.y, f.y)
                and np.array_equal(g.valid, f.valid)
                and np.array_equal(g.evidence, f.evidence)
            ),
            True,
            None,
        ),
    ]
    for p in ("p0", "pa", "pmu"):
        diff = float(np.abs(getattr(g, p) - getattr(f, p)).max())
        checks.append(check(f"rebuild:{p}", "D", diff, 0.0, 1e-12))
    rule = direction_rule(f, extra)
    checks.append(
        check("conflict_equals_sign_rule", "D", rule["mismatches"], 0, None)
    )
    old_b = contrasts[
        (contrasts["scheme"] == SCHEME)
        & (contrasts["experiment"] == "B")
        & (contrasts["subset"] == "all")
        & (contrasts["scope"] == "to_others")
        & (contrasts["metric"] == "brier7")
    ]
    for (left, right), ours in full.items():
        row = old_b[(old_b["left"] == left) & (old_b["right"] == right)]
        row = row.iloc[0]
        for key in (
            "loss_left",
            "loss_right",
            "delta",
            "omit_min",
            "omit_max",
            "low",
            "high",
        ):
            checks.append(
                check(
                    f"stored_contrast:{left}-{right}:{key}",
                    "D",
                    ours[key],
                    row[key],
                    1e-12,
                    key not in ("low", "high"),
                )
            )
        for key in ("messages", "games", "positive", "zero", "negative"):
            checks.append(
                check(
                    f"stored_contrast:{left}-{right}:{key}",
                    "D",
                    int(ours[key]),
                    int(row[key]),
                    None,
                )
            )
    own = own_outcome(s, lambdas, f)
    checks += [
        check(
            "own_outcome:forecasts_unchanged",
            "D",
            own["own_forecasts_unchanged"],
            True,
            None,
        ),
        check(
            "own_outcome:conflict_unchanged",
            "D",
            own["own_conflict_unchanged"],
            True,
            None,
        ),
        check(
            "own_outcome:next_baseline_changed",
            "D",
            own["next_target_baseline_changed"],
            True,
            None,
        ),
    ]
    checks += against_reference(reference, beta, n_blocks, full, lambdas)

    status = {}
    for a in ("C", "D"):
        failed = [
            c["name"]
            for c in checks
            if c["analysis"] in ("common", a)
            and c["gating"]
            and not c["passed"]
        ]
        status[a] = {
            "status": "variant" if failed else "verified",
            "failed": failed,
        }
    return {
        "counts": counts,
        "sample_path": sample_path(s, beh, y),
        "invariants": {
            "identities": ident,
            "static": static,
            "later_receipt": later,
            "own_outcome": own,
            "direction_rule": rule,
        },
        "checks": checks,
        "status": status,
    }
