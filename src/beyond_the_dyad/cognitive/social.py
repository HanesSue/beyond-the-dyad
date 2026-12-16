"""社会输入的增量预测（实验 B，docs/03 第 4 节）。

每条目标消息之前，个人基线 h 是逐条 M1：读 P 此前全部本人发送。来源率

    a_j = (κ_A μ_j + Σ x_ij) / (κ_A + n_Aj)，κ_A = 5，

求和与计数只用从开局到此刻之前 A 写给 P 的有效坐标。预测为
p = h + λ(a − h)，n_Aj = 0 的坐标输出 h。B0 取 λ = 0；B1 两条路线（写给
A、写给其他伙伴）共用 λ；B2 只在写给 A 时用 λ；B3 两条路线各有一个 λ。
Bμ 把 a 换成 μ，来源门控不变，按 B1 的流程单独拟合。λ 跨玩家、局和
七个二元维度共用，在固定网格上按全部收件人的逐局等权 Brier7 选择，
相差不超过 10⁻¹² 时取较小者（B3 按 (λ_same, λ_cross) 的字典序）。λ 是
预测器给来源频率的混合权重。

匹配来源 C：对每个测试块与实际收信人 B，候选为块首之前给 P 写过至少
5 条的同局玩家，排除 P、A 和 B，按块首之前的来信数、平均词数和各年份
占比与 A 的距离取最近的至多 3 人，固定种子抽 200 次。对块内每条目标，
A 与 C 各取此前最近的 min(n_Aj, n_Cj) 条有效观测算来源率，λ 沿用 B1，
不重新拟合；两边都没有观测的坐标不评分。

信号恢复：h、a、折、收件人和掩码固定，以已知的 λ* 生成二元响应，
在重拟合目标上按同一网格重选 λ，在测试目标上评分。
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd
import torch

from .history import Prefix, Timeline, shrunk
from .mechanisms import EPS
from .windows import Windows

LAMBDAS = (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0)
KAPPA_SOURCE = 5.0
TIE = 1e-12
MIN_SOURCE = 5
NEAREST = 3
MATCH_DRAWS = 200
SIGNAL = (0.0, 0.02, 0.05, 0.10)
SIGNAL_REPS = 100
SIGNAL_CHUNK = 25
VERSIONS = ("B0", "B1", "B2", "B3", "Bmu")


@dataclass(frozen=True)
class Stream:
    """P 从一个来源收到的消息，按局内顺序。"""

    index: np.ndarray  # (R,) 局内序号
    count: np.ndarray  # (R + 1, D) 前 r 条的有效数
    total: np.ndarray  # (R + 1, D) 前 r 条的有效值之和
    ordered: np.ndarray  # (R + 1, D) 各维前 c 个有效值之和

    def before(self, index) -> np.ndarray:
        return np.searchsorted(self.index, index)

    def last(self, n, k) -> np.ndarray:
        """前 n 条中各维最近 k 个有效值之和 (T, D)。"""
        c = self.count[n].astype(int)
        upper = np.take_along_axis(self.ordered, c, 0)
        lower = np.take_along_axis(self.ordered, c - k.astype(int), 0)
        return upper - lower


def stream(index, values, valid) -> Stream:
    """``values``、``valid`` 是按局内顺序排列的来信 (R, D)。"""
    x = np.where(valid, values, 0.0)
    zero = np.zeros((1, x.shape[1]))
    ordered = np.zeros((len(x) + 1, x.shape[1]))
    for j in range(x.shape[1]):
        kept = x[valid[:, j], j]
        ordered[1 : len(kept) + 1, j] = np.cumsum(kept)
    return Stream(
        index,
        np.vstack([zero, np.cumsum(valid, 0)]),
        np.vstack([zero, np.cumsum(x, 0)]),
        ordered,
    )


def received(messages, game, owner, source, values, valid) -> Stream:
    rows = np.flatnonzero(
        (messages["game_id"].to_numpy() == game)
        & (messages["receivers"].to_numpy() == owner)
        & (messages["speakers"].to_numpy() == source)
    )
    index = messages["absolute_message_index"].to_numpy()[rows]
    return stream(index, values[rows], valid[rows])


@dataclass(frozen=True)
class Inputs:
    """每条目标（K）此前的本人发送与 A 的来信，与 μ 无关。"""

    own_total: np.ndarray  # (K, D)
    own_count: np.ndarray
    source_total: np.ndarray
    source_count: np.ndarray


def inputs(messages, win: Windows, tl: Timeline, pre: Prefix, values, valid):
    t = win.targets
    player = t["player"].to_numpy()
    index = messages["absolute_message_index"].to_numpy()[t["row"]]
    at = pre.offset[player] + tl.target_sent
    source_total = np.zeros((len(t), values.shape[1]))
    source_count = np.zeros_like(source_total)
    for p, (g, owner, source) in enumerate(
        win.players[["game_id", "owner", "source"]].itertuples(index=False)
    ):
        s = received(messages, g, owner, source, values, valid)
        k = np.flatnonzero(player == p)
        n = s.before(index[k])
        source_total[k], source_count[k] = s.total[n], s.count[n]
    return Inputs(pre.total[at], pre.count[at], source_total, source_count)


@dataclass(frozen=True)
class Rates:
    """一组目标在某个 μ 下的 h、a 与来源门控（张量，二元坐标）。"""

    h: torch.Tensor  # (K, D)
    a: torch.Tensor
    mu: torch.Tensor  # (K, D)
    gate: torch.Tensor  # (K, D) 此前收到过 A 在该坐标的有效观测
    same: torch.Tensor  # (K,) 写给 A
    y: torch.Tensor  # (K, D)，无效为 0
    mask: torch.Tensor  # (K, D)
    game: torch.Tensor  # (K,) 局的编号 0..局数−1


def rates(inp: Inputs, rows, mean, same, y, mask, game, device) -> Rates:
    """``rows`` 为目标的位置，``mean`` 为 (D,) 或 (len(rows), D)。"""
    mean = np.broadcast_to(mean, (len(rows), inp.own_total.shape[1]))
    h = shrunk(inp.own_total[rows], inp.own_count[rows], mean)
    a = (KAPPA_SOURCE * mean + inp.source_total[rows]) / (
        KAPPA_SOURCE + inp.source_count[rows]
    )

    def tensor(v, dtype=torch.float64):
        v = np.ascontiguousarray(v)
        return torch.as_tensor(v, dtype=dtype, device=device)

    return Rates(
        tensor(h),
        tensor(a),
        tensor(mean),
        tensor(inp.source_count[rows] > 0, torch.bool),
        tensor(same[rows], torch.bool),
        tensor(np.where(mask[rows], y[rows], 0.0)),
        tensor(mask[rows], torch.bool),
        tensor(game[rows], torch.long),
    )


def subset(r: Rates, mask) -> Rates:
    return Rates(*(getattr(r, f.name)[mask] for f in fields(Rates)))


def mix(r: Rates, pairs, toward_mean=False) -> torch.Tensor:
    """(C, K, D) 每组 (λ_same, λ_cross) 下的预测。"""
    pairs = torch.as_tensor(pairs, dtype=torch.float64, device=r.h.device)
    lam = torch.where(r.same[None, :], pairs[:, :1], pairs[:, 1:])
    a = r.mu if toward_mean else r.a
    p = torch.where(r.gate, r.h + lam[..., None] * (a - r.h), r.h)
    return p.clamp(EPS, 1 - EPS)


def brier(p, y, r: Rates) -> torch.Tensor:
    """(…, K) 每条消息在 ``r`` 的有效二元坐标上的平均 Brier 分。"""
    m = r.mask.to(p.dtype)
    return ((p - y) ** 2 * m).sum(-1) / m.sum(-1)


def by_game(loss, game, n_games) -> torch.Tensor:
    """(…, 局) 沿最后一维在局内按消息平均；没有消息的局为 NaN。"""
    total = loss.new_zeros(*loss.shape[:-1], n_games)
    total = total.index_add(-1, game, loss)
    return total / torch.bincount(game, minlength=n_games).to(loss.dtype)


def game_mean(loss, game, n_games) -> torch.Tensor:
    """局内按消息平均，再对出现的局等权平均。"""
    return by_game(loss, game, n_games).nanmean(-1)


def candidates(version) -> np.ndarray:
    """(C, 2) 网格上的 (λ_same, λ_cross)，按选择的先后顺序排列。"""
    g = np.array(LAMBDAS)
    if version in ("B1", "Bmu"):
        return np.c_[g, g]
    if version == "B2":
        return np.c_[g, np.zeros_like(g)]
    return np.array([(s, c) for s in g for c in g])


def choose(objective) -> int:
    """损失最小者；相差不超过 TIE 时取排在前面的较小 λ。"""
    objective = np.asarray(objective)
    return int(np.flatnonzero(objective <= objective.min() + TIE)[0])


def objective(r: Rates, version, n_games) -> np.ndarray:
    p = mix(r, candidates(version), version == "Bmu")
    return game_mean(brier(p, r.y, r), r.game, n_games).cpu().numpy()


@dataclass(frozen=True)
class Selection:
    rows: pd.DataFrame  # 每个版本、阶段与候选的损失
    lambdas: dict  # 版本 → 重拟合阶段选出的 (λ_same, λ_cross)


def select(fit: Rates, validation: Rates, refit: Rates, n_games) -> Selection:
    """拟合目标上选 λ，在验证目标上记录每个候选的损失，再在重拟合
    目标上按同一规则重选。"""
    rows, lambdas = [], {"B0": (0.0, 0.0)}
    for version in VERSIONS[1:]:
        pairs = candidates(version)
        train = objective(fit, version, n_games)
        held = objective(validation, version, n_games)
        final = objective(refit, version, n_games)
        first, chosen = choose(train), choose(final)
        lambdas[version] = tuple(pairs[chosen])
        for stage, loss, pick in (
            ("fit", train, first),
            ("validation", held, first),
            ("refit", final, chosen),
        ):
            rows.append(
                pd.DataFrame(
                    {
                        "version": version,
                        "stage": stage,
                        "lambda_same": pairs[:, 0],
                        "lambda_cross": pairs[:, 1],
                        "brier7": loss,
                        "chosen": np.arange(len(pairs)) == pick,
                    }
                )
            )
    return Selection(pd.concat(rows, ignore_index=True), lambdas)


def predict(r: Rates, lambdas: dict) -> dict[str, np.ndarray]:
    """各版本在 ``r`` 上的预测 (K, D)。"""
    return {
        v: mix(r, [lambdas[v]], v == "Bmu")[0].cpu().numpy() for v in VERSIONS
    }


@dataclass(frozen=True)
class Matching:
    candidates: pd.DataFrame  # 每个 (块, 收信人, 候选) 一行
    groups: pd.DataFrame  # 每个 (块, 收信人) 一行


def _profile(senders, words, years, levels) -> pd.DataFrame:
    """每个来源的来信数、平均词数与各年份占比。"""
    frame = pd.DataFrame({"sender": senders, "words": words, "year": years})
    shares = pd.crosstab(frame["sender"], frame["year"], normalize="index")
    shares = shares.reindex(columns=levels, fill_value=0.0)
    stats = frame.groupby("sender").agg(
        n=("words", "size"), words=("words", "mean")
    )
    return stats.join(shares)


PARTS = ("count_part", "length_part", "year_part")


def match(messages, win: Windows, tl: Timeline, words, groups, seed):
    """``groups`` 有 block 与 recipient 两列，每行一个测试块内的非 A
    收信人。距离只用块首之前的来信数、平均词数和年份，不读风格值。"""
    sender = messages["speakers"].to_numpy()
    recipient = messages["receivers"].to_numpy()
    index = messages["absolute_message_index"].to_numpy()
    game = messages["game_id"].to_numpy()
    year = messages["years"].to_numpy()
    levels = np.unique(year)
    start = index[win.targets["row"].to_numpy()[tl.block_targets[:, 0]]]
    rng = np.random.default_rng(seed)
    rows, summary, profiles = [], [], {}
    ordered = groups.sort_values(["block", "recipient"])
    for b, b_name in ordered.itertuples(index=False):
        p = tl.block_player[b]
        g, owner, source = win.players.loc[p, ["game_id", "owner", "source"]]
        if b not in profiles:
            got = np.flatnonzero(
                (game == g) & (recipient == owner) & (index < start[b])
            )
            profiles[b] = _profile(sender[got], words[got], year[got], levels)
        prof = profiles[b]
        a = prof.loc[source]
        pool = prof[
            (prof["n"] >= MIN_SOURCE)
            & ~prof.index.isin([owner, source, b_name])
        ]
        table = pd.DataFrame(
            {
                "candidate": pool.index,
                "count_part": np.abs(np.log((pool["n"] + 1) / (a["n"] + 1))),
                "length_part": np.abs(
                    np.log((pool["words"] + 1) / (a["words"] + 1))
                ),
                "year_part": 0.5
                * (pool[levels] - a[levels]).abs().sum(axis=1),
                "candidate_n": pool["n"],
                "candidate_words": pool["words"],
            }
        ).reset_index(drop=True)
        table["distance"] = table[list(PARTS)].sum(axis=1)
        table = table.sort_values(["distance", "candidate"], kind="stable")
        chosen = table.head(NEAREST).copy()
        if len(chosen) > 1:
            draws = rng.integers(0, len(chosen), MATCH_DRAWS)
            draws = np.bincount(draws, minlength=len(chosen))
        else:
            draws = np.ones(len(chosen), int)
        rows.append(
            chosen.assign(
                draws=draws,
                weight=draws / max(draws.sum(), 1),
                rank=np.arange(len(chosen)),
                block=b,
                player=p,
                recipient=b_name,
                source=source,
                source_n=a["n"],
                source_words=a["words"],
            )
        )
        summary.append(
            {
                "block": b,
                "player": p,
                "recipient": b_name,
                "eligible": len(table),
                "matched": len(chosen),
                **{f"{c}_eligible": table[c].mean() for c in PARTS},
                **{f"{c}_matched": chosen[c].mean() for c in PARTS},
            }
        )
    return Matching(pd.concat(rows, ignore_index=True), pd.DataFrame(summary))


def matched_losses(messages, win, m: Matching, targets, values, valid, fixed):
    """每个 (目标, 候选) 在共同支持上的 Brier7。

    ``targets`` 有 target（目标位置）、block 与 recipient 三列；
    ``fixed`` 是名称到按目标位置索引的数组的映射：mu (K, D)、
    lambda (K,)（所在折 B1 的 λ）以及不依赖 C 的版本的预测 (K, D)，
    其中 B0 即 h。这些版本只在同一支持上重新评分。``values``、
    ``valid`` 只含二元坐标。
    """
    index = messages["absolute_message_index"].to_numpy()
    rows = win.targets["row"].to_numpy()
    versions = [v for v in fixed if v not in ("mu", "lambda")]
    pair = targets.merge(m.candidates, on=["block", "recipient"])
    streams, out = {}, []
    for (p, c), part in pair.groupby(["player", "candidate"], sort=True):
        g, owner, source = win.players.loc[p, ["game_id", "owner", "source"]]
        for name in (source, c):
            if (p, name) not in streams:
                streams[p, name] = received(
                    messages, g, owner, name, values, valid
                )
        sa, sc = streams[p, source], streams[p, c]
        k = part["target"].to_numpy()
        when = index[rows[k]]
        na, nc = sa.before(when), sc.before(when)
        size = np.minimum(sa.count[na], sc.count[nc])
        support = (size > 0) & valid[rows[k]]
        h, mu = fixed["B0"][k], fixed["mu"][k]
        lam = fixed["lambda"][k][:, None]
        predictions = {}
        for name, s, n in (("A_matched", sa, na), ("C_matched", sc, nc)):
            rate = (KAPPA_SOURCE * mu + s.last(n, size)) / (
                KAPPA_SOURCE + size
            )
            predictions[name] = np.clip(h + lam * (rate - h), EPS, 1 - EPS)
        predictions.update({v: fixed[v][k] for v in versions})
        y = np.where(support, values[rows[k]], 0.0)
        n = support.sum(1)
        frame = part[["target", "block", "recipient", "candidate", "weight"]]
        frame = frame.assign(
            support=n,
            source_valid=sa.count[na].mean(1),
            candidate_valid=sc.count[nc].mean(1),
            matched_valid=size.mean(1),
        )
        for name, q in predictions.items():
            loss = np.where(support, (q - y) ** 2, 0.0).sum(1)
            frame[name] = np.where(n > 0, loss / np.maximum(n, 1), np.nan)
        out.append(frame)
    return pd.concat(out, ignore_index=True)


def per_target(losses: pd.DataFrame, columns) -> pd.DataFrame:
    """按抽中次数加权，对有支持的候选平均；support_rate 为有支持的
    抽中比例，没有支持的目标各列为 NaN。"""
    w = losses["weight"] * (losses["support"] > 0)
    frame = losses[["target"]].assign(w=w, weight=losses["weight"])
    for c in columns:
        frame[c] = losses[c].fillna(0.0) * w
    agg = frame.groupby("target").sum()
    out = agg[list(columns)].div(agg["w"].where(agg["w"] > 0), axis=0)
    out["support_rate"] = agg["w"] / agg["weight"]
    return out


def recovery(r: Rates, test: Rates, lam_true, reps, seed, n_games):
    """以 ``lam_true`` 在 ``r`` 与 ``test`` 上生成二元响应，在 ``r``
    上按网格重选 λ。返回每次重复选出的 λ (reps,)、``test`` 上的逐局
    Δ = Brier7(B0) − Brier7(B1) (reps, 局) 及这些局的编号。"""
    device = r.h.device
    generator = torch.Generator(device).manual_seed(seed)
    grid = torch.as_tensor(LAMBDAS, dtype=torch.float64, device=device)
    truth = mix(r, [(lam_true, lam_true)])[0]
    truth_test = mix(test, [(lam_true, lam_true)])[0]
    fitted = mix(r, candidates("B1"))
    chosen, deltas = [], []
    for start in range(0, reps, SIGNAL_CHUNK):
        n = min(SIGNAL_CHUNK, reps - start)
        y, y_test = _draw(truth, n, generator), _draw(truth_test, n, generator)
        objective = torch.stack(
            [game_mean(brier(p, y, r), r.game, n_games) for p in fitted]
        )
        pick = objective <= objective.min(0).values + TIE
        lam = grid[pick.to(torch.int8).argmax(0)]
        p1 = test.h + lam[:, None, None] * (test.a - test.h)
        p1 = torch.where(test.gate, p1, test.h).clamp(EPS, 1 - EPS)
        gain = brier(test.h, y_test, test) - brier(p1, y_test, test)
        deltas.append(by_game(gain, test.game, n_games))
        chosen.append(lam)
    present = torch.unique(test.game).cpu().numpy()
    return (
        torch.cat(chosen).cpu().numpy(),
        torch.cat(deltas).cpu().numpy()[:, present],
        present,
    )


def _draw(p, n, generator) -> torch.Tensor:
    u = torch.rand(
        (n, *p.shape), generator=generator, device=p.device, dtype=p.dtype
    )
    return (u < p).to(p.dtype)
