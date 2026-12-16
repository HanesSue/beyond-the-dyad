"""留出预测的评分、行为统计、条件重放与输入替换（docs/03 第 4 节）。

逐条评分只用可评分的主目标，指标在局内按消息平均，再各局等权。
sCRPS 按训练尺度标准化：二元项的 CRPS 等于 Brier 分，比率项用 64 次
抽样的有限样本修正估计，嵌入用正态分布的解析式。能量分数在标准化
之后的有效坐标上由同一组抽样估计。

行为统计是跨对象斜率 β：对每个目标块，横轴 X 为块开始之前 A 发给 P
的累计风格减去 R 偶数位一半（第 2、4、… 条），纵轴 Y 为 P 在块内给
非 A（或给 A）的风格减去 R 奇数位一半；β 是 Y 对 X 带截距的最小二乘
斜率。块内风格按机会数合并，机会数不足该项最少机会数时缺失。模型的 β
把 P 的目标消息换成模型的值，X 与 R 保持真实。人类 β 的单侧检验用按
局聚类的野自助 t（限制零假设，Webb 六点权重）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse
import torch

from . import mechanisms as mech
from .fitting import Data, tensors
from .streams import Streams
from .windows import Windows

DRAWS = 64
REPLAYS = 32
BOOTSTRAP = 9999
COVERAGE = (0.5, 0.8, 0.95)
SCOPES = ("to_others", "to_source")
PERIOD = "terminal_period_message"
METRICS = (
    "scrps",
    "smae",
    "smse",
    "brier7",
    "logloss7",
    "cover50",
    "cover80",
    "cover95",
    "energy",
)


def neutral(s: Streams, ctx: mech.Context, replaced) -> torch.Tensor:
    """``replaced`` 选中的收信，有效坐标换成训练均值 μ。"""
    v = s.receipt_valid * replaced[:, None]
    return s.receipt_values * (1 - v) + ctx.mean * v


def from_source(s: Streams, win: Windows) -> torch.Tensor:
    """(R,) 收信来自该玩家的主要来源 A。"""
    code = np.searchsorted(np.array(s.partners), win.players["source"])
    code = torch.as_tensor(code, device=s.receipt_player.device)
    return s.receipt_partner == code[s.receipt_player]


def predict(model, s: Streams, folds, fits, replaced=None) -> np.ndarray:
    """各折测试目标的预测均值 (K, D)，其余为 NaN。

    ``replaced``（R,）给出时，这些收信的有效坐标换成该折的 μ。
    """
    out = np.full((s.n_targets, len(fits[0].context.mean)), np.nan)
    for fold, ff in zip(folds, fits, strict=True):
        sub = s.select(fold.test)
        if replaced is not None:
            sub = sub.with_receipts(neutral(sub, ff.context, replaced))
        params = tensors(ff.refit.parameters, sub.target_row.device)
        with torch.no_grad():
            out[fold.test] = (
                mech.means(model, sub, ff.context, params).cpu().numpy()
            )
    return out


def _fair_crps(draws, y):
    """有限样本修正的 CRPS；``draws`` 为 (n, ...)。"""
    n = draws.shape[0]
    spread = torch.sort(draws, dim=0).values
    rank = torch.arange(1, n + 1, dtype=draws.dtype, device=draws.device)
    rank = (2 * rank - n - 1).reshape(-1, *[1] * (draws.ndim - 1))
    return (draws - y).abs().mean(0) - (rank * spread).sum(0) / (n * (n - 1))


def _energy(draws, y, valid, scale):
    """有效坐标标准化之后的能量分数 (K,)。"""
    v = valid.to(draws.dtype)
    x = draws * v / scale
    y = torch.where(valid, y, 0.0) * v / scale
    n = x.shape[0]
    first = torch.linalg.vector_norm(x - y, dim=-1).mean(0)
    x = x.transpose(0, 1)
    second = torch.cdist(x, x).sum((1, 2)) / (n * (n - 1))
    return first - 0.5 * second


def _row(values, valid):
    v = valid.to(values.dtype)
    return (torch.where(valid, values, 0.0) * v).sum(-1) / v.sum(-1)


def metrics(mean, y, valid, ctx: mech.Context, params: dict, seed: int):
    """每条目标的指标；``mean``、``y``、``valid`` 为 (K, D) 张量。"""
    y = torch.where(valid, y, 0.0)
    scale = ctx.scale
    err = (mean - y) / scale
    out = {"smae": _row(err.abs(), valid), "smse": _row(err**2, valid)}
    if ctx.embedding:
        sigma = scale * params["noise_scale"]
        z = (y - mean) / sigma
        normal = torch.distributions.Normal(0.0, 1.0)
        pdf = torch.exp(normal.log_prob(z))
        crps = sigma * (
            z * (2 * normal.cdf(z) - 1) + 2 * pdf - 1 / math.sqrt(math.pi)
        )
        out["scrps"] = _row(crps / scale, valid)
        for c in COVERAGE:
            half = normal.icdf(torch.tensor(0.5 + c / 2, dtype=z.dtype))
            out[f"cover{round(c * 100)}"] = _row(
                (z.abs() <= half).to(z.dtype), valid
            )
        energy = []
        for k in range(0, len(mean), 512):
            part = slice(k, k + 512)
            d = mech.draw(mean[part], ctx, params, DRAWS, seed + k)
            energy.append(_energy(d, y[part], valid[part], scale))
        out["energy"] = torch.cat(energy)
        return {k: v.cpu().numpy() for k, v in out.items()}
    draws = mech.draw(mean, ctx, params, DRAWS, seed)
    binary = ctx.binary
    crps = torch.where(binary, (mean - y) ** 2, _fair_crps(draws, y))
    out["scrps"] = _row(crps / scale, valid)
    rate = valid & ~binary
    for c in COVERAGE:
        q = torch.tensor([0.5 - c / 2, 0.5 + c / 2], dtype=mean.dtype)
        lo, hi = torch.quantile(draws, q.to(mean.device), dim=0)
        inside = ((y >= lo) & (y <= hi)).to(mean.dtype)
        out[f"cover{round(c * 100)}"] = _row(inside, rate)
    p = mean[:, binary]
    yb = y[:, binary]
    out["brier7"] = ((p - yb) ** 2).mean(1)
    out["logloss7"] = (-(yb * torch.log(p) + (1 - yb) * torch.log1p(-p))).mean(
        1
    )
    out["energy"] = _energy(draws, y, valid, scale)
    return {k: v.cpu().numpy() for k, v in out.items()}


def scores(s: Streams, data: Data, win: Windows, folds, fits, mean, axes):
    """全部可评分测试目标的逐条指标表；有界空间另含去掉句点的六项
    Brier 分和逐维损失。"""
    t = win.targets
    usable = data.valid.any(1)[t["row"]]
    device = data.values_t.device
    rows = []
    for i, (fold, ff) in enumerate(zip(folds, fits, strict=True)):
        k = np.flatnonzero(fold.test & t["primary"].to_numpy() & usable)
        r = t["row"].to_numpy()[k]
        q = torch.as_tensor(mean[k], device=device)
        params = tensors(ff.refit.parameters, device)
        m = metrics(
            q, data.values_t[r], data.valid_t[r], ff.context, params, 1000 * i
        )
        if not data.embedding:
            m.update(
                losses(
                    mean[k],
                    data.values[r],
                    data.valid[r],
                    data.binary,
                    axes,
                    list(axes).index(PERIOD),
                )
            )
        rows.append(
            pd.DataFrame(
                {
                    "target": k,
                    "fold": fold.id,
                    "game": s.target_game[k].cpu().numpy(),
                    "to_source": t["to_source"].to_numpy()[k],
                    **m,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def summary(table: pd.DataFrame, columns) -> dict:
    by_game = table.groupby("game")[list(columns)].mean()
    out = by_game.mean().to_dict()
    if "smse" in out:
        out["srmse"] = math.sqrt(out.pop("smse"))
    return out


def axis_losses(mean, y, valid, binary) -> np.ndarray:
    """逐维损失：二元项为 Brier 分，比率项为绝对误差；无效为 NaN。"""
    loss = np.where(binary, (mean - y) ** 2, np.abs(mean - y))
    return np.where(valid, loss, np.nan)


@dataclass(frozen=True)
class Behavior:
    block: np.ndarray  # (K,) 目标所在块的编号，尾段为 −1
    scope: np.ndarray  # (K,) 0 给非 A，1 给 A
    weight: np.ndarray  # (K, D) 目标消息的机会数，无效为 0
    x: np.ndarray  # (块, D)
    reference: np.ndarray  # (块, D) 所属玩家的 R 奇数位一半
    game: np.ndarray  # (块,)
    player: np.ndarray  # (块,)
    minimum: np.ndarray  # (D,)


def _pooled(values, weight, rows, minimum):
    w = weight[rows].sum(0)
    total = (np.nan_to_num(values[rows]) * weight[rows]).sum(0)
    return np.where(w >= minimum, total / np.maximum(w, 1e-12), np.nan)


def behavior(messages, win: Windows, values, weight, minimum) -> Behavior:
    """``weight`` 是消息层的合并权重（机会数，无效为 0）。"""
    sender = messages["speakers"].to_numpy()
    recipient = messages["receivers"].to_numpy()
    index = messages["absolute_message_index"].to_numpy()
    game_of = messages["game_id"].to_numpy()
    t = win.targets
    rows = t["row"].to_numpy()
    first = t[t["primary"]].groupby(["player", "block"])["row"].min()
    block_id = pd.Series(np.arange(len(first)), index=first.index)
    keys = pd.MultiIndex.from_arrays([t["player"], t["block"]])
    block = np.where(t["primary"], block_id.reindex(keys).to_numpy(), -1)
    block = block.astype(int)
    x, reference = [], []
    for (p, _), start in first.items():
        g, owner = win.players.loc[p, ["game_id", "owner"]]
        source = win.players.loc[p, "source"]
        got = np.flatnonzero(
            (game_of == g)
            & (recipient == owner)
            & (sender == source)
            & (index < index[start])
        )
        r = win.reference[p]
        x.append(
            _pooled(values, weight, got, minimum)
            - _pooled(values, weight, r[1::2], minimum)
        )
        reference.append(_pooled(values, weight, r[0::2], minimum))
    players = first.index.get_level_values(0).to_numpy()
    return Behavior(
        block,
        t["to_source"].to_numpy().astype(int),
        weight[rows],
        np.array(x),
        np.array(reference),
        win.players["game_id"].to_numpy()[players],
        players,
        minimum,
    )


def block_styles(b: Behavior, target_values) -> np.ndarray:
    """(n, 2, 块, D) 块内给非 A、给 A 的风格减去 R 奇数位一半。

    ``target_values`` 为 (K, D) 或 (n, K, D)，NaN 的目标不计入。
    """
    v = np.asarray(target_values, float)
    v = v[None] if v.ndim == 2 else v
    n, _, d = v.shape
    keep = np.flatnonzero(b.block >= 0)
    group = b.scope[keep] * len(b.x) + b.block[keep]
    assign = scipy.sparse.csr_matrix(
        (np.ones(len(keep)), (group, np.arange(len(keep)))),
        shape=(2 * len(b.x), len(keep)),
    )
    v = v[:, keep].transpose(1, 0, 2)
    w = np.where(np.isnan(v), 0.0, b.weight[keep][:, None, :])

    def total(a):
        return (assign @ a.reshape(len(keep), -1)).reshape(-1, n, d)

    numerator, weight = total(w * np.nan_to_num(v)), total(w)
    y = np.where(
        weight >= b.minimum, numerator / np.maximum(weight, 1e-12), np.nan
    )
    y = y.transpose(1, 0, 2).reshape(n, 2, len(b.x), d)
    return y - b.reference


def _slope(x, y):
    """沿倒数第二维的带截距 OLS 斜率；缺失的块不计入。"""
    ok = np.isfinite(x) & np.isfinite(y)
    n = ok.sum(-2)
    xm = np.where(ok, x, 0).sum(-2) / np.maximum(n, 1)
    ym = np.where(ok, y, 0).sum(-2) / np.maximum(n, 1)
    dx = np.where(ok, x - xm[..., None, :], 0)
    dy = np.where(ok, y - ym[..., None, :], 0)
    sxx = (dx * dx).sum(-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= 3, (dx * dy).sum(-2) / sxx, np.nan)


def slopes(b: Behavior, target_values, blocks=None) -> np.ndarray:
    """(n, 2, D) 的 β；``blocks`` 选出参与计算的块。"""
    y = block_styles(b, target_values)
    x = np.broadcast_to(b.x, y.shape).copy()
    if blocks is not None:
        x[..., ~blocks, :] = np.nan
    return _slope(x, y)


def counts(b: Behavior, target_values, blocks=None) -> np.ndarray:
    """(2, D) 参与 β 的块数。"""
    y = block_styles(b, target_values)[0]
    ok = np.isfinite(y) & np.isfinite(b.x)
    if blocks is not None:
        ok &= blocks[:, None]
    return ok.sum(1)


_WEBB = np.sqrt([1.5, 1.0, 0.5, 0.5, 1.0, 1.5]) * np.repeat([-1, 1], 3)


def bootstrap_p(x, y, game, seed: int, n=BOOTSTRAP) -> tuple[float, float]:
    """H₀: β ≤ 0 的单侧野自助 t 检验（限制零假设，按局聚类，CR1）。

    返回 (t, p)。
    """
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, game = x[ok], y[ok], game[ok]
    groups, g = np.unique(game, return_inverse=True)
    member = np.eye(len(groups))[g]
    dx = x - x.mean()
    sxx = (dx * dx).sum()

    def t_stat(yy):
        beta = (dx * (yy - yy.mean(-1, keepdims=True))).sum(-1) / sxx
        e = yy - yy.mean(-1, keepdims=True) - beta[..., None] * dx
        score = (dx * e) @ member
        k, m = len(groups), len(x)
        var = (score**2).sum(-1) / sxx**2 * k / (k - 1) * (m - 1) / (m - 2)
        return beta / np.sqrt(var)

    observed = t_stat(y)
    rng = np.random.default_rng(seed)
    weights = rng.choice(_WEBB, size=(n, len(groups)))
    u = y - y.mean()
    boot = t_stat(y.mean() + weights[:, g] * u)
    return float(observed), float((1 + (boot >= observed).sum()) / (n + 1))


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1)
    return out


def generate(model, s: Streams, data: Data, ctx, params, mean, n, seed):
    """``s`` 的全部目标由观察层依次生成 (n, K, D)，来信保持真实。

    只有 M1 读取本人此前的发送，它的生成值写回本人历史；其余机制的
    状态不受本人第 20 条之后的发送影响，生成值是预测均值上的独立抽样。
    """
    mean = torch.as_tensor(mean, device=data.values_t.device)
    if model != "M1":
        return mech.draw(mean, ctx, params, n, seed)
    rows = s.target_row
    y, v = data.values_t[rows], data.valid_t[rows].to(torch.float64)
    player = s.target_player
    rank = torch.zeros_like(player)
    for p in torch.unique(player):
        here = player == p
        rank[here] = torch.arange(int(here.sum()), device=player.device)
    shift = y.new_zeros(n, s.n_players, y.shape[1])
    out = y.new_zeros(n, *y.shape)
    for r in range(int(rank.max()) + 1):
        j = torch.nonzero(rank == r).flatten()
        p = player[j]
        m = (mech.KAPPA0 * ctx.mean + s.own_sum[j] + shift[:, p]) / (
            mech.KAPPA0 + s.own_count[j]
        )
        d = mech.draw(mech.finish(m, ctx), ctx, params, 1, seed + r)[0]
        shift[:, p] += v[j] * (d - y[j])
        out[:, j] = d
    return out


def replays(model, s: Streams, data: Data, folds, fits, mean, n, seed):
    """各折测试目标的 n 次条件重放 (n, K, D)，其余为 NaN。"""
    out = np.full((n, *mean.shape), np.nan)
    for i, (fold, ff) in enumerate(zip(folds, fits, strict=True)):
        k = np.flatnonzero(fold.test)
        params = tensors(ff.refit.parameters, data.values_t.device)
        d = generate(
            model,
            s.select(fold.test),
            data,
            ff.context,
            params,
            mean[k],
            n,
            seed + 1000 * i,
        )
        out[:, k] = d.cpu().numpy()
    return out


def losses(q, y, valid, binary, axes, period) -> dict:
    """逐条损失：去掉句点（``period`` 为其列号）的六个二元项的 Brier
    分和逐维损失。"""
    bi = np.flatnonzero(binary)
    six = bi[bi != period]
    out = {"brier6": ((q[:, six] - y[:, six]) ** 2).mean(1)}
    each = axis_losses(q, y, valid, binary)
    for j, axis in enumerate(axes):
        kind = "brier" if binary[j] else "mae"
        out[f"{kind}:{axis}"] = each[:, j]
    return out


def gains(real: pd.DataFrame, replaced: pd.DataFrame, columns):
    """两条件的逐条指标表（行一一对应）按收件分组、局和指标汇总的平均
    损失，增益为替换后减真实。"""
    scope = np.where(real["to_source"], "to_source", "to_others")
    parts = []
    for metric in columns:
        a, b = real[metric].to_numpy(), replaced[metric].to_numpy()
        ok = np.isfinite(a)
        frame = pd.DataFrame(
            {
                "scope": scope[ok],
                "game": real["game"].to_numpy()[ok],
                "a": a[ok],
                "b": b[ok],
            }
        )
        agg = frame.groupby(["scope", "game"]).agg(
            n=("a", "size"), real=("a", "mean"), neutral=("b", "mean")
        )
        agg["gain"] = agg["neutral"] - agg["real"]
        parts.append(agg.reset_index().assign(metric=metric))
    return pd.concat(parts, ignore_index=True)


GAME_COLUMNS = ("game", "n", "real", "neutral", "gain")


def gain_summary(by_game: pd.DataFrame, tol=1e-12) -> pd.DataFrame:
    rows = []
    keys = [c for c in by_game.columns if c not in GAME_COLUMNS]
    for labels, part in by_game.groupby(keys, sort=False):
        d = part["gain"].to_numpy()
        omit = (d.sum() - d) / (len(d) - 1)
        rows.append(
            {
                **dict(zip(keys, labels, strict=True)),
                "messages": int(part["n"].sum()),
                "games": len(d),
                "real": part["real"].mean(),
                "neutral": part["neutral"].mean(),
                "gain": d.mean(),
                "better": int((d > tol).sum()),
                "worse": int((d < -tol).sum()),
                "omit_min": omit.min(),
                "omit_max": omit.max(),
            }
        )
    return pd.DataFrame(rows)
