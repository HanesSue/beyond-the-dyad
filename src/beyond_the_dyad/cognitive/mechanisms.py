"""十三个候选机制与共同观察层（docs/03 第 4 节）。

每个机制对 P 写给 B 的当前消息给出可观察风格的均值，所用的只有 P 此前
可见的收发；参数在一条轨迹内固定。μ 是训练均值，κ₀ = 5。个人基线

    b = (κ₀ μ + 最早 20 次发送的有效值之和) / (κ₀ + 有效数)

在第 20 次发送之后不再变化。M9–M13 的共同初值 c = (1 − s) b + s μ。
M10 每收到一条消息（不论有效与否）令 h ← (1 − r) h + r μ。M11–M13 对
每个未来对象 B 维护 h_B，收到来源 A 的有效坐标 x 时

    a = α × (A = B ? 1 : q)，h_B ← (1 − a) h_B + a x，

q 在 M11、M12、M13 分别固定为 1、0、0.5。尚未出现的对象继承此前全部
跨对象更新。这些更新是线性递推，(k, j) 对之间的衰减只依赖有效收信
计数，于是

    h_B(k) = (1 − α)^{n_B} (1 − αq)^{n_≠B} c
             + Σ_j a_j x_j (1 − α)^{n_B(j,k)} (1 − αq)^{n_≠B(j,k)}。

M3、M4、M7、M8 同样写成 (k, j) 对上的和；M5（共享与伙伴偏移的近似
贝叶斯更新）和 M6（快慢两条轨迹）是非线性或多状态的递推，按事件
顺序对全部玩家并行计算。M5 只用于有界空间。

观察层：二元项为 Bernoulli(p)；比率项为 w_b × Bernoulli(p) +
(1 − w_b) × Beta(φp, φ(1 − p)) 的混合，w_b 是 boundary_weight；嵌入
为独立坐标的正态分布，标准差为训练尺度 × noise_scale。有界空间的
均值裁剪到 [10⁻⁶, 1 − 10⁻⁶]。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .streams import Streams

EPS = 1e-6
KAPPA0 = 5.0
PRIOR_VARIANCE = 1.0  # M5 的信念方差尺度
TRANSFER = {"M11": 1.0, "M12": 0.0, "M13": 0.5}


@dataclass(frozen=True)
class Parameter:
    name: str
    lower: float
    upper: float
    default: float
    log: bool = False  # 在对数尺度上优化
    vector: bool = False  # 每维一个（嵌入为漂移基的每个方向一个）


_RATE = (Parameter("alpha", 0, 1, 0.1), Parameter("w", 0, 1, 0.5))
_ABSORB = (Parameter("s", 0, 1, 0.5), Parameter("alpha", 0, 1, 0.01))
MECHANISMS = {
    "M1": (),
    "M2": (
        Parameter("nu", 0, 0.2, 0.01),
        Parameter("drift", -3, 3, 0, vector=True),
        Parameter("stage", -1, 1, 0, vector=True),
    ),
    "M3": _RATE,
    "M4": _RATE,
    "M5": (Parameter("rho", 0, 1, 0.5), Parameter("w", 0, 1, 0.5)),
    "M6": (
        Parameter("alpha", 0, 1, 0.2),
        Parameter("consolidation", 0, 1, 0.02),
        Parameter("forget", 0, 1, 0.02),
        Parameter("w", 0, 1, 0.5),
    ),
    "M7": (
        Parameter("decay", 0, 2, 0.5),
        Parameter("cue", 0, 6, 0),
        Parameter("w", 0, 1, 0.5),
    ),
    "M8": (Parameter("contrast", -2, 2, 0.5),),
    "M9": (Parameter("s", 0, 1, 0.5),),
    "M10": (Parameter("s", 0, 1, 0.5), Parameter("reversion", 0, 1, 0.01)),
    **{model: _ABSORB for model in TRANSFER},
}
NAMES = {
    "M1": "own history",
    "M2": "autonomous phase",
    "M3": "shared delta",
    "M4": "partner delta",
    "M5": "hierarchical ADF",
    "M6": "two-stage habit",
    "M7": "episodic retrieval",
    "M8": "relative audience",
    "M9": "static shrinkage",
    "M10": "mean reversion",
    "M11": "global absorption",
    "M12": "partner absorption",
    "M13": "partial transfer",
}
BOUNDED_OBSERVATION = (
    Parameter("phi", 2, 200, 20, log=True),
    Parameter("boundary_weight", 0.01, 0.99, 0.2),
)
EMBEDDING_OBSERVATION = (Parameter("noise_scale", 0.05, 5, 1, log=True),)


@dataclass(frozen=True)
class Context:
    mean: torch.Tensor  # (D,) 训练均值，有界空间已裁剪
    scale: torch.Tensor  # (D,) 训练尺度
    binary: torch.Tensor  # (D,) bool
    embedding: bool
    basis: torch.Tensor | None = None  # (秩, D)，M2 在嵌入空间的漂移方向


def context(mean, scale, binary, embedding, basis=None, device="cpu"):
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float64, device=device)

    mean = tensor(mean)
    return Context(
        mean if embedding else mean.clamp(EPS, 1 - EPS),
        tensor(scale),
        torch.as_tensor(binary, dtype=torch.bool, device=device),
        embedding,
        None if basis is None else tensor(basis),
    )


def parameters(model: str, ctx: Context) -> tuple[Parameter, ...]:
    """机制参数在前，观察层参数在后。"""
    observation = (
        EMBEDDING_OBSERVATION if ctx.embedding else BOUNDED_OBSERVATION
    )
    return MECHANISMS[model] + observation


def size(p: Parameter, ctx: Context) -> int:
    if not p.vector:
        return 1
    return len(ctx.basis) if ctx.embedding else len(ctx.mean)


def _sigmoid(x):
    return torch.sigmoid(x.clamp(-40, 40))


def _logit(p):
    p = p.clamp(EPS, 1 - EPS)
    return torch.log(p) - torch.log1p(-p)


def finish(mean, ctx):
    return mean if ctx.embedding else mean.clamp(EPS, 1 - EPS)


def _power(base, count):
    """base^count；count 为 0 处恒为 1，base 为 0 时梯度仍有限。"""
    count = count.to(torch.float64)
    zero = count == 0
    return torch.where(zero, 1.0, base ** torch.where(zero, 1.0, count))


def _pair_sum(s: Streams, coef, values):
    """Σ_j coef_kj values_j，对每个目标 k 此前的全部收信 j 求和。

    ``coef`` 有一列时（与维无关）用稀疏矩阵乘法，否则逐维相乘。
    """
    if coef.shape[1] == values.shape[1]:
        out = values.new_zeros(s.n_targets, values.shape[1])
        return out.index_add(0, s.pair_target, coef * values[s.pair_receipt])
    matrix = torch.sparse_coo_tensor(
        torch.stack([s.pair_target, s.pair_receipt]),
        coef[:, 0],
        (s.n_targets, len(values)),
        is_coalesced=True,
        check_invariants=False,
    )
    return torch.sparse.mm(matrix, values)


def baseline(s: Streams, ctx: Context):
    b = (KAPPA0 * ctx.mean + s.base_sum) / (KAPPA0 + s.base_count)
    return finish(b, ctx)


def means(model: str, s: Streams, ctx: Context, theta: dict):
    """全部目标的预测均值 (K, D)；``theta`` 为参数名到张量的映射。"""
    mu, b = ctx.mean, baseline(s, ctx)
    x = s.receipt_values
    if model == "M1":
        mean = (KAPPA0 * mu + s.own_sum) / (KAPPA0 + s.own_count)
    elif model == "M2":
        familiarity = -torch.expm1(-theta["nu"] * s.target_events)[:, None]
        phase = s.target_phase[:, None]
        shift = theta["drift"] * familiarity + theta["stage"] * phase
        if ctx.embedding:
            mean = b + (shift @ ctx.basis) * ctx.scale
        else:
            mean = _sigmoid(_logit(b) + shift)
    elif model in ("M3", "M4"):
        alpha, keep = theta["alpha"], 1 - theta["alpha"]
        if model == "M3":
            n = s.target_same + s.target_other
            between = s.between_same + s.between_other
            coef = alpha * _power(keep, between)
        else:
            n = s.target_same
            same = s.pair_same[:, None].to(torch.float64)
            coef = alpha * same * _power(keep, s.between_same)
        z = _power(keep, n) * mu + _pair_sum(s, coef, x)
        mean = (1 - theta["w"]) * b + theta["w"] * z
    elif model == "M5":
        learned = _adf(s, ctx, theta)
        mean = (1 - theta["w"]) * b + theta["w"] * _sigmoid(learned)
    elif model == "M6":
        slow = _habit(s, ctx, theta)
        mean = (1 - theta["w"]) * b + theta["w"] * slow
    elif model == "M7":
        weight = s.pair_age ** -theta["decay"] * torch.exp(
            theta["cue"] * s.pair_same
        )
        weight = weight[:, None]
        total = KAPPA0 * b + _pair_sum(s, weight, x)
        count = KAPPA0 + _pair_sum(s, weight, s.receipt_valid)
        mean = (1 - theta["w"]) * b + theta["w"] * total / count
    elif model == "M8":
        ones = torch.ones_like(s.pair_age)[:, None]
        same = s.pair_same[:, None].to(torch.float64)
        v = s.receipt_valid
        overall = (KAPPA0 * b + _pair_sum(s, ones, x)) / (
            KAPPA0 + _pair_sum(s, ones, v)
        )
        other = (KAPPA0 * overall + _pair_sum(s, same, x)) / (
            KAPPA0 + _pair_sum(s, same, v)
        )
        if ctx.embedding:
            mean = b + theta["contrast"] * (other - overall)
        else:
            mean = _sigmoid(
                _logit(b)
                + theta["contrast"] * (_logit(other) - _logit(overall))
            )
    else:
        c = (1 - theta["s"]) * b + theta["s"] * mu
        if model == "M9":
            mean = c
        elif model == "M10":
            g = _power(1 - theta["reversion"], s.target_receipts)[:, None]
            mean = g * c + (1 - g) * mu
        else:
            alpha = theta["alpha"]
            cross = alpha * TRANSFER[model]
            weight = _power(1 - alpha, s.target_same) * _power(
                1 - cross, s.target_other
            )
            rate = torch.where(s.pair_same, alpha, cross)[:, None]
            coef = (
                rate
                * _power(1 - alpha, s.between_same)
                * _power(1 - cross, s.between_other)
            )
            mean = weight * c + _pair_sum(s, coef, x)
    return finish(mean, ctx)


def _habit(s: Streams, ctx: Context, theta: dict):
    """M6：每个可见事件先令快轨迹以 forget 回归 μ，收信时再以 alpha 向
    x 更新，之后慢轨迹以 consolidation 向快轨迹靠拢。返回各目标发出
    之前的慢轨迹。"""
    mu = ctx.mean
    n_players, n_events = s.player_events.shape
    fast = mu.expand(n_players, len(mu))
    slow = fast
    record = []
    for e in range(n_events):
        record.append(slow)
        active = (s.player_events[:, e] > 0).to(torch.float64)[:, None]
        receipt = s.player_event_receipt[:, e]
        incoming = (receipt >= 0).to(torch.float64)[:, None]
        r = receipt.clamp(min=0)
        x, v = s.receipt_values[r], s.receipt_valid[r] * incoming
        fast = fast + theta["forget"] * (mu - fast) * active
        fast = fast + theta["alpha"] * v * (x - fast)
        slow = slow + theta["consolidation"] * (fast - slow) * active
    record = torch.stack(record)
    return record[s.target_events.long(), s.target_player]


def _adf(s: Streams, ctx: Context, theta: dict):
    """M5：每维一个共享变量 g 和每个来源的偏移 u_A，来源 A 的预期为
    sigmoid(g + u_A)。收到 A 的消息后按线性化的高斯近似更新均值与
    协方差。先验方差按 rho 与 1 − rho 分给共享变量和偏移。返回各目标
    发出之前 g + u_B 的 logit。"""
    rho, phi, bw = theta["rho"], theta["phi"], theta["boundary_weight"]
    n_players, n_receipts = s.player_receipts.shape
    d, slots = len(ctx.mean), s.n_partners + 1
    prior = torch.cat(
        [
            (rho * PRIOR_VARIANCE).reshape(1),
            ((1 - rho) * PRIOR_VARIANCE).expand(s.n_partners),
        ]
    )
    cov = torch.diag_embed(prior).expand(n_players, d, slots, slots)
    m = torch.cat(
        [
            _logit(ctx.mean)[None, :, None].expand(n_players, d, 1),
            ctx.mean.new_zeros(n_players, d, s.n_partners),
        ],
        dim=-1,
    )
    factor = torch.where(ctx.binary, 1.0, bw + (1 - bw) / (phi + 1))
    shared = torch.nn.functional.one_hot(
        torch.zeros(n_players, dtype=torch.long, device=m.device), slots
    )
    history = [m[..., :1] + m[..., 1:]]
    for r in range(n_receipts):
        receipt = s.player_receipts[:, r]
        idx = receipt.clamp(min=0)
        active = (receipt >= 0).to(torch.float64)[:, None]
        x, v = s.receipt_values[idx], s.receipt_valid[idx] * active
        w = shared + torch.nn.functional.one_hot(
            1 + s.receipt_partner[idx], slots
        )
        w = w.to(torch.float64)[:, None, :]
        q = _sigmoid((m * w).sum(-1)).clamp(EPS, 1 - EPS)
        h = q * (1 - q)
        u = (cov * w[:, :, None, :]).sum(-1)
        var = (u * w).sum(-1).clamp(min=0)
        den = (h * h * var + h * factor).clamp(min=1e-8)
        m = m + u * (h * v * (x - q) / den)[..., None]
        gain = (h * h * v / den)[..., None, None]
        cov = cov - u[..., :, None] * u[..., None, :] * gain
        cov = 0.5 * (cov + cov.transpose(-1, -2))
        history.append(m[..., :1] + m[..., 1:])
    history = torch.stack(history)
    return history[s.target_receipts, s.target_player, :, s.target_partner]


def negative_log_likelihood(mean, y, valid, ctx: Context, theta: dict):
    """每条消息在有效坐标上的平均负对数似然 (K,)，无有效坐标为 NaN。"""
    y = torch.where(valid, y, 0.5)
    if ctx.embedding:
        sigma = ctx.scale * theta["noise_scale"]
        loss = (
            0.5 * math.log(2 * math.pi)
            + torch.log(sigma)
            + 0.5 * ((y - mean) / sigma) ** 2
        )
    else:
        phi, bw = theta["phi"], theta["boundary_weight"]
        p = mean
        bernoulli = -(y * torch.log(p) + (1 - y) * torch.log1p(-p))
        a, c = phi * p, phi * (1 - p)
        inner = y.clamp(EPS, 1 - EPS)
        beta = (
            (a - 1) * torch.log(inner)
            + (c - 1) * torch.log1p(-inner)
            - torch.lgamma(a)
            - torch.lgamma(c)
            + torch.lgamma(a + c)
        )
        rate = torch.where(
            y == 0,
            -torch.log(bw) - torch.log1p(-p),
            torch.where(
                y == 1,
                -torch.log(bw) - torch.log(p),
                -torch.log1p(-bw) - beta,
            ),
        )
        loss = torch.where(ctx.binary, bernoulli, rate)
    loss = torch.where(valid, loss, 0.0)
    return loss.sum(1) / valid.sum(1)


def draw(mean, ctx: Context, theta: dict, n: int, seed: int):
    """观察层的 n 次抽样 (n, K, D)。"""
    torch.manual_seed(seed)
    if ctx.embedding:
        sigma = ctx.scale * theta["noise_scale"]
        noise = torch.randn(
            (n, *mean.shape), dtype=mean.dtype, device=mean.device
        )
        return mean + sigma * noise
    phi, bw = theta["phi"], theta["boundary_weight"]
    shape = (n, *mean.shape)
    event = torch.rand(shape, dtype=mean.dtype, device=mean.device) < mean
    event = event.to(mean.dtype)
    continuous = torch.distributions.Beta(phi * mean, phi * (1 - mean)).sample(
        (n,)
    )
    boundary = torch.rand(shape, dtype=mean.dtype, device=mean.device) < bw
    rate = torch.where(boundary, event, continuous)
    return torch.where(ctx.binary, event, rate)
