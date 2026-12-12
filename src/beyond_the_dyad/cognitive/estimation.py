"""产出方程的估计（docs/03 第 3 节）。

P 写给 B 的消息偏离 P 的基线 b_P 的部分为

    z = ρ (θ̂_B(c) − b_P) + η e + 固定效应 + 误差，误差方差 φ r。

四种设置只在基线和产出方程吸收的固定效应上不同：

- ``early``：b_P 取 P 的前 10 条消息，不设固定效应，观测只取前 10
  条之后、且 P 已收到 B 和其他人消息的消息（论文初稿的设计）；
- ``player``：b_P 取 P 的全部消息，吸收玩家截距；
- ``period``：再吸收局 × 阶段的截距，去掉同局共同的时间变化；
- ``cell``：吸收发信人 × 阶段的截距，只比较同一发信人在同一阶段
  写给不同对象的消息。

后三种设置另吸收关系阶段 × 特征的截距（``Replay.stage``：P 是否已
收到 B 的消息、是否已给 B 写过信）。首次接触的消息多为问候和自我
介绍，体裁本身有特定的风格；P 此前收到的消息同样多是别人的首次
接触，不吸收这一项，共同的体裁会被当成跨伙伴迁移。

``x`` 可以带一个前导批量维（模拟世界）；局权重 ``game_weights``
也可以带一个前导批量维（整局重抽样、留一局）。两者不同时使用。
``include`` 把产出方程限制在一部分观测上（如开局阶段），证据和
基线仍来自全部消息。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .learner import posterior
from .replay import Replay, evidence

C_GRID = tuple(np.round(np.linspace(0, 1, 41), 4))
FLOOR = 1e-3  # V 与基线间方差的下限
CALIBRATION = 10  # early 设置的基线条数
MODELS = ("none", "specific", "pooled", "partial")


@dataclass(frozen=True)
class Setting:
    baseline: str  # early：前 CALIBRATION 条；full：全部消息
    groups: tuple[str, ...]  # 产出方程吸收的固定效应
    stage: bool  # 是否吸收关系阶段 × 特征的截距


SETTINGS = {
    "early": Setting("early", (), False),
    "player": Setting("full", ("player",), True),
    "period": Setting("full", ("player", "period"), True),
    "cell": Setting("full", ("cell",), True),
}
STAGES = 4  # Replay.stage 的取值数


@dataclass
class Data:
    """一份风格值及其在回放结构上的证据。"""

    rep: Replay
    x: torch.Tensor  # (..., N, K)
    r: torch.Tensor  # (N, K)
    _cache: dict = field(default_factory=dict, repr=False)

    def evidence(self, gamma_index: int = 0, stream: str = "received"):
        key = (gamma_index, stream)
        if key not in self._cache:
            self._cache[key] = evidence(
                self.rep, self.x, self.r, gamma_index, stream
            )
        return self._cache[key]

    def index(self, name: str) -> torch.Tensor:
        key = ("index", name)
        if key not in self._cache:
            values = {
                "player": self.rep.player,
                "period": self.rep.period,
                "cell": self.rep.cell,
                "stage": self.rep.stage,
                "game": np.unique(self.rep.game, return_inverse=True)[1],
            }[name]
            self._cache[key] = torch.as_tensor(values, device=self.x.device)
        return self._cache[key]

    @property
    def n_games(self) -> int:
        return len(np.unique(self.rep.game))

    def subset(self, columns) -> Data:
        """只保留部分特征，回放结构共用。"""
        return Data(self.rep, self.x[..., columns], self.r[:, columns])


@dataclass
class Baselines:
    b: torch.Tensor  # (..., 玩家数, K)
    variance: torch.Tensor  # (..., 玩家数, K) b 的后验方差


def _tensor(data: Data, values, dtype=None) -> torch.Tensor:
    return torch.as_tensor(
        values, dtype=dtype or data.x.dtype, device=data.x.device
    )


def unit_weights(data: Data, game_weights):
    """每个观测和每个玩家的权重，形状 (..., N) 与 (..., 玩家数)。"""
    if game_weights is None:
        return (
            torch.ones(data.rep.n, dtype=data.x.dtype, device=data.x.device),
            torch.ones(
                data.rep.n_players, dtype=data.x.dtype, device=data.x.device
            ),
        )
    games = data.index("game")
    player_game = np.searchsorted(
        np.unique(data.rep.game), data.rep.players["game_id"].to_numpy()
    )
    return (
        game_weights[..., games],
        game_weights[..., _tensor(data, player_game, torch.int64)],
    )


def _precision(r: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.isfinite(r), 1 / r, torch.zeros_like(r))


def baselines(data: Data, setting: Setting, player_weights=None) -> Baselines:
    """每个玩家的基线：按精度加权的平均，向群体均值收缩。"""
    precision = _precision(data.r)
    if setting.baseline == "early":
        early = _tensor(data, data.rep.rank < CALIBRATION)
        precision = precision * early[:, None]
    players = data.index("player")
    shape = (data.rep.n_players, data.x.shape[-1])
    W = torch.zeros(shape, dtype=data.x.dtype, device=data.x.device)
    W.index_add_(0, players, precision)
    values = torch.where(precision > 0, data.x, torch.zeros_like(data.x))
    S = torch.zeros(
        (*data.x.shape[:-2], *shape), dtype=data.x.dtype, device=data.x.device
    )
    S.index_add_(S.dim() - 2, players, values * precision)
    has = W > 0
    raw = S / W.clamp_min(1e-12)
    pw = 1.0 if player_weights is None else player_weights[..., None]
    weight = pw * has
    total = weight.sum(-2)
    mean = (weight * raw).sum(-2) / total
    spread = (weight * (raw - mean[..., None, :]) ** 2).sum(-2) / total
    noise = (weight / W.clamp_min(1e-12)).sum(-2) / total
    between = (spread - noise).clamp_min(FLOOR)
    precision_b = W + 1 / between[..., None, :]
    b = (S + (mean / between)[..., None, :]) / precision_b
    return Baselines(b, 1 / precision_b)


def total_variance(data: Data, base: Baselines, player_weights=None):
    """V：伙伴的平均风格偏离 P 的基线的方差，扣除抽样噪声。

    E[d²] = V + 1/W + Var(b̂)，按 (玩家, 伙伴) 对平均后解出。
    """
    W, S = data.evidence(stream="pair")
    has = W > 0
    d = S / W.clamp_min(1e-12) - base.b[..., None, :]
    excess = d**2 - 1 / W.clamp_min(1e-12) - base.variance[..., None, :]
    pw = 1.0 if player_weights is None else player_weights[..., None, None]
    weight = pw * has
    V = (weight * excess).sum((-3, -2)) / weight.sum((-3, -2))
    return V.clamp_min(FLOOR)


def environment_correlation(
    data: Data, base: Baselines, V, stream: str = "pair", player_weights=None
) -> torch.Tensor:
    """c_env：同一 P 的两个不同伙伴的偏离之间的协方差除以 V。

    两个伙伴的抽样噪声独立，但共享 P 的基线误差，所以协方差减去
    Var(b̂)。``stream="elsewhere"`` 时伙伴的风格取自他们发给 P 以外
    的人的消息，排除伙伴向 P 靠拢造成的相关。返回汇总全部特征的
    c_env，形状为前导批量维。
    """
    W, S = data.evidence(stream=stream)
    has = W > 0
    d = torch.where(
        has, S / W.clamp_min(1e-12) - base.b[..., None, :], torch.zeros_like(S)
    )
    n = has.sum(-2)
    cross = d.sum(-2) ** 2 - (d**2).sum(-2)  # 不同伙伴两两乘积之和
    pw = 1.0 if player_weights is None else player_weights[..., None]
    weight = pw * n * (n - 1)
    covariance = (pw * cross).sum(-2) / weight.sum(-2)
    covariance = covariance - (weight * base.variance).sum(-2) / weight.sum(-2)
    return covariance.sum(-1) / V.sum(-1)


def observed(data: Data, setting: Setting, include=None) -> torch.Tensor:
    """(N,) 进入产出方程的观测。"""
    keep = np.ones(data.rep.n, dtype=bool) if include is None else include
    if setting.baseline == "early":
        rep = data.rep
        rows = np.arange(rep.n)
        from_b = rep.counts[rows, rep.source]
        keep = (
            keep
            & (rep.rank >= CALIBRATION)
            & (from_b > 0)
            & (rep.counts.sum(1) > from_b)
        )
    return _tensor(data, keep)


def design(
    data: Data,
    base: Baselines,
    c,
    V,
    gamma_index: int = 0,
    stream: str = "received",
    model: str = "partial",
):
    """产出方程的目标 z = y − b 和预测量 u = [θ̂_B − b, e]。

    ``model`` 为 ``none`` 时只有回声项 e（ρ = 0 的学习者）。``c``
    为标量或形状 (..., 1) 的张量，``V`` 为 (..., K)。
    """
    rep = data.rep
    b = base.b[..., data.index("player"), :]
    last = _tensor(data, np.maximum(rep.last, 0), torch.int64)
    reply = _tensor(data, rep.reply)[:, None]
    previous = torch.nan_to_num(data.x[..., last, :] - b) * reply
    z = data.x - b
    if model == "none":
        return z, previous[..., None]
    W, S = data.evidence(gamma_index, stream)
    source = _tensor(data, rep.source, torch.int64)
    _, theta, _, _ = posterior(W, S, b, source, c, V[..., None, :])
    return z, torch.stack([theta - b, previous], dim=-1)


def _demean(values, weight, groups, n_groups):
    """(…, N, K, m) 在 (组, 特征) 内按权重去均值。"""
    lead = weight.shape[:-2]
    k = weight.shape[-1]
    total = torch.zeros(
        (*lead, n_groups, k), dtype=weight.dtype, device=weight.device
    )
    total.index_add_(weight.dim() - 2, groups, weight)
    sums = torch.zeros(
        (*lead, n_groups, k, values.shape[-1]),
        dtype=weight.dtype,
        device=weight.device,
    )
    sums.index_add_(values.dim() - 3, groups, weight[..., None] * values)
    means = sums / total.clamp_min(1e-12)[..., None]
    return values - means.index_select(values.dim() - 3, groups)


def _absorb_groups(data: Data, values, weight, groups: tuple[str, ...]):
    """吸收固定效应；两组固定效应交替投影，直到变化小于数值精度。"""
    codes = [data.index(g) for g in groups]
    sizes = [int(c.max()) + 1 for c in codes]
    if len(codes) == 1:
        return _demean(values, weight, codes[0], sizes[0])
    tolerance = 1e-8 if values.dtype == torch.float64 else 1e-4
    for _ in range(100):
        before = values
        for code, size in zip(codes, sizes, strict=True):
            values = _demean(values, weight, code, size)
        if float((values - before).abs().max()) < tolerance:
            break
    return values


def absorb(data: Data, values, weight, setting: Setting):
    """(…, N, K, m) 去掉设置中的固定效应和关系阶段截距。

    关系阶段的截距按 Frisch–Waugh 处理：阶段指示变量与 ``values`` 一起
    去掉固定效应，再在每个特征内把 ``values`` 对它们做加权投影，取
    残差。
    """
    if setting.stage:
        stage = torch.nn.functional.one_hot(data.index("stage"), STAGES)
        dummies = stage[:, None, : STAGES - 1].to(values.dtype)
        dummies = dummies.expand(*values.shape[:-1], STAGES - 1)
        values = torch.cat([values, dummies], dim=-1)
    if setting.groups:
        values = _absorb_groups(data, values, weight, setting.groups)
    if not setting.stage:
        return values
    values, d = values[..., : 1 - STAGES], values[..., 1 - STAGES :]
    gram = torch.einsum("...nk,...nka,...nkb->...kab", weight, d, d)
    cross = torch.einsum("...nk,...nka,...nkm->...kam", weight, d, values)
    coef = torch.linalg.pinv(gram) @ cross
    return values - torch.einsum("...nka,...kam->...nkm", d, coef)


def regression(data, z, u, obs_weights, setting: Setting):
    """加权最小二乘 z ≈ u β，误差方差 φ r。

    返回 β (..., q)、φ (...)、对数似然 (...) 和有效条目数。按伪逆
    求解，某一列在部分重抽样中全为 0 时其系数为 0。
    """
    ok = torch.isfinite(z) & torch.isfinite(data.r)
    r = torch.where(ok, data.r, torch.ones_like(data.r))
    w = torch.where(ok, obs_weights[..., None] / r, torch.zeros_like(r))
    values = torch.cat(
        [torch.where(ok, z, torch.zeros_like(z))[..., None], u], dim=-1
    )
    values = torch.where(ok[..., None], values, torch.zeros_like(values))
    values = absorb(data, values, w, setting)
    z, u = values[..., 0], values[..., 1:]
    A = torch.einsum("...nk,...nkp,...nkq->...pq", w, u, u)
    rhs = torch.einsum("...nk,...nkp,...nk->...p", w, u, z)
    beta = (torch.linalg.pinv(A) @ rhs[..., None])[..., 0]
    residual = z - torch.einsum("...nkp,...p->...nk", u, beta)
    entries = (obs_weights[..., None] * ok).sum((-2, -1))
    phi = (w * residual**2).sum((-2, -1)) / entries
    log_r = (obs_weights[..., None] * ok * torch.log(r)).sum((-2, -1))
    loglik = -0.5 * (entries * torch.log(2 * torch.pi * phi) + log_r + entries)
    return beta, phi, loglik, entries


@dataclass
class Fit:
    c: torch.Tensor  # (...)
    rho: torch.Tensor
    eta: torch.Tensor
    phi: torch.Tensor
    loglik: torch.Tensor
    V: torch.Tensor  # (..., K)
    profile: torch.Tensor | None = None  # (..., 网格点数) 对数似然

    def row(self, index=()) -> dict:
        return {
            k: float(getattr(self, k)[index])
            for k in ("c", "rho", "eta", "phi", "loglik")
        }


def _batch_c(c, like: torch.Tensor):
    c = torch.as_tensor(c, dtype=like.dtype, device=like.device)
    return c[..., None] if c.dim() else c


def fit_at(
    data: Data,
    setting: Setting,
    c,
    base: Baselines,
    V,
    obs_weights,
    gamma_index: int = 0,
    stream: str = "received",
    model: str = "partial",
    include=None,
):
    keep = observed(data, setting, include)
    z, u = design(data, base, _batch_c(c, V), V, gamma_index, stream, model)
    beta, phi, loglik, _ = regression(data, z, u, obs_weights * keep, setting)
    if model == "none":
        zero = torch.zeros_like(phi)
        return zero, beta[..., 0], phi, loglik
    return beta[..., 0], beta[..., 1], phi, loglik


def _refine(grid: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """剖面最大值附近的抛物线插值，限制在相邻格点之间。"""
    i = values.argmax(-1)
    n = len(grid)
    inner = (i > 0) & (i < n - 1)
    j = i.clamp(1, n - 2)
    y0 = values.gather(-1, (j - 1)[..., None])[..., 0]
    y1 = values.gather(-1, j[..., None])[..., 0]
    y2 = values.gather(-1, (j + 1)[..., None])[..., 0]
    h = grid[1] - grid[0]
    curvature = y0 - 2 * y1 + y2
    step = torch.where(
        curvature < 0,
        h * (y0 - y2) / (2 * torch.where(curvature < 0, curvature, -1.0)),
        torch.zeros_like(y1),
    )
    refined = (grid[j] + step.clamp(-h, h)).clamp(0, 1)
    return torch.where(inner, refined, grid[i])


def estimate(
    data: Data,
    setting: Setting,
    game_weights=None,
    gamma_index: int = 0,
    stream: str = "received",
    model: str = "partial",
    c_grid=C_GRID,
    include=None,
) -> Fit:
    """全部参数。``model`` 固定 c（specific 为 0，pooled 为 1）
    或 ρ（none 为 0）。

    ``partial`` 在 c 的网格上求剖面似然，再在最大值附近插值。
    """
    obs_w, player_w = unit_weights(data, game_weights)
    base = baselines(data, setting, player_w)
    V = total_variance(data, base, player_w)
    lead = torch.broadcast_shapes(data.x.shape[:-2], obs_w.shape[:-1])
    if model != "partial":
        c = {"none": 0.0, "specific": 0.0, "pooled": 1.0}[model]
        c = torch.full(lead, c, dtype=data.x.dtype, device=data.x.device)
        rho, eta, phi, loglik = fit_at(
            data,
            setting,
            c,
            base,
            V,
            obs_w,
            gamma_index,
            stream,
            model,
            include,
        )
        return Fit(c, rho, eta, phi, loglik, V)
    args = (base, V, obs_w, gamma_index, stream, "partial", include)
    grid = _tensor(data, c_grid)
    profile = torch.stack(
        [
            fit_at(data, setting, float(c), *args)[3].expand(lead)
            for c in c_grid
        ],
        dim=-1,
    )
    c_hat = _refine(grid, profile)
    rho, eta, phi, loglik = fit_at(data, setting, c_hat, *args)
    return Fit(c_hat, rho, eta, phi, loglik, V, profile)


def estimate_gamma(data: Data, setting: Setting, game_weights=None, **kw):
    """在回放的 γ 网格上取似然最大的 γ。

    返回 (最优 γ 的位置, 每个 γ 的拟合)。
    """
    fits = [
        estimate(data, setting, game_weights, gamma_index=i, **kw)
        for i in range(len(data.rep.gammas))
    ]
    loglik = torch.stack([f.loglik for f in fits], dim=-1)
    return loglik.argmax(-1), fits


def game_draws(n_games: int, n: int, seed: int) -> np.ndarray:
    """整局有放回重抽样的权重，形状 (n, 局数)。"""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_games, np.full(n_games, 1 / n_games), n)


def leave_one_out_weights(n_games: int) -> np.ndarray:
    """逐局留一的权重，形状 (局数, 局数)。"""
    return 1.0 - np.eye(n_games)


def predictive_score(
    data: Data, setting: Setting, model: str, c_grid=C_GRID
) -> torch.Tensor:
    """留一局的预测对数似然，形状 (..., 局数)。

    在其余局上估计学习者的参数（c、ρ、η、φ 和 V），再对留出局
    计算对数似然；留出局的玩家基线和固定效应只用留出局本身估计，
    所有模型相同。
    """
    scores = []
    for game in range(data.n_games):
        train = torch.ones(
            data.n_games, dtype=data.x.dtype, device=data.x.device
        )
        train[game] = 0
        fit = estimate(data, setting, train, model=model, c_grid=c_grid)
        obs_w, player_w = unit_weights(data, 1 - train)
        obs_w = obs_w * observed(data, setting)
        base = baselines(data, setting, player_w)
        z, u = design(data, base, _batch_c(fit.c, fit.V), fit.V, model=model)
        ok = torch.isfinite(z) & torch.isfinite(data.r)
        r = torch.where(ok, data.r, torch.ones_like(data.r))
        w = torch.where(ok, obs_w[..., None] / r, torch.zeros_like(r))
        values = torch.cat(
            [torch.where(ok, z, torch.zeros_like(z))[..., None], u], dim=-1
        )
        values = torch.where(ok[..., None], values, torch.zeros_like(values))
        values = absorb(data, values, w, setting)
        coef = (
            fit.eta[..., None]
            if model == "none"
            else torch.stack([fit.rho, fit.eta], dim=-1)
        )
        residual = values[..., 0] - torch.einsum(
            "...nkp,...p->...nk", values[..., 1:], coef
        )
        phi = fit.phi[..., None, None]
        scores.append(
            -0.5
            * (
                obs_w[..., None] * ok * torch.log(2 * torch.pi * phi * r)
                + w * residual**2 / phi
            ).sum((-2, -1))
        )
    return torch.stack(scores, dim=-1)
