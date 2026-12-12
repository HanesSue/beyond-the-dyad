"""产出方程的估计（docs/03 第 3 节）。

P 写给 B 的消息偏离 P 的基线 b_P 的部分为

    z = ρ (θ̂_B(c) − b_P) + η e + 固定效应 + 误差，误差方差 φ r。

b_P 是 P 全部消息按精度加权的平均。四种设置只在产出方程吸收的
固定效应上不同：

- ``person``：发信人截距，只比较 P 自己随时间和对象的变化；
- ``period``：再吸收世界 × 时段的截距，去掉共同的时间变化；
- ``pair``：发信人 × 收信人与世界 × 时段的截距，只比较 P 在不同时间
  写给同一对象的消息；
- ``drift``：发信人 × 收信人与发信人 × 语境的截距（Enron 的语境是
  月份，Diplomacy 是阶段），再去掉 P 自己的缓慢漂移，只比较同一语境
  之内 P 写给同一对象的消息。

四种设置都吸收关系阶段 × 特征的截距（``Replay.stage``：P 是否已
收到 B 的消息、是否已给 B 写过信）。首次接触的消息多为问候、自我
介绍和提议，体裁本身有特定的风格；P 此前收到的消息同样多是别人的
首次接触，不吸收这一项，共同的体裁会被当成跨伙伴迁移。

只有学习者发出的消息（``Replay.observed``）进入产出方程。重抽样和
留出预测的单位是 ``Replay.cluster``：``cluster_weights`` 的最后一维
是单位数，可以带前导批量维（重抽样、留出）；``x`` 也可以带一个前导
批量维（模拟世界），两者不同时使用。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse
import scipy.sparse.csgraph
import torch

from .learner import posterior
from .replay import Replay, evidence, pair_evidence

C_GRID = tuple(np.round(np.linspace(0, 1, 41), 4))
FLOOR = 1e-3  # V 与基线间方差的下限
MODELS = ("none", "specific", "pooled", "partial")
FOLDS = 12  # 留出预测的折数；单位不多于 12 个时每个单位一折
FOLD_SEED = 20261212


@dataclass(frozen=True)
class Setting:
    groups: tuple[str, ...]  # 产出方程吸收的固定效应
    stage: bool = True  # 是否吸收关系阶段 × 特征的截距


SETTINGS = {
    "person": Setting(("person",)),
    "period": Setting(("person", "period")),
    "pair": Setting(("pair", "period")),
    "drift": Setting(("pair", "person_context")),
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

    def pair_evidence(self):
        if "pair" not in self._cache:
            self._cache["pair"] = pair_evidence(self.rep, self.x, self.r)
        return self._cache["pair"]

    def index(self, name: str) -> torch.Tensor:
        key = ("index", name)
        if key not in self._cache:
            rep = self.rep
            values = {
                "person": rep.sender,
                "period": rep.period,
                "pair": rep.pair,
                "person_context": rep.person_context,
                "stage": rep.stage,
                "cluster": np.maximum(rep.cluster, 0),
            }[name]
            self._cache[key] = torch.as_tensor(values, device=self.x.device)
        return self._cache[key]

    @property
    def n_clusters(self) -> int:
        return int(self.rep.persons["cluster"].max()) + 1

    def subset(self, columns) -> Data:
        """只保留部分特征，回放结构共用。"""
        return Data(self.rep, self.x[..., columns], self.r[:, columns])

    def tensor(self, values, dtype=None) -> torch.Tensor:
        return torch.as_tensor(
            values, dtype=dtype or self.x.dtype, device=self.x.device
        )


@dataclass
class Baselines:
    b: torch.Tensor  # (..., 人数, K)
    variance: torch.Tensor  # (..., 人数, K) b 的后验方差


def unit_weights(data: Data, cluster_weights=None):
    """每条消息和每个人的权重，形状 (..., N) 与 (..., 人数)。

    非学习者的消息和非学习者本人权重为 0。
    """
    rep = data.rep
    observed = data.tensor(rep.observed)
    learner = data.tensor(rep.persons["learner"].to_numpy())
    if cluster_weights is None:
        return observed, learner
    person_cluster = np.maximum(rep.persons["cluster"].to_numpy(), 0)
    return (
        cluster_weights[..., data.index("cluster")] * observed,
        cluster_weights[..., data.tensor(person_cluster, torch.int64)]
        * learner,
    )


def baselines(data: Data, obs_weights, person_weights) -> Baselines:
    """每个人的基线：全部消息按精度加权的平均，向群体均值收缩。

    群体均值和人与人之间的方差由矩估计得到，后者扣除抽样方差，
    下限 ``FLOOR``。
    """
    precision = torch.where(
        torch.isfinite(data.r), 1 / data.r, torch.zeros_like(data.r)
    )
    precision = precision * obs_weights[..., None]
    persons = data.index("person")
    n, k = data.rep.n_persons, data.x.shape[-1]
    W = torch.zeros(
        (*precision.shape[:-2], n, k), dtype=data.x.dtype, device=data.x.device
    )
    W.index_add_(W.dim() - 2, persons, precision)
    values = torch.where(precision > 0, data.x, torch.zeros_like(data.x))
    lead = torch.broadcast_shapes(values.shape[:-2], precision.shape[:-2])
    S = torch.zeros((*lead, n, k), dtype=data.x.dtype, device=data.x.device)
    S.index_add_(S.dim() - 2, persons, values * precision)
    has = W > 0
    raw = S / W.clamp_min(1e-12)
    weight = person_weights[..., None] * has
    total = weight.sum(-2)
    mean = (weight * raw).sum(-2) / total
    spread = (weight * (raw - mean[..., None, :]) ** 2).sum(-2) / total
    noise = (weight / W.clamp_min(1e-12)).sum(-2) / total
    between = (spread - noise).clamp_min(FLOOR)
    precision_b = W + 1 / between[..., None, :]
    b = (S + (mean / between)[..., None, :]) / precision_b
    return Baselines(b, 1 / precision_b)


def total_variance(data: Data, base: Baselines, person_weights):
    """V：来源的平均风格偏离 P 的基线的方差，扣除抽样噪声。

    每个 (P, 来源) 流满足 E[d²] = V + 1/W + Var(b̂)。按随机效应
    元分析的矩估计，各流以证据 W 为权平均后解出 V：
    V = Σ W (d² − 1/W − Var(b̂)) / Σ W。大多数流只有几条消息，等权
    平均时它们的抽样方差估计误差会主导结果。
    """
    W, S = data.pair_evidence()
    persons = data.tensor(data.rep.stream_person, torch.int64)
    b = base.b.index_select(base.b.dim() - 2, persons)
    var_b = base.variance.index_select(base.variance.dim() - 2, persons)
    d = S / W.clamp_min(1e-12) - b
    excess = d**2 - 1 / W.clamp_min(1e-12) - var_b
    weight = person_weights[..., persons][..., None] * W
    V = (weight * excess).sum(-2) / weight.sum(-2)
    return V.clamp_min(FLOOR)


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
    为标量或形状为前导批量维的张量，``V`` 为 (..., K)。
    """
    rep = data.rep
    b = base.b.index_select(base.b.dim() - 2, data.index("person"))
    last = data.tensor(np.maximum(rep.last, 0), torch.int64)
    reply = data.tensor(rep.reply)[:, None]
    previous = torch.nan_to_num(data.x[..., last, :] - b) * reply
    z = data.x - b
    if model == "none":
        return z, previous[..., None]
    W, S = data.evidence(gamma_index, stream)
    _, theta, _, _ = posterior(
        W,
        S,
        b,
        rep.tensor("row_obs", W.device),
        rep.tensor("target", W.device),
        c,
        V,
    )
    return z, torch.stack([theta - b, previous], dim=-1)


RIDGE = 1e-10  # 相对对角线均值的岭项


def _solve(gram, rhs):
    """半正定方程组 gram · x = rhs，加极小的岭项后求解。

    Gram 矩阵可能奇异：时段指示变量在第一组内去均值后线性相关，
    某些时段或某一列在部分重抽样中权重全为 0。岭项使这些方向的
    解为 0，拟合值不受影响；批量伪逆在 GPU 上要做 SVD，慢得多。
    """
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    eye = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device)
    return torch.linalg.solve(gram + RIDGE * scale[..., None, None] * eye, rhs)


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


def _observed_codes(data: Data, name: str):
    """只在观测上编号的组：非观测的消息权重为 0，归入第 0 组。"""
    key = ("observed codes", name)
    if key not in data._cache:
        values = data.index(name).cpu().numpy()
        observed = data.rep.observed
        codes = np.zeros(len(values), dtype=np.int64)
        codes[observed] = np.unique(values[observed], return_inverse=True)[1]
        data._cache[key] = (
            torch.as_tensor(codes, device=data.x.device),
            int(codes.max()) + 1,
        )
    return data._cache[key]


@dataclass
class _Cells:
    """两组固定效应在观测上出现的格子 (g, t)。

    第二组的水平按格子图的连通块分块（同一 g 的格子把它们的 t 连在
    一起），每块补齐到同样大小 ``size``，Gram 矩阵按块求解。
    ``slot`` 是 t 在分块向量中的位置，``diagonal`` 是它在分块矩阵
    对角线上的位置；``i``、``j`` 是同一 g 内的全部有序格子对，
    ``position`` 是格子对在分块矩阵中的位置。
    """

    row: torch.Tensor  # (N,) 每条消息的格子
    g: torch.Tensor  # (格子数,)
    slot: torch.Tensor  # (格子数,) 格子的 t 在分块向量中的位置
    diagonal: torch.Tensor  # (格子数,)
    i: torch.Tensor
    j: torch.Tensor
    position: torch.Tensor
    n_g: int
    blocks: int
    size: int


def _cells(data: Data, groups: tuple[str, str]) -> _Cells:
    key = ("cells", groups)
    if key not in data._cache:
        first, n_g = _observed_codes(data, groups[0])
        second, n_t = _observed_codes(data, groups[1])
        flat = (first * n_t + second).cpu().numpy()
        cells, row = np.unique(flat, return_inverse=True)
        cell_g, cell_t = cells // n_t, cells % n_t
        graph = scipy.sparse.coo_matrix(
            (np.ones(len(cells)), (cell_g, n_g + cell_t)),
            shape=(n_g + n_t, n_g + n_t),
        )
        labels = scipy.sparse.csgraph.connected_components(
            graph, directed=False
        )[1][n_g:]
        block = np.unique(labels, return_inverse=True)[1]
        local = pd.Series(block).groupby(block).cumcount().to_numpy()
        size = int(local.max()) + 1
        slot = block * size + local
        diagonal = slot * size + local
        frame = pd.DataFrame({"cell": np.arange(len(cells)), "g": cell_g})
        pairs = frame.merge(frame, on="g")
        i, j = pairs["cell_x"].to_numpy(), pairs["cell_y"].to_numpy()
        ti, tj = cell_t[i], cell_t[j]
        as_t = lambda a: torch.as_tensor(a, device=data.x.device)  # noqa: E731
        data._cache[key] = _Cells(
            row=as_t(row),
            g=as_t(cell_g),
            slot=as_t(slot[cell_t]),
            diagonal=as_t(diagonal[cell_t]),
            i=as_t(i),
            j=as_t(j),
            position=as_t(slot[ti] * size + local[tj]),
            n_g=n_g,
            blocks=int(block.max()) + 1,
            size=size,
        )
    return data._cache[key]


def _absorb_groups(data: Data, values, weight, groups: tuple[str, ...]):
    """吸收固定效应。

    一组时在组内去均值。两组时按 Frisch–Waugh 精确求解：``values``
    和第二组的指示变量都在第一组内去均值，再在每个特征内把
    ``values`` 对去均值后的指示变量做加权投影。指示变量不展开，它们
    的 Gram 矩阵由格子 (g, t) 上的权重和 A 算出：
    D̃ᵀWD̃ = diag(Σ_g A_g) − Σ_g A_g A_gᵀ / s_g，只在实际出现的格子
    和同一 g 内的格子对上计算，按连通块分块求解。第一组内去均值后，
    组均值项与 ``values`` 的交叉积为 0。
    """
    first, n_first = _observed_codes(data, groups[0])
    values = _demean(values, weight, first, n_first)
    if len(groups) == 1:
        return values
    cells = _cells(data, groups)
    lead, k = weight.shape[:-2], weight.shape[-1]
    axis = weight.dim() - 2
    n_b, size = cells.blocks, cells.size
    A = weight.new_zeros((*lead, len(cells.g), k))
    A.index_add_(axis, cells.row, weight)
    s = weight.new_zeros((*lead, cells.n_g, k))
    s.index_add_(axis, cells.g, A)
    scaled = A / s.index_select(axis, cells.g).clamp_min(1e-12)
    pairs = A.index_select(axis, cells.i) * scaled.index_select(axis, cells.j)
    gram = weight.new_zeros((*lead, n_b * size * size, k))
    gram.index_add_(axis, cells.diagonal, A)
    gram.index_add_(axis, cells.position, -pairs)
    # (…, K, 块, size, size)
    gram = gram.unflatten(axis, (n_b, size, size)).movedim(-1, -4)
    row_slot = cells.slot[cells.row]
    cross = values.new_zeros(
        (*values.shape[:-3], n_b * size, *values.shape[-2:])
    )
    cross.index_add_(values.dim() - 3, row_slot, weight[..., None] * values)
    cross = cross.unflatten(values.dim() - 3, (n_b, size)).movedim(-2, -4)
    delta = _solve(gram, cross).flatten(-3, -2)  # (…, K, 块 × size, m)
    # Σ_t A_gt δ_t / s_g：每个格子的 δ_t 按 A / s 加到它的 g 上
    at_cell = (
        delta.index_select(-2, cells.slot) * scaled.movedim(-1, -2)[..., None]
    )
    group_mean = at_cell.new_zeros(
        (*at_cell.shape[:-2], cells.n_g, at_cell.shape[-1])
    )
    group_mean.index_add_(-2, cells.g, at_cell)
    fitted = delta.index_select(-2, row_slot) - group_mean.index_select(
        -2, first
    )
    return values - fitted.movedim(-3, -2)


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
    values = _absorb_groups(data, values, weight, setting.groups)
    if not setting.stage:
        return values
    values, d = values[..., : 1 - STAGES], values[..., 1 - STAGES :]
    gram = torch.einsum("...nk,...nka,...nkb->...kab", weight, d, d)
    cross = torch.einsum("...nk,...nka,...nkm->...kam", weight, d, values)
    coef = _solve(gram, cross)
    return values - torch.einsum("...nka,...kam->...nkm", d, coef)


def _prepare(data: Data, z, u, obs_weights, setting: Setting):
    """去掉固定效应后的 (z, u) 与权重 w = 观测权重 / r。"""
    ok = torch.isfinite(z) & torch.isfinite(data.r)
    r = torch.where(ok, data.r, torch.ones_like(data.r))
    w = torch.where(ok, obs_weights[..., None] / r, torch.zeros_like(r))
    values = torch.cat(
        [torch.where(ok, z, torch.zeros_like(z))[..., None], u], dim=-1
    )
    values = torch.where(ok[..., None], values, torch.zeros_like(values))
    values = absorb(data, values, w, setting)
    return values[..., 0], values[..., 1:], w, ok, r


def regression(data, z, u, obs_weights, setting: Setting):
    """加权最小二乘 z ≈ u β，误差方差 φ r。

    返回 β (..., q)、φ (...)、对数似然 (...) 和有效条目数。某一列在
    部分重抽样中全为 0 时其系数为 0（``_solve``）。
    """
    z, u, w, ok, r = _prepare(data, z, u, obs_weights, setting)
    A = torch.einsum("...nk,...nkp,...nkq->...pq", w, u, u)
    rhs = torch.einsum("...nk,...nkp,...nk->...p", w, u, z)
    beta = _solve(A, rhs[..., None])[..., 0]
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
):
    z, u = design(data, base, c, V, gamma_index, stream, model)
    beta, phi, loglik, _ = regression(data, z, u, obs_weights, setting)
    if model == "none":
        return torch.zeros_like(phi), beta[..., 0], phi, loglik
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
    cluster_weights=None,
    gamma_index: int = 0,
    stream: str = "received",
    model: str = "partial",
    c_grid=C_GRID,
) -> Fit:
    """全部参数。``model`` 固定 c（specific 为 0，pooled 为 1）
    或 ρ（none 为 0）；``partial`` 在 c 的网格上求剖面似然，再在
    最大值附近插值。
    """
    obs_w, person_w = unit_weights(data, cluster_weights)
    base = baselines(data, obs_w, person_w)
    V = total_variance(data, base, person_w)
    lead = torch.broadcast_shapes(data.x.shape[:-2], obs_w.shape[:-1])
    args = (base, V, obs_w, gamma_index, stream)
    if model != "partial":
        value = {"none": 0.0, "specific": 0.0, "pooled": 1.0}[model]
        c = torch.full(lead, value, dtype=data.x.dtype, device=data.x.device)
        rho, eta, phi, loglik = fit_at(data, setting, c, *args, model)
        return Fit(c, rho, eta, phi, loglik, V)
    profile = torch.stack(
        [
            fit_at(data, setting, float(c), *args)[3].expand(lead)
            for c in c_grid
        ],
        dim=-1,
    )
    c_hat = _refine(data.tensor(c_grid), profile)
    rho, eta, phi, loglik = fit_at(data, setting, c_hat, *args)
    return Fit(c_hat, rho, eta, phi, loglik, V, profile)


def estimate_gamma(data: Data, setting: Setting, cluster_weights=None, **kw):
    """在回放的 γ 网格上取似然最大的 γ。

    返回 (最优 γ 的位置, 每个 γ 的拟合)。
    """
    fits = [
        estimate(data, setting, cluster_weights, gamma_index=i, **kw)
        for i in range(len(data.rep.gammas))
    ]
    loglik = torch.stack([f.loglik for f in fits], dim=-1)
    return loglik.argmax(-1), fits


def cluster_draws(n_clusters: int, n: int, seed: int) -> np.ndarray:
    """单位有放回重抽样的权重，形状 (n, 单位数)。"""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), n)


def folds(n_clusters: int) -> np.ndarray:
    """每个单位所属的折；单位不多于 ``FOLDS`` 个时每个单位一折。"""
    if n_clusters <= FOLDS:
        return np.arange(n_clusters)
    rng = np.random.default_rng(FOLD_SEED)
    return rng.permutation(np.arange(n_clusters) % FOLDS)


def predictive_score(
    data: Data,
    setting: Setting,
    model: str,
    gamma_index: int = 0,
    c_grid=C_GRID,
) -> torch.Tensor:
    """留出一折的预测对数似然，形状 (..., 折数)。

    在其余折上估计学习者的参数（c、ρ、η、φ 和 V），再对留出折计算
    对数似然；留出折的基线和固定效应只用留出折本身估计，所有模型
    相同。
    """
    assignment = data.tensor(folds(data.n_clusters), torch.int64)
    scores = []
    for fold in range(int(assignment.max()) + 1):
        held = (assignment == fold).to(data.x.dtype)
        fit = estimate(
            data, setting, 1 - held, gamma_index, model=model, c_grid=c_grid
        )
        obs_w, person_w = unit_weights(data, held)
        base = baselines(data, obs_w, person_w)
        z, u = design(data, base, fit.c, fit.V, gamma_index, model=model)
        z, u, w, ok, r = _prepare(data, z, u, obs_w, setting)
        coef = (
            fit.eta[..., None]
            if model == "none"
            else torch.stack([fit.rho, fit.eta], dim=-1)
        )
        residual = z - torch.einsum("...nkp,...p->...nk", u, coef)
        phi = fit.phi[..., None, None]
        scores.append(
            -0.5
            * (
                obs_w[..., None] * ok * torch.log(2 * torch.pi * phi * r)
                + w * residual**2 / phi
            ).sum((-2, -1))
        )
    return torch.stack(scores, dim=-1)
