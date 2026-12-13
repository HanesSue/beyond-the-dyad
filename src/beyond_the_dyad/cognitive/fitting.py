"""折内拟合（docs/03 第 4 节）。

参数是点估计。损失是复合负对数似然：每条消息在有效坐标上平均，
再在局内按消息平均，最后各局等权。优化用 L-BFGS-B，梯度由
autograd 在 GPU 上计算；φ 与 noise_scale 在对数尺度上优化。每折从
默认值和两个随机起点（向量参数取默认值）在拟合目标上各拟合一次，
按验证目标的损失选出起点，再从该解出发在重拟合目标上拟合，得到
测试用的参数。拟合、验证与重拟合各用自己一侧的训练均值和尺度。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize

from . import mechanisms as mech
from .streams import Streams
from .windows import Fold, moments

MAX_ITER = 500
STARTS = 3
SEED = 20261212
DRIFT_RANK = 4  # M2 在嵌入空间的漂移方向数
GAMES = 12


@dataclass(frozen=True)
class Fit:
    parameters: dict  # 参数名 → 自然尺度上的值
    loss: float
    iterations: int
    converged: bool
    boundary: tuple[str, ...]  # 落在边界上的参数


def _layout(model, ctx):
    return [(p, mech.size(p, ctx)) for p in mech.parameters(model, ctx)]


def _space(p: mech.Parameter, value):
    return np.log(value) if p.log else value


def bounds(model, ctx) -> list[tuple[float, float]]:
    return [
        (_space(p, p.lower), _space(p, p.upper))
        for p, n in _layout(model, ctx)
        for _ in range(n)
    ]


def theta(model, ctx, z) -> dict:
    """优化空间的向量 → 参数字典（张量，自然尺度）。"""
    out, k = {}, 0
    for p, n in _layout(model, ctx):
        value = z[k : k + n] if p.vector else z[k]
        out[p.name] = torch.exp(value) if p.log else value
        k += n
    return out


def starts(model, ctx, rng) -> list[np.ndarray]:
    layout = _layout(model, ctx)
    result = [
        np.concatenate([np.full(n, _space(p, p.default)) for p, n in layout])
    ]
    for _ in range(STARTS - 1):
        result.append(
            np.concatenate(
                [
                    np.full(n, _space(p, p.default))
                    if p.vector
                    else rng.uniform(_space(p, p.lower), _space(p, p.upper), 1)
                    for p, n in layout
                ]
            )
        )
    return result


def game_mean(row, game):
    """各局内按消息平均，再对出现的局等权平均。"""
    total = row.new_zeros(GAMES).index_add(0, game, row)
    count = row.new_zeros(GAMES).index_add(0, game, torch.ones_like(row))
    present = count > 0
    return (total[present] / count[present]).mean()


def loss(model, s: Streams, ctx, values, valid, params: dict):
    mean = mech.means(model, s, ctx, params)
    rows = s.target_row
    row = mech.negative_log_likelihood(
        mean, values[rows], valid[rows], ctx, params
    )
    return game_mean(row, s.target_game)


def fit(model, s: Streams, ctx, values, valid, start) -> Fit:
    device = values.device

    def objective(z):
        z = torch.as_tensor(z, dtype=torch.float64, device=device)
        z.requires_grad_(True)
        value = loss(model, s, ctx, values, valid, theta(model, ctx, z))
        (grad,) = torch.autograd.grad(value, z)
        return value.item(), grad.cpu().numpy()

    box = bounds(model, ctx)
    result = minimize(
        objective,
        np.clip(start, [b[0] for b in box], [b[1] for b in box]),
        jac=True,
        method="L-BFGS-B",
        bounds=box,
        options={"maxiter": MAX_ITER},
    )
    natural = {
        k: v.cpu().numpy() if v.ndim else float(v)
        for k, v in theta(model, ctx, torch.as_tensor(result.x)).items()
    }
    boundary = []
    k = 0
    for p, n in _layout(model, ctx):
        lo, hi = _space(p, p.lower), _space(p, p.upper)
        z = result.x[k : k + n]
        if np.any(np.minimum(z - lo, hi - z) < 1e-6 * (hi - lo)):
            boundary.append(p.name)
        k += n
    return Fit(
        natural,
        float(result.fun),
        int(result.nit),
        bool(result.success),
        tuple(boundary),
    )


def vector(model, ctx, parameters: dict) -> np.ndarray:
    """自然尺度的参数字典 → 优化空间的向量。"""
    return np.concatenate(
        [
            np.atleast_1d(_space(p, np.asarray(parameters[p.name])))
            for p, _ in _layout(model, ctx)
        ]
    )


def tensors(parameters: dict, device) -> dict:
    return {
        k: torch.as_tensor(v, dtype=torch.float64, device=device)
        for k, v in parameters.items()
    }


def training_context(values, valid, rows, binary, embedding, device):
    """``rows`` 一侧的训练均值与尺度；嵌入另取标准化之后的前四个
    主方向作为 M2 的漂移基。"""
    mean, scale = moments(values, valid, rows)
    basis = None
    if embedding:
        x = values[rows & valid[:, 0]]
        x = torch.as_tensor((x - mean) / scale, device=device)
        basis = torch.linalg.svd(x, full_matrices=False)[2][:DRIFT_RANK]
        basis = basis.cpu().numpy()
    return mech.context(mean, scale, binary, embedding, basis, device)


@dataclass(frozen=True)
class Data:
    """一种风格表示的消息层数组，numpy 与计算设备上各一份。"""

    values: np.ndarray  # (N, D)，无效处为 NaN
    valid: np.ndarray  # (N, D) bool
    binary: np.ndarray  # (D,) 二元消息项
    embedding: bool
    values_t: torch.Tensor
    valid_t: torch.Tensor


def data(values, valid, binary, embedding, device) -> Data:
    values = np.where(valid, values, np.nan)
    return Data(
        values,
        valid,
        np.asarray(binary, bool),
        embedding,
        torch.as_tensor(np.nan_to_num(values), device=device),
        torch.as_tensor(valid, device=device),
    )


@dataclass
class FoldFit:
    fold: str
    starts: list[Fit]
    validation: list[float]
    chosen: int
    refit: Fit
    context: mech.Context  # 重拟合一侧，用于测试


def fit_fold(model, s: Streams, data: Data, fold: Fold, seed) -> FoldFit:
    usable = data.valid_t[s.target_row].any(1).cpu().numpy()
    make = (data.values, data.valid, data.binary, data.embedding)
    device = data.values_t.device
    fit_ctx = training_context(*make[:2], fold.fit_messages, *make[2:], device)
    fit_s = s.select(fold.fit & usable)
    rng = np.random.default_rng(seed)
    fits = [
        fit(model, fit_s, fit_ctx, data.values_t, data.valid_t, z0)
        for z0 in starts(model, fit_ctx, rng)
    ]
    del fit_s
    val_s = s.select(fold.validation & usable)
    with torch.no_grad():
        val = [
            loss(
                model,
                val_s,
                fit_ctx,
                data.values_t,
                data.valid_t,
                tensors(f.parameters, device),
            ).item()
            for f in fits
        ]
    del val_s
    chosen = int(np.argmin(val))
    refit_ctx = training_context(
        *make[:2], fold.refit_messages, *make[2:], device
    )
    refit = fit(
        model,
        s.select(fold.refit & usable),
        refit_ctx,
        data.values_t,
        data.valid_t,
        vector(model, refit_ctx, fits[chosen].parameters),
    )
    return FoldFit(fold.id, fits, val, chosen, refit, refit_ctx)


def heldout(model, s: Streams, data: Data, folds, scorable, seed=SEED):
    """每折从默认起点直接在拟合目标上拟合，返回测试目标的逐条负对数
    似然 (K,)（其余为 NaN）和各折的拟合。"""
    usable = data.valid_t[s.target_row].any(1).cpu().numpy()
    device = data.values_t.device
    out = np.full(s.n_targets, np.nan)
    fits = []
    for fold in folds:
        ctx = training_context(
            data.values,
            data.valid,
            fold.refit_messages,
            data.binary,
            data.embedding,
            device,
        )
        z0 = starts(model, ctx, np.random.default_rng(seed))[0]
        f = fit(
            model,
            s.select(fold.refit & usable),
            ctx,
            data.values_t,
            data.valid_t,
            z0,
        )
        test = fold.test & scorable
        sub = s.select(test)
        params = tensors(f.parameters, device)
        with torch.no_grad():
            mean = mech.means(model, sub, ctx, params)
            rows = sub.target_row
            row = mech.negative_log_likelihood(
                mean, data.values_t[rows], data.valid_t[rows], ctx, params
            )
        out[test] = row.cpu().numpy()
        fits.append(f)
    return out, fits
