"""按局内顺序回放全部消息，为每条可评分的发言建立预测输入。

每个 (局, 国家) 是一个人，状态互不共享。每到一条 P → B 消息，依次：

1. 用 P 此前的收信、自己的发言和当前对象，算出本人近期变化、
   即时回应信号和信念变化；
2. P 已完成校准时，记下这一行的预测输入；
3. 这时才读这条消息的真实风格，加入 P 的发言历史；
4. 把它作为 B 收到的一条消息，更新 B 的收信统计。

P 收不到的私信不会改变 P 的状态。真实数据和合成数据走同一套
更新：给定 ``simulate_coefficients`` 时，校准之后的发言由模型
生成，之后的历史也用生成值。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .beliefs import readout

TRACE_NAMES = (
    "shared_mean",
    "partner_mean",
    "partner_variance",
    "reference_readout",
    "self_mean",
)


@dataclass
class Trials:
    rows: np.ndarray  # (n,) 在消息表中的行号
    X: np.ndarray  # (n, K, 系数数) phi、kappa、rho 各自的预测信号
    Y: np.ndarray  # (n, K) 目标残差减去个人基线 b
    baselines: np.ndarray  # (n, K) 个人基线 b
    names: tuple[str, ...]  # X 最后一维对应的系数名
    metadata: pd.DataFrame  # 每个目标的身份和发言前的历史计数
    traces: dict[str, np.ndarray]  # 每个目标发言前的内部状态，见 TRACE_NAMES
    generated_residuals: np.ndarray | None = (
        None  # 合成数据：全部消息的残差（校准期为真实值）
    )

    def subset(self, mask) -> Trials:
        mask = np.asarray(mask, dtype=bool)
        return Trials(
            self.rows[mask],
            self.X[mask],
            self.Y[mask],
            self.baselines[mask],
            self.names,
            self.metadata[mask].reset_index(drop=True),
            {k: v[mask] for k, v in self.traces.items()},
        )


class Person:
    """一局里一个人的状态。"""

    def __init__(self, k: int, n_sources: int, self_history_window: int):
        self.W = np.zeros(n_sources)  # 每个来源的累计精度 Σ 1/r
        self.S = np.zeros((n_sources, k))  # 每个来源的加权和 Σ x/r
        self.reference_W = None  # 校准结束时的 W、S
        self.reference_S = None
        self.calibration = []
        self.b = None  # 个人基线：最早若干条有效发言的均值
        self.own = deque(maxlen=self_history_window)
        self.last_incoming = None  # (行号, 来源, 风格)
        self.last_outgoing = -1
        self.n_in = 0
        self.n_out = 0
        self.in_by_source = np.zeros(n_sources, int)


def coefficient_names(config, model: str) -> tuple[str, ...]:
    names = []
    if config.include_self_history:
        names.append("phi")
    if config.include_echo:
        names.append("kappa")
    if model != "baseline":
        names.append("rho")
    return tuple(names)


def replay(
    messages: pd.DataFrame,
    residuals: np.ndarray,
    config,
    model: str = "hierarchical",
    tau2: float = 1.0,
    simulate_coefficients: dict | None = None,
    simulation_noise_sd: float = 1.0,
    seed: int | None = None,
) -> Trials:
    config.validate()
    if len(messages) != len(residuals):
        raise ValueError("消息表和残差的行数不一致")
    k = residuals.shape[1]
    senders = messages["speakers"].to_numpy()
    recipients = messages["receivers"].to_numpy()
    games = messages["game_id"].to_numpy()
    countries = {
        name: i
        for i, name in enumerate(sorted(set(senders) | set(recipients)))
    }
    names = coefficient_names(config, model)
    simulating = simulate_coefficients is not None
    if simulating:
        truth = np.array([simulate_coefficients[name] for name in names])
        generated = np.array(residuals, copy=True)
        rng = np.random.default_rng(seed)

    people = {}
    xs, ys, bs, rows, history = [], [], [], [], []
    trace = {name: [] for name in TRACE_NAMES}
    for i, (game, sender, recipient, observed) in enumerate(
        zip(games, senders, recipients, residuals, strict=True)
    ):
        for who in (sender, recipient):
            if (game, who) not in people:
                people[(game, who)] = Person(
                    k, len(countries), config.self_history_window
                )
        p, receiver = people[(game, sender)], people[(game, recipient)]
        partner, source = countries[recipient], countries[sender]
        valid = bool(np.isfinite(observed).all())
        actual = observed

        if p.b is not None and valid:
            h = np.mean(p.own, axis=0) if p.own else p.b.copy()
            # 即时回应：最近一条收信来自当前对象，且收到后 P 还没
            # 发过消息
            echo = np.zeros(k)
            active = False
            if p.last_incoming is not None:
                last_row, last_source, last_style = p.last_incoming
                active = (
                    last_source == partner
                    and last_row > p.last_outgoing
                    and last_style is not None
                )
                if active:
                    echo = last_style - p.b
            columns = []
            if config.include_self_history:
                columns.append(h - p.b)
            if config.include_echo:
                columns.append(echo)
            if model != "baseline":
                current, mg, mj, var = readout(
                    p.W, p.S, p.b, partner, model, tau2, config
                )
                if config.adaptation_reference == "calibration_posterior":
                    reference = readout(
                        p.reference_W,
                        p.reference_S,
                        p.b,
                        partner,
                        model,
                        tau2,
                        config,
                    )[0]
                else:
                    reference = p.b.copy()
                columns.append(current - reference)
            else:
                mg = mj = reference = p.b.copy()
                var = np.zeros(k)
            x = np.column_stack(columns) if columns else np.zeros((k, 0))
            if simulating:
                actual = (
                    p.b + x @ truth + rng.normal(0, simulation_noise_sd, k)
                )
                generated[i] = actual
            xs.append(x)
            ys.append(actual - p.b)
            bs.append(p.b.copy())
            rows.append(i)
            history.append(
                (
                    p.n_in,
                    p.n_out,
                    int(p.in_by_source[partner]),
                    int(p.n_in - p.in_by_source[partner]),
                    bool(active),
                )
            )
            for key, value in zip(
                TRACE_NAMES, (mg, mj, var, reference, h), strict=True
            ):
                trace[key].append(value.copy())

        # 目标到这里才揭晓；以下更新只影响之后的行
        p.last_outgoing = i
        p.n_out += 1
        if valid:
            p.own.append(actual.copy())
            if p.b is None:
                p.calibration.append(actual.copy())
                if len(p.calibration) == config.calibration_messages:
                    p.b = np.mean(p.calibration, axis=0)
                    p.reference_W = p.W.copy()
                    p.reference_S = p.S.copy()
        receiver.last_incoming = (i, source, actual.copy() if valid else None)
        receiver.n_in += 1
        receiver.in_by_source[source] += 1
        if valid:
            receiver.W[source] += 1 / config.input_noise_variance
            receiver.S[source] += actual / config.input_noise_variance

    n = len(xs)
    rows = np.array(rows, int)
    metadata = messages.iloc[rows][
        [
            "game_id",
            "absolute_message_index",
            "speakers",
            "receivers",
            "years",
            "seasons",
        ]
    ].reset_index(drop=True)
    counts = pd.DataFrame(
        history,
        columns=[
            "n_prior_incoming",
            "n_prior_outgoing",
            "n_prior_from_partner",
            "n_prior_from_others",
            "immediate_response",
        ],
    )
    metadata = pd.concat(
        [metadata, counts.astype({"immediate_response": bool})], axis=1
    )
    return Trials(
        rows,
        np.asarray(xs).reshape(n, k, len(names)),
        np.asarray(ys).reshape(n, k),
        np.asarray(bs).reshape(n, k),
        names,
        metadata,
        {
            key: np.asarray(values).reshape(n, k)
            for key, values in trace.items()
        },
        generated if simulating else None,
    )
