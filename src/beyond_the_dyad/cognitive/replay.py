"""按局内顺序回放全部消息，为每条可评分的发言建立预测输入。

每个 (局, 国家) 是一个人，状态互不共享。每到一条 P → B 消息，依次：

1. 用 P 此前的收信、自己的发言和当前对象，算出本人近期变化、
   即时回应信号和信念变化；
2. P 已完成校准时，记下这一行的预测输入；
3. 这时才读这条消息的真实风格，加入 P 的发言历史；
4. 把它作为 B 收到的一条消息，更新 B 的收信统计。

信念的输入由 ``belief_input`` 决定。``received``：P 收到的消息，
P 收不到的私信不会改变 P 的状态。``unseen``（安慰剂）：同一局里
P 既不是发信人也不是收信人的私信，P 收到的消息不进入信念。
``both``：两条输入各自形成信念，各有一个系数（rho 与
rho_unseen）。即时回应、本人历史和收信计数总是按收到的消息算。

真实数据和合成数据走同一套更新：给定 ``simulate_coefficients``
时，校准之后的发言由模型生成，之后的历史也用生成值。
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
    "partner_input_mean",
    "others_input_mean",
)

# 每种 belief_input 用到的输入流，第一条是主输入（内部状态的记录
# 和方向检查都取自它）
STREAMS = {
    "received": ("received",),
    "unseen": ("unseen",),
    "both": ("received", "unseen"),
}
# 输入流对应的系数名和 v0 的名字；只有一条输入流时都用无后缀的名字
_SUFFIX = {"received": "", "unseen": "_unseen"}


@dataclass
class Trials:
    rows: np.ndarray  # (n,) 在消息表中的行号
    X: np.ndarray  # (n, K, 系数数) phi、kappa、rho 各自的预测信号
    Y: np.ndarray  # (n, K) 目标残差减去个人基线 b
    baselines: np.ndarray  # (n, K) 个人基线 b
    names: tuple[str, ...]  # X 最后一维对应的系数名
    metadata: pd.DataFrame  # 每个目标的身份和发言前的历史计数
    traces: dict[str, np.ndarray]  # 每个目标发言前的内部状态
    # 合成数据：全部消息的残差（校准期为真实值）
    generated_residuals: np.ndarray | None = None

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


class Stream:
    """一条信念输入：各来源的累计精度 W = Σ 1/r 与加权和 S = Σ x/r。"""

    def __init__(self, n_sources: int, k: int):
        self.W = np.zeros(n_sources)
        self.S = np.zeros((n_sources, k))
        self.reference = None  # 校准结束时的 (W, S)

    def add(self, source: int, x: np.ndarray, precision: float) -> None:
        self.W[source] += precision
        self.S[source] += x * precision

    def snapshot(self) -> None:
        self.reference = (self.W.copy(), self.S.copy())


class Person:
    """一局里一个人的状态。"""

    def __init__(self, k: int, n_sources: int, config):
        streams = STREAMS[config.belief_input]
        self.streams = {name: Stream(n_sources, k) for name in streams}
        self.calibration = []
        self.b = None  # 个人基线：最早若干条有效发言的均值
        self.own = deque(maxlen=config.self_history_window)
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
        for stream in STREAMS[config.belief_input]:
            names.append("rho" + _stream_suffix(config, stream))
    return tuple(names)


def _stream_suffix(config, stream: str) -> str:
    return "" if len(STREAMS[config.belief_input]) == 1 else _SUFFIX[stream]


def replay(
    messages: pd.DataFrame,
    residuals: np.ndarray,
    config,
    model: str = "hierarchical",
    tau2: float = 1.0,
    v0: float = 1.0,
    v0_unseen: float = 1.0,
    simulate_coefficients: dict | None = None,
    simulation_noise_sd: float = 1.0,
    seed: int | None = None,
) -> Trials:
    """回放一局或多局消息，返回每个评分目标的预测输入。

    ``tau2``、``v0`` 是信念的超参数，以输入噪声 r 为单位；
    ``belief_input`` 为 both 时，未见消息的信念用 ``v0_unseen``。
    基线模型不读信念，这些超参数不起作用。
    """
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
    streams = STREAMS[config.belief_input]
    beliefs = {
        stream: (
            model,
            tau2,
            v0_unseen if _stream_suffix(config, stream) else v0,
            config.readout_partner_weight,
        )
        for stream in streams
    }
    precision = 1 / config.input_noise_variance
    names = coefficient_names(config, model)
    simulating = simulate_coefficients is not None
    if simulating:
        truth = np.array([simulate_coefficients[name] for name in names])
        generated = np.array(residuals, copy=True)
        rng = np.random.default_rng(seed)

    players = {}
    for game, sender, recipient in zip(
        games, senders, recipients, strict=True
    ):
        players.setdefault(game, set()).update((sender, recipient))
    people = {}

    def person(game, who) -> Person:
        if (game, who) not in people:
            people[(game, who)] = Person(k, len(countries), config)
        return people[(game, who)]

    xs, ys, bs, rows, history = [], [], [], [], []
    trace = {name: [] for name in TRACE_NAMES}
    for i, (game, sender, recipient, observed) in enumerate(
        zip(games, senders, recipients, residuals, strict=True)
    ):
        p, receiver = person(game, sender), person(game, recipient)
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
            states = []
            for stream in streams:
                states.append(
                    _belief_change(p, stream, partner, beliefs, model, config)
                )
                if model != "baseline":
                    columns.append(states[-1][0])
            _, mg, mj, var, reference = states[0]
            main = p.streams[streams[0]]
            # 主输入里当前对象和其他来源各自的平均风格
            partner_input = _input_mean(main.W[partner], main.S[partner], k)
            others_input = _input_mean(
                main.W.sum() - main.W[partner],
                main.S.sum(0) - main.S[partner],
                k,
            )
            x = np.column_stack(columns) if columns else np.zeros((k, 0))
            if simulating:
                noise = rng.normal(0, simulation_noise_sd, k)
                actual = p.b + x @ truth + noise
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
            state = (mg, mj, var, reference, h, partner_input, others_input)
            for key, value in zip(TRACE_NAMES, state, strict=True):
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
                    for stream in p.streams.values():
                        stream.snapshot()
        receiver.last_incoming = (i, source, actual.copy() if valid else None)
        receiver.n_in += 1
        receiver.in_by_source[source] += 1
        if valid:
            if "received" in streams:
                receiver.streams["received"].add(source, actual, precision)
            if "unseen" in streams:
                for q in players[game] - {sender, recipient}:
                    person(game, q).streams["unseen"].add(
                        source, actual, precision
                    )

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


def _belief_change(p: Person, stream: str, partner, beliefs, model, config):
    """一条输入流上的信念变化 d，以及要记录的内部状态。

    返回 (d, 共享层均值, 伙伴均值, 伙伴方差, 参照)。基线模型不读
    信念，d 为 0，状态都取个人基线。
    """
    if model == "baseline":
        zero = np.zeros_like(p.b)
        return zero, p.b.copy(), p.b.copy(), zero, p.b.copy()
    s = p.streams[stream]
    current, mg, mj, var = readout(s.W, s.S, p.b, partner, *beliefs[stream])
    if config.adaptation_reference == "calibration_posterior":
        w, total = s.reference
        reference = readout(w, total, p.b, partner, *beliefs[stream])[0]
    else:
        reference = p.b.copy()
    return current - reference, mg, mj, var, reference


def _input_mean(weight: float, total: np.ndarray, k: int) -> np.ndarray:
    """按精度加权的平均输入风格；没有输入时为 NaN。"""
    if weight <= 0:
        return np.full(k, np.nan)
    return total / weight
