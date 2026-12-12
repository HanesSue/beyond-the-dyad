"""按时间回放：每条观测发出之前，发信人从每个来源收到过哪些消息。

输入是 ``corpus.Corpus``。学习者 P 发出的每条私信 t 是一个观测；发给
学习者的每条私信是他的一条输入，称为一条边。同一 (P, 来源 j) 的边
构成一个流，按时间排列。收发结构与风格值分开记录：结构只由语料
决定，风格值 x 可以是真实数据、生成数据或替换输入，观测精度 1/r
来自测量。

对观测 t 和此前来过信的每个来源 j，证据行 (t, j) 记录 j 在 t 之前的
最后一条边，以及此后到 t 之前 P 又收到的条数 a。记忆衰减时，P 每
收到一条消息，已有证据乘以 γ，于是

    W_tj = γ^a D_W，  S_tj = γ^a D_S，

D 是流上按 γ 衰减的累计和 D_k = γ^(g_k) D_(k−1) + v_k，g_k 是同一流
相邻两条边之间 P 收到的条数（位置差），v 是 1/r 或 x/r。学习者的
后验只依赖每行的 (W, S)。

``unseen`` 输入流把 P 从 j 收到的每条消息换成 j 此前最近一条发给
P 以外的人的私信（在 ``Corpus.unseen_window`` 之内；找不到时这条边
不提供证据）：同一发信人、同一时段，但 P 看不到。观测 t 的收信人 B
本人的证据保持真实。``unprompted`` 只保留发出时 P 还没有给来源写过
信的消息，它们不可能是来源对 P 的适应。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from ..corpus import Corpus

STREAMS = ("received", "unseen", "unprompted")


@dataclass
class Replay:
    persons: pd.DataFrame  # world、person、learner、cluster
    sender: np.ndarray  # (N,) 人的编号
    recipient: np.ndarray  # (N,)
    time: np.ndarray  # (N,)
    observed: np.ndarray  # (N,) 发信人是学习者
    period: np.ndarray  # (N,) 世界 × 时段
    pair: np.ndarray  # (N,) 发信人 × 收信人（有向）
    person_context: np.ndarray  # (N,) 发信人 × 语境
    thread: np.ndarray  # (N,) 话题编号，没有话题为 −1
    cluster: np.ndarray  # (N,) 发信人的重抽样单位，非学习者为 −1
    received: np.ndarray  # (N,) 此前收到的总条数
    heard: np.ndarray  # (N,) 此前从收信人收到的条数
    written: np.ndarray  # (N,) 此前给收信人写过信
    reply: np.ndarray  # (N,) 直接回复收信人
    last: np.ndarray  # (N,) 直接回复时收信人最近一条消息的行号，否则 −1
    # 边：发给学习者的消息，按 (收信人, 来源, 时间) 排列，同一流连续
    edge: np.ndarray  # (M,) 消息行号
    edge_stream: np.ndarray  # (M,) 流编号
    edge_gap: np.ndarray  # (M,) 与同一流上一条边的位置差，流首为 0
    edge_rank: np.ndarray  # (M,) 流内序号
    edge_unprompted: np.ndarray  # (M,)
    edge_unseen: np.ndarray  # (M,) 替换消息的行号，找不到为 −1
    edge_of: np.ndarray  # (N,) 消息作为边的编号，收信人不是学习者为 −1
    stream_person: np.ndarray  # (S,) 流的学习者
    stream_source: np.ndarray  # (S,) 流的来源
    stream_first: np.ndarray  # (S,) 流的第一条边
    # 每个学习者按时间排列的收信：inbox[inbox_start[P]:inbox_start[P+1]]
    inbox: np.ndarray
    inbox_start: np.ndarray
    # 证据行：观测 × 此前来过信的来源，按观测排列
    row_obs: np.ndarray  # (R,)
    row_edge: np.ndarray  # (R,)
    row_age: np.ndarray  # (R,)
    row_own: np.ndarray  # (R,) 来源是观测的收信人
    row_start: np.ndarray  # (N + 1,) 观测 t 的行是 row_start[t]:row_start[t+1]
    target: np.ndarray  # (N,) (t, 收信人) 的行，没有为 −1
    gammas: tuple[float, ...]
    _device_cache: dict = field(default_factory=dict, repr=False)

    @property
    def n(self) -> int:
        return len(self.sender)

    @property
    def n_persons(self) -> int:
        return len(self.persons)

    @property
    def stage(self) -> np.ndarray:
        """(N,) 关系阶段 0–3：2 × 收到过收信人的消息 + ``written``。"""
        return 2 * (self.heard > 0) + self.written

    def tensor(self, name: str, device):
        """整数数组转到指定设备，按需缓存。"""
        key = (name, str(device))
        if key not in self._device_cache:
            self._device_cache[key] = torch.as_tensor(
                getattr(self, name), device=device
            )
        return self._device_cache[key]


def _offsets(groups: np.ndarray, n_groups: int) -> np.ndarray:
    """已排序的组编号 → 每组起点（长度 n_groups + 1）。"""
    return np.searchsorted(groups, np.arange(n_groups + 1))


def _within(groups: np.ndarray) -> np.ndarray:
    """已排序的组编号 → 组内序号。"""
    if len(groups) == 0:
        return np.zeros(0, dtype=np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
    lengths = np.diff(np.r_[starts, len(groups)])
    return np.arange(len(groups)) - np.repeat(starts, lengths)


def _replacement(sender, recipient, time, world, edges, window) -> np.ndarray:
    """每条边（j → P）：j 此前最近一条发给 P 以外的人的私信。"""
    out = np.full(len(edges), -1)
    order = np.lexsort((np.arange(len(sender)), time, sender))
    by_sender = pd.Series(np.arange(len(order))).groupby(sender[order]).indices
    edges_by_sender = (
        pd.Series(np.arange(len(edges))).groupby(sender[edges]).indices
    )
    for j, mine in edges_by_sender.items():
        rows = order[by_sender[j]]
        rec, tim = recipient[rows], time[rows]
        # 每个位置之前最近一条收信人不同的消息
        different = np.full(len(rows), -1)
        for k in range(1, len(rows)):
            different[k] = k - 1 if rec[k - 1] != rec[k] else different[k - 1]
        for e in mine:
            i = edges[e]
            k = np.searchsorted(tim, time[i], side="left") - 1
            if k >= 0 and rec[k] == recipient[i]:
                k = different[k]
            if (
                k >= 0
                and world[rows[k]] == world[i]
                and time[i] - tim[k] <= window
            ):
                out[e] = rows[k]
    return out


def replay(corpus: Corpus, gammas: tuple[float, ...] = (1.0,)) -> Replay:
    messages = corpus.messages
    persons = corpus.persons()
    index = {
        key: i
        for i, key in enumerate(
            zip(persons["world"], persons["person"], strict=True)
        )
    }
    world = messages["world"].to_numpy()
    sender = np.array(
        [index[k] for k in zip(world, messages["sender"], strict=True)]
    )
    recipient = np.array(
        [index[k] for k in zip(world, messages["recipient"], strict=True)]
    )
    time = messages["time"].to_numpy()
    n, n_persons = len(messages), len(persons)
    learner = persons["learner"].to_numpy()
    observed = learner[sender]
    period = pd.factorize(
        messages["world"] + "|" + messages["period"], sort=True
    )[0]
    pair = pd.factorize(sender * n_persons + recipient, sort=True)[0]
    person_context = pd.factorize(
        pd.Series(sender).astype(str) + "|" + messages["context"].to_numpy(),
        sort=True,
    )[0]
    thread = messages["thread"].to_numpy()
    thread_code = np.where(
        thread == "",
        -1,
        pd.factorize(messages["world"] + "|" + messages["thread"])[0],
    )
    cluster = persons["cluster"].to_numpy()[sender]

    # 每个学习者按时间排列的收信
    incoming = np.flatnonzero(learner[recipient])
    incoming = incoming[
        np.lexsort((incoming, time[incoming], recipient[incoming]))
    ]
    inbox_owner = recipient[incoming]
    inbox_start = _offsets(inbox_owner, n_persons)
    position = _within(inbox_owner)

    # 边：按 (收信人, 来源, 位置) 排列
    order = np.lexsort((position, sender[incoming], inbox_owner))
    edge = incoming[order]
    edge_pos = position[order]
    owner, source = inbox_owner[order], sender[edge]
    new_stream = np.r_[
        True, (owner[1:] != owner[:-1]) | (source[1:] != source[:-1])
    ]
    edge_stream = np.cumsum(new_stream) - 1
    edge_rank = _within(edge_stream)
    edge_gap = np.where(new_stream, 0, edge_pos - np.r_[0, edge_pos[:-1]])
    stream_start = np.flatnonzero(new_stream)
    stream_person, stream_source = owner[stream_start], source[stream_start]
    stream_bounds = np.r_[stream_start, len(edge)]
    edge_of = np.full(n, -1)
    edge_of[edge] = np.arange(len(edge))

    # 观测：此前收到的条数，以及每个来源在此之前的最后一条边
    observed_rows = np.flatnonzero(observed)
    obs_by_person = (
        pd.Series(observed_rows).groupby(sender[observed_rows]).indices
    )
    streams_of = (
        pd.Series(np.arange(len(stream_start))).groupby(stream_person).indices
    )
    received = np.zeros(n, dtype=np.int64)
    rows_obs, rows_edge, rows_age = [], [], []
    for p, positions in obs_by_person.items():
        obs = observed_rows[positions]
        box = incoming[inbox_start[p] : inbox_start[p + 1]]
        m = np.searchsorted(time[box], time[obs], side="left")
        received[obs] = m
        for s in streams_of.get(p, ()):
            a, b = stream_bounds[s], stream_bounds[s + 1]
            k = np.searchsorted(edge_pos[a:b], m, side="left") - 1
            active = k >= 0
            rows_obs.append(obs[active])
            rows_edge.append(a + k[active])
            rows_age.append(m[active] - 1 - edge_pos[a + k[active]])
    row_obs = np.concatenate(rows_obs)
    row_edge = np.concatenate(rows_edge)
    row_age = np.concatenate(rows_age)
    sort = np.argsort(row_obs, kind="stable")
    row_obs, row_edge, row_age = row_obs[sort], row_edge[sort], row_age[sort]
    row_own = sender[edge[row_edge]] == recipient[row_obs]
    row_start = _offsets(row_obs, n)
    target = np.full(n, -1)
    target[row_obs[row_own]] = np.flatnonzero(row_own)
    heard = np.zeros(n, dtype=np.int64)
    has = target >= 0
    heard[has] = edge_rank[row_edge[target[has]]] + 1

    # 此前是否给收信人写过信
    chrono = np.lexsort((np.arange(n), time))
    written = np.zeros(n, dtype=bool)
    written[chrono] = (
        pd.Series(pair[chrono]).groupby(pair[chrono]).cumcount().to_numpy() > 0
    )

    # 直接回复：P 最近收到的一条来自 B，且 P 在那之后还没有发过信
    reply = np.zeros(n, dtype=bool)
    last = np.full(n, -1)
    for positions in obs_by_person.values():
        obs = observed_rows[positions]
        m = received[obs]
        p = sender[obs[0]]
        latest = incoming[inbox_start[p] + np.maximum(m - 1, 0)]
        previous = np.r_[-1, obs[:-1]]
        answered = (
            (m > 0)
            & (sender[latest] == recipient[obs])
            & ((previous < 0) | (time[np.maximum(previous, 0)] < time[latest]))
        )
        reply[obs[answered]] = True
        last[obs[answered]] = latest[answered]

    # 来源发出这条消息时，P 是否已给来源写过信
    first_written = (
        pd.Series(time[chrono]).groupby(pair[chrono]).first().to_numpy()
    )
    pair_of = dict(
        zip(
            sender * n_persons + recipient,
            pair,
            strict=True,
        )
    )
    back = np.array(
        [pair_of.get(recipient[i] * n_persons + sender[i], -1) for i in edge]
    )
    edge_unprompted = (back < 0) | (
        first_written[np.maximum(back, 0)] >= time[edge]
    )

    edge_unseen = _replacement(
        sender, recipient, time, world, edge, corpus.unseen_window
    )
    return Replay(
        persons=persons,
        sender=sender,
        recipient=recipient,
        time=time,
        observed=observed,
        period=period,
        pair=pair,
        person_context=person_context,
        thread=thread_code,
        cluster=cluster,
        received=received,
        heard=heard,
        written=written,
        reply=reply,
        last=last,
        edge=edge,
        edge_stream=edge_stream,
        edge_gap=edge_gap,
        edge_rank=edge_rank,
        edge_unprompted=edge_unprompted,
        edge_unseen=edge_unseen,
        edge_of=edge_of,
        stream_person=stream_person,
        stream_source=stream_source,
        stream_first=stream_start,
        inbox=incoming,
        inbox_start=inbox_start,
        row_obs=row_obs,
        row_edge=row_edge,
        row_age=row_age,
        row_own=row_own,
        row_start=row_start,
        target=target,
        gammas=tuple(gammas),
    )


def precision(r: torch.Tensor) -> torch.Tensor:
    """1/r，缺失的特征为 0。"""
    return torch.where(torch.isfinite(r), 1 / r, torch.zeros_like(r))


def edge_values(rep: Replay, x, r, stream: str = "received"):
    """每条边的 (1/r, x/r)：(M, K) 与 (..., M, K)。"""
    p = precision(r)
    v = torch.where(p > 0, x, torch.zeros_like(x)) * p
    if stream == "unseen":
        replaced = rep.tensor("edge_unseen", x.device)
        found = (replaced >= 0)[:, None].to(x.dtype)
        rows = replaced.clamp_min(0)
        return p[rows] * found, v[..., rows, :] * found
    rows = rep.tensor("edge", x.device)
    if stream == "unprompted":
        keep = rep.tensor("edge_unprompted", x.device)[:, None].to(x.dtype)
        return p[rows] * keep, v[..., rows, :] * keep
    return p[rows], v[..., rows, :]


def _rank_batches(rep: Replay, device) -> list[torch.Tensor]:
    """流内序号为 1、2、... 的边，各一批。"""
    key = ("rank_batches", str(device))
    if key not in rep._device_cache:
        order = np.argsort(rep.edge_rank, kind="stable")
        bounds = np.searchsorted(
            rep.edge_rank[order], np.arange(rep.edge_rank.max() + 2)
        )
        rep._device_cache[key] = [
            torch.as_tensor(order[a:b], device=device)
            for a, b in zip(bounds[1:-1], bounds[2:], strict=True)
        ]
    return rep._device_cache[key]


def decay(rep: Replay, values: torch.Tensor, gamma: float) -> torch.Tensor:
    """(..., M, K) 每条边处、流上按 γ 衰减的累计和。"""
    if gamma == 1.0:
        total = values.cumsum(-2)
        first = rep.tensor("stream_first", values.device)
        base = total.index_select(-2, first) - values.index_select(-2, first)
        return total - base.index_select(
            -2, rep.tensor("edge_stream", values.device)
        )
    out = values.clone()
    gap = rep.tensor("edge_gap", values.device)
    for idx in _rank_batches(rep, values.device):
        factor = (gamma ** gap[idx]).to(values.dtype)[:, None]
        out[..., idx, :] = factor * out[..., idx - 1, :] + values[..., idx, :]
    return out


def _age_factor(rep: Replay, gamma: float, like: torch.Tensor):
    key = ("age", gamma, str(like.device), like.dtype)
    if key not in rep._device_cache:
        age = rep.tensor("row_age", like.device)
        rep._device_cache[key] = (gamma**age).to(like.dtype)[:, None]
    return rep._device_cache[key]


def evidence(
    rep: Replay,
    x: torch.Tensor,
    r: torch.Tensor,
    gamma_index: int = 0,
    stream: str = "received",
):
    """每个证据行的 (W, S)：W 为 (R, K)，S 为 (..., R, K)。"""
    gamma = rep.gammas[gamma_index]
    rows = rep.tensor("row_edge", x.device)
    factor = _age_factor(rep, gamma, x)
    p, v = edge_values(rep, x, r)
    W, S = decay(rep, p, gamma)[rows], decay(rep, v, gamma)[..., rows, :]
    if stream != "received":
        p2, v2 = edge_values(rep, x, r, stream)
        W2 = decay(rep, p2, gamma)[rows]
        S2 = decay(rep, v2, gamma)[..., rows, :]
        if stream == "unseen":
            own = rep.tensor("row_own", x.device)[:, None]
            W2, S2 = torch.where(own, W, W2), torch.where(own, S, S2)
        W, S = W2, S2
    return factor * W, factor * S


def pair_evidence(rep: Replay, x: torch.Tensor, r: torch.Tensor):
    """每个流（P, j）的全部来信：W 为 (S, K)，S 为 (..., S, K)。"""
    p, v = edge_values(rep, x, r)
    streams = rep.tensor("edge_stream", x.device)
    n = len(rep.stream_person)
    W = torch.zeros((n, p.shape[-1]), dtype=x.dtype, device=x.device)
    W.index_add_(0, streams, p)
    S = torch.zeros(
        (*v.shape[:-2], n, v.shape[-1]), dtype=x.dtype, device=x.device
    )
    S.index_add_(S.dim() - 2, streams, v)
    return W, S
