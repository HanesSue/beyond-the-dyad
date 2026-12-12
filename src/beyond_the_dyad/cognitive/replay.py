"""按局内顺序回放：每条消息发出之前，发信人收到过哪些消息。

收发结构与风格值分开记录。结构只由语料决定（谁在何时发给谁）；风格
值 x 可以是真实数据、生成数据或替换输入，观测精度 1/r 来自测量。
对第 t 条消息（发信人 P、收信人 B），稀疏矩阵 E 的第 7t + j 行列出
P 在 t 之前从来源 j 收到的消息，权重为 γ^a，a 是此后 P 又收到的
消息条数。于是 P 在 t 时刻按来源累计的证据为

    W = E (1/r)，  S = E (x/r)，

学习者的后验只依赖 (W, S)。每条消息都是一个观测：在发信人那里
被解释，在收信人那里成为输入。

``unseen=True`` 时另建替换输入 E_unseen：P 从 j 收到的每条消息，
对每个可能的对象 B ≠ j，换成同一局里此前最近的一条收发双方都不是
P、j、B 的消息；来自 B 本人的证据保持真实。

``unprompted`` 标记发出时收信人还没有给发信人写过信的消息：这样
的消息不可能是发信人对收信人风格的适应，只用它们作输入（流
``unprompted``）可以排除伙伴向 P 靠拢造成的相关。``written`` 标记
发信人此前给收信人写过信；它与是否收到过收信人的消息一起构成关系
阶段 ``stage``。

``pair`` 的第 7P + j 行是 P 整局从 j 收到的消息，``elsewhere`` 的
第 7P + j 行是 j 整局发给 P 以外的人的消息，用于先验方差 V 和环境
相关 c_env。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

COUNTRIES = (
    "austria",
    "england",
    "france",
    "germany",
    "italy",
    "russia",
    "turkey",
)
SEARCH_LIMIT = 500


@dataclass
class Replay:
    game: np.ndarray  # (N,) 局号
    player: np.ndarray  # (N,) 发信人在 ``players`` 中的编号
    recipient: np.ndarray  # (N,) 收信人编号
    source: np.ndarray  # (N,) 收信人 B 在来源维上的位置
    period: np.ndarray  # (N,) 局 × 阶段的编号
    opening: np.ndarray  # (N,) 属于本局的第一个阶段（开局）
    cell: np.ndarray  # (N,) 发信人 × 阶段的编号
    rank: np.ndarray  # (N,) 这是发信人的第几条消息（从 0 起）
    reply: np.ndarray  # (N,) 直接回复 B
    last: np.ndarray  # (N,) 直接回复时 B 最近一条消息的行号，否则 −1
    unprompted: np.ndarray  # (N,) 收信人此前没有给发信人写过信
    written: np.ndarray  # (N,) 发信人此前给收信人写过信
    counts: np.ndarray  # (N, 7) 此前从各来源收到的消息条数
    players: pd.DataFrame  # 每个玩家：game_id、country
    gammas: tuple[float, ...]
    received: list[sp.csr_matrix]  # 每个 γ 一个 (7N, N)
    unseen: list[sp.csr_matrix] | None
    pair: sp.csr_matrix  # (7 × 玩家数, N)
    elsewhere: sp.csr_matrix  # (7 × 玩家数, N)
    _device_cache: dict = field(default_factory=dict, repr=False)

    @property
    def n(self) -> int:
        return len(self.player)

    @property
    def n_players(self) -> int:
        return len(self.players)

    @property
    def stage(self) -> np.ndarray:
        """(N,) 关系阶段 0–3：2 × 收到过收信人的消息 + ``written``。"""
        heard = self.counts[np.arange(self.n), self.source] > 0
        return 2 * heard + self.written

    def matrix(self, name: str, gamma_index: int, device, dtype):
        """稀疏矩阵转成指定设备上的 torch CSR，按需缓存。"""
        key = (name, gamma_index, str(device), dtype)
        if key not in self._device_cache:
            if name == "received":
                m = self.received[gamma_index]
            elif name == "unseen":
                m = self.unseen[gamma_index]
            else:
                m = getattr(self, name)
            m = m.tocsr()
            self._device_cache[key] = torch.sparse_csr_tensor(
                torch.as_tensor(m.indptr, dtype=torch.int64),
                torch.as_tensor(m.indices, dtype=torch.int64),
                torch.as_tensor(m.data, dtype=dtype),
                size=m.shape,
            ).to(device)
        return self._device_cache[key]


def _player_table(messages: pd.DataFrame) -> pd.DataFrame:
    pairs = pd.concat(
        [
            messages[["game_id", "speakers"]].set_axis(
                ["game_id", "country"], axis=1
            ),
            messages[["game_id", "receivers"]].set_axis(
                ["game_id", "country"], axis=1
            ),
        ]
    ).drop_duplicates()
    return pairs.sort_values(["game_id", "country"]).reset_index(drop=True)


def _ranges(lengths: np.ndarray) -> np.ndarray:
    """把 [0, n_1), [0, n_2), ... 首尾相接。"""
    starts = np.repeat(np.cumsum(lengths) - lengths, lengths)
    return np.arange(lengths.sum()) - starts


def _replacements(games, senders, recipients, sender_slot) -> np.ndarray:
    """(N, 7)：消息 i 对每个对象 B 的替换消息行号，找不到为 −1。"""
    n = len(games)
    out = np.full((n, 7), -1)
    for g in np.unique(games):
        rows = np.flatnonzero(games == g)
        for pos, i in enumerate(rows):
            for b, country in enumerate(COUNTRIES):
                if b == sender_slot[i]:
                    continue
                excluded = {senders[i], recipients[i], country}
                for step in range(pos - 1, max(-1, pos - SEARCH_LIMIT), -1):
                    j = rows[step]
                    if senders[j] not in excluded and (
                        recipients[j] not in excluded
                    ):
                        out[i, b] = j
                        break
    return out


def replay(
    messages: pd.DataFrame,
    gammas: tuple[float, ...] = (1.0,),
    unseen: bool = False,
) -> Replay:
    """消息表须按局和局内序号排好（``Processor().load()`` 的顺序）。"""
    n = len(messages)
    players = _player_table(messages)
    index = {
        key: i
        for i, key in enumerate(
            zip(players["game_id"], players["country"], strict=True)
        )
    }
    games = messages["game_id"].to_numpy()
    senders = messages["speakers"].to_numpy()
    recipients = messages["receivers"].to_numpy()
    slot = {c: i for i, c in enumerate(COUNTRIES)}
    sender_id = np.array([index[k] for k in zip(games, senders, strict=True)])
    recipient_id = np.array(
        [index[k] for k in zip(games, recipients, strict=True)]
    )
    sender_slot = np.array([slot[s] for s in senders])
    recipient_slot = np.array([slot[s] for s in recipients])
    phase = (messages["years"].astype(str) + messages["seasons"]).to_numpy()
    period = pd.factorize(pd.Series(games).astype(str) + "|" + phase)[0]
    cell = pd.factorize(pd.Series(sender_id).astype(str) + "|" + phase)[0]
    first = pd.Series(period).groupby(games).transform("first").to_numpy()

    # 每个观测 t：发信人此前收到的消息 i，以及 i 之后又收到的条数
    received_by = pd.Series(np.arange(n)).groupby(recipient_id).apply(np.array)
    obs_rows, msg_rows, ages = [], [], []
    rank = np.zeros(n, dtype=int)
    for p, sent in pd.Series(np.arange(n)).groupby(sender_id):
        sent = sent.to_numpy()
        rank[sent] = np.arange(len(sent))
        inbox = received_by.get(p, np.array([], dtype=int))
        m = np.searchsorted(inbox, sent)
        pos = _ranges(m)
        obs_rows.append(np.repeat(sent, m))
        msg_rows.append(inbox[pos])
        ages.append(np.repeat(m, m) - 1 - pos)
    t = np.concatenate(obs_rows)
    i = np.concatenate(msg_rows)
    age = np.concatenate(ages)
    rows = 7 * t + sender_slot[i]

    def build(columns, keep):
        return [
            sp.csr_matrix(
                (gamma ** age[keep], (rows[keep], columns[keep])),
                shape=(7 * n, n),
            )
            for gamma in gammas
        ]

    received = build(i, np.ones(len(i), dtype=bool))
    counts = np.asarray(received[0].sum(1)).reshape(n, 7)
    if gammas[0] != 1.0:
        ones = sp.csr_matrix((np.ones(len(i)), (rows, i)), shape=(7 * n, n))
        counts = np.asarray(ones.sum(1)).reshape(n, 7)

    replaced = None
    if unseen:
        table = _replacements(games, senders, recipients, sender_slot)
        own = sender_slot[i] == recipient_slot[t]
        columns = np.where(own, i, table[i, recipient_slot[t]])
        replaced = build(columns, columns >= 0)

    # 直接回复：P 最近收到的一条来自 B，且 P 在那之后还没有发过信
    reply = np.zeros(n, dtype=bool)
    last = np.full(n, -1)
    unprompted = np.zeros(n, dtype=bool)
    written = np.zeros(n, dtype=bool)
    last_in = np.full(len(players), -1)
    last_out = np.full(len(players), -1)
    pairs = set()
    for k in range(n):
        p, q = sender_id[k], recipient_id[k]
        j = last_in[p]
        if j >= 0 and sender_id[j] == q and j > last_out[p]:
            reply[k], last[k] = True, j
        unprompted[k] = (q, p) not in pairs
        written[k] = (p, q) in pairs
        pairs.add((p, q))
        last_out[p] = k
        last_in[q] = k

    pair = sp.csr_matrix(
        (np.ones(n), (7 * recipient_id + sender_slot, np.arange(n))),
        shape=(7 * len(players), n),
    )
    # j 发给 P 以外的人：同局其他每个玩家 P（不是 j，也不是收信人）
    by_game = players.groupby("game_id").indices
    e_rows, e_cols = [], []
    for k in range(n):
        for p in by_game[games[k]]:
            if p != sender_id[k] and p != recipient_id[k]:
                e_rows.append(7 * p + sender_slot[k])
                e_cols.append(k)
    elsewhere = sp.csr_matrix(
        (np.ones(len(e_rows)), (e_rows, e_cols)),
        shape=(7 * len(players), n),
    )

    return Replay(
        game=games,
        player=sender_id,
        recipient=recipient_id,
        source=recipient_slot,
        period=period,
        opening=period == first,
        cell=cell,
        rank=rank,
        reply=reply,
        last=last,
        unprompted=unprompted,
        written=written,
        counts=counts,
        players=players,
        gammas=tuple(gammas),
        received=received,
        unseen=replaced,
        pair=pair,
        elsewhere=elsewhere,
    )


def _precision(r: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.isfinite(r), 1 / r, torch.zeros_like(r))


def _apply(matrix, values: torch.Tensor) -> torch.Tensor:
    """稀疏矩阵 (7M, N) 乘以 (..., N, K)，得到 (..., M, 7, K)。"""
    lead, (n, k) = values.shape[:-2], values.shape[-2:]
    flat = values.reshape(-1, n, k).permute(1, 0, 2).reshape(n, -1)
    out = (matrix @ flat).reshape(-1, 7, flat.shape[1] // k, k)
    return out.permute(2, 0, 1, 3).reshape(*lead, -1, 7, k)


def evidence(
    rep: Replay,
    x: torch.Tensor,
    r: torch.Tensor,
    gamma_index: int = 0,
    stream: str = "received",
) -> tuple[torch.Tensor, torch.Tensor]:
    """每个观测的 (W, S)：W 为 (N, 7, K)，S 为 (..., N, 7, K)。

    ``stream`` 为 ``received``（实际收到的消息）、``unprompted``（只
    取 ``rep.unprompted`` 的消息）、``unseen``（替换输入）、``pair``
    或 ``elsewhere``（后两者按玩家而非观测，第一维是玩家数）。缺失
    的特征（r 为 NaN）不提供证据。
    """
    precision = _precision(r)
    if stream == "unprompted":
        keep = torch.as_tensor(rep.unprompted, device=x.device)
        precision = precision * keep[:, None]
        stream = "received"
    values = torch.where(precision > 0, x, torch.zeros_like(x)) * precision
    matrix = rep.matrix(stream, gamma_index, x.device, x.dtype)
    return _apply(matrix, precision), _apply(matrix, values)
