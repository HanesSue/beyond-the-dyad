"""每条消息发出之前，发信人 P 接触过哪些消息。

以 ``Processor().load()`` 的消息表为输入，把每一行看作一个目标：
P 是这条消息的发信人。

- **incoming**：同一局里别人发给 P 的消息；**outgoing**：P 自己
  发出的消息。
- 只含 ``absolute_message_index`` 严格小于目标的消息，目标本身和
  之后的消息都不在内。
- 不设固定的记忆窗口；需要时用 ``last`` 只取最近几条。
- 消息序号只表示先后，不等于阅读时间，也不代表明确的回复关系。

全语料结果由 ``tests/test_exposure.py`` 锁定。
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

View = Literal["incoming", "outgoing"]
_EMPTY = np.array([], dtype=np.intp)


class Exposure:
    """按行号返回历史消息。

    行号即消息表的位置，可直接用来取特征矩阵或向量矩阵的对应行。
    """

    def __init__(self, messages: pd.DataFrame) -> None:
        self.messages = messages
        self._game = messages["game_id"].to_numpy()
        self._index = messages["absolute_message_index"].to_numpy()
        self._sender = messages["speakers"].to_numpy()
        self._receiver = messages["receivers"].to_numpy()
        # (局, 玩家) → 该玩家收到／发出的消息行号，按局内顺序排列
        self._rows = {
            "incoming": messages.groupby(["game_id", "receivers"]).indices,
            "outgoing": messages.groupby(["game_id", "speakers"]).indices,
        }
        self._partner = {"incoming": self._sender, "outgoing": self._receiver}

    def history(
        self,
        target: int,
        view: View = "incoming",
        partner: str | None = None,
        last: int | None = None,
    ) -> np.ndarray:
        """目标消息之前，发信人收到或发出的消息行号。

        ``view`` 为 incoming 时取收到的消息，为 outgoing 时取发出的
        消息。``partner`` 只保留与某一位伙伴之间的消息；``last``
        只保留最近的若干条。
        """
        rows = self._rows[view].get(
            (self._game[target], self._sender[target]), _EMPTY
        )
        rows = rows[self._index[rows] < self._index[target]]
        if partner is not None:
            rows = rows[self._partner[view][rows] == partner]
        if last is not None:
            rows = rows[-last:]
        return rows

    def by_partner(
        self, target: int, view: View = "incoming"
    ) -> dict[str, np.ndarray]:
        """把 ``history`` 按伙伴分组。

        incoming 按发信人分组，outgoing 按收信人分组。
        """
        rows = self.history(target, view)
        partners = self._partner[view][rows]
        return {p: rows[partners == p] for p in sorted(set(partners))}


STRUCTURE_COLUMNS = (
    "n_sent_before",
    "n_sent_to_recipient_before",
    "n_from_recipient",
    "n_from_others",
    "n_other_sources",
    "distance_from_recipient",
    "distance_from_others",
    "latest_input_from_recipient",
    "direct_reply",
    "recipient_changed",
    "others_between",
)


def structure(messages: pd.DataFrame) -> pd.DataFrame:
    """每条消息 P → B 发出之前的经历结构，行与消息表一一对应。

    - ``n_sent_before``、``n_sent_to_recipient_before``：P 此前发出
      的消息数，及其中发给 B 的条数；
    - ``n_from_recipient``、``n_from_others``、``n_other_sources``：
      P 此前从 B、从其他伙伴收到的消息数，以及其他伙伴的人数；
    - ``distance_from_recipient``、``distance_from_others``：到最近
      一条来自 B、来自其他伙伴的收信的局内序号差，没有时为 NaN；
    - ``latest_input_from_recipient``：P 最近一条收信来自 B（没有
      收信时为缺失）；
    - ``direct_reply``：最近一条收信来自 B，且之后 P 还没发过消息；
    - ``recipient_changed``：P 的上一条消息发给了别人（第一条消息
      为缺失）；
    - ``others_between``：P 上一次写给 B 之后，从其他伙伴收到的
      消息数（第一次写给 B 时为缺失）。

    与 ``Exposure.history`` 的口径相同：只看局内序号更小的消息。
    """
    n = len(messages)
    out = {c: np.full(n, np.nan) for c in STRUCTURE_COLUMNS}
    games = messages["game_id"].to_numpy()
    index = messages["absolute_message_index"].to_numpy()
    senders = messages["speakers"].to_numpy()
    recipients = messages["receivers"].to_numpy()
    state: dict[tuple, dict] = {}

    def person(game, who) -> dict:
        key = (game, who)
        if key not in state:
            state[key] = {
                "received": {},  # 来源 → 条数
                "last_from": {},  # 来源 → 最近一条的局内序号
                "last_in": None,  # (局内序号, 来源)
                "n_in": 0,
                "sent": {},  # 收信人 → 条数
                "n_out": 0,
                "last_out": None,  # (局内序号, 收信人)
                "at_last_to": {},  # 收信人 → 上次写给他时的 (n_in, 来自他)
            }
        return state[key]

    for i in range(n):
        game, a = games[i], index[i]
        sender, recipient = senders[i], recipients[i]
        p = person(game, sender)
        from_b = p["received"].get(recipient, 0)
        others = {s: k for s, k in p["received"].items() if s != recipient}
        out["n_sent_before"][i] = p["n_out"]
        out["n_sent_to_recipient_before"][i] = p["sent"].get(recipient, 0)
        out["n_from_recipient"][i] = from_b
        out["n_from_others"][i] = sum(others.values())
        out["n_other_sources"][i] = len(others)
        if recipient in p["last_from"]:
            out["distance_from_recipient"][i] = a - p["last_from"][recipient]
        other_last = [t for s, t in p["last_from"].items() if s != recipient]
        if other_last:
            out["distance_from_others"][i] = a - max(other_last)
        if p["last_in"] is not None:
            last_index, last_source = p["last_in"]
            from_recipient = last_source == recipient
            out["latest_input_from_recipient"][i] = from_recipient
            replied = p["last_out"] is not None and p["last_out"][0] > (
                last_index
            )
            out["direct_reply"][i] = from_recipient and not replied
        else:
            out["direct_reply"][i] = False
        if p["last_out"] is not None:
            out["recipient_changed"][i] = p["last_out"][1] != recipient
        if recipient in p["at_last_to"]:
            n_in_then, from_b_then = p["at_last_to"][recipient]
            out["others_between"][i] = (p["n_in"] - from_b) - (
                n_in_then - from_b_then
            )

        p["n_out"] += 1
        p["sent"][recipient] = p["sent"].get(recipient, 0) + 1
        p["last_out"] = (a, recipient)
        p["at_last_to"][recipient] = (p["n_in"], from_b)
        q = person(game, recipient)
        q["received"][sender] = q["received"].get(sender, 0) + 1
        q["last_from"][sender] = a
        q["last_in"] = (a, sender)
        q["n_in"] += 1

    table = pd.DataFrame(out)
    for column in (
        "latest_input_from_recipient",
        "direct_reply",
        "recipient_changed",
    ):
        table[column] = table[column].astype("boolean")
    for column in (
        "n_sent_before",
        "n_sent_to_recipient_before",
        "n_from_recipient",
        "n_from_others",
        "n_other_sources",
    ):
        table[column] = table[column].astype(int)
    table["others_between"] = table["others_between"].astype("Int64")
    return table
