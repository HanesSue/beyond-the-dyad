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
        if (
            not isinstance(messages.index, pd.RangeIndex)
            or messages.index.start != 0
        ):
            raise ValueError(
                "消息表需要 0..N-1 的行号，"
                "请直接使用 Processor().load() 的结果"
            )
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
            if last <= 0:
                raise ValueError("last 必须是正整数")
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
