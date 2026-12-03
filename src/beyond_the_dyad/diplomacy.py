"""Diplomacy 语料的读取。

数据来自 Peskov 等（2020）发布的原始 JSONL
（``datasets/diplomacy/{train,validation,test}.jsonl``）。
原始文件的一行是一局里一对玩家（``players``）之间的全部消息，
其余字段是按位置对齐的平行数组。``Processor.load()`` 把这些数组
按位置展开成一行一条消息的表，列名沿用原始字段名，按
``(game_id, absolute_message_index)`` 排序，并做结构检查。

用法::

    from beyond_the_dyad.diplomacy import Processor

    messages = Processor().load()      # 三个文件，全部 12 局
    test = Processor().load("test")    # 只读 test.jsonl
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

# 原始发布中的三个文件
SPLITS = ("train", "validation", "test")

# 本文件位于 src/beyond_the_dyad/，数据在仓库根目录的
# datasets/diplomacy/
DEFAULT_DATA_DIR = (
    Path(__file__).resolve().parents[2] / "datasets" / "diplomacy"
)

# 原始 JSONL 中按位置对齐的数组字段，展开后每个字段成为一列
ARRAY_FIELDS = (
    "messages",
    "sender_labels",
    "receiver_labels",
    "speakers",
    "receivers",
    "absolute_message_index",
    "relative_message_index",
    "seasons",
    "years",
    "game_score",
    "game_score_delta",
)

COLUMNS = ("game_id", *ARRAY_FIELDS)

# receiver_labels 中表示接收者没有给出判断的取值
NO_ANNOTATION = "NOANNOTATION"


class Processor:
    """读取原始 Diplomacy JSONL，展开为消息表。

    每行一条消息，列与原始字段一一对应：

    - ``game_id``：游戏 ID。玩家身份是 ``(game_id, 国家)``。
    - ``messages``：消息原文。
    - ``sender_labels``：发送者自报真诚为 True，自报有欺骗意图
      为 False。
    - ``receiver_labels``：接收者认为真诚为 True，怀疑欺骗为
      False；原始值 ``"NOANNOTATION"`` 读成缺失（pd.NA），
      列类型为可空布尔。
    - ``speakers``、``receivers``：发信、收信的国家角色。
    - ``absolute_message_index``：局内全部消息的全局序号。
    - ``relative_message_index``：该消息在原始行（一对玩家的
      对话）内的序号。
    - ``seasons``、``years``：游戏阶段；``years`` 在原始文件中
      是数字字符串，读成整数。
    - ``game_score``：发信人当时的补给中心数；
      ``game_score_delta``：发信人与收信人之差。原始文件中两者
      有的是整数、有的是数字字符串，统一读成整数。

    原始行的 ``players`` 只用于检查：每条消息的收发人必须正好
    是这一对玩家。
    """

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = (
            Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        )

    def load(
        self, splits: str | Iterable[str] = SPLITS, validate: bool = True
    ) -> pd.DataFrame:
        """读取一个或多个原始文件，返回消息表。

        表按 ``(game_id, absolute_message_index)`` 排序。
        ``validate=True`` 时做结构检查，任何一项不通过都抛出
        ``ValueError``。
        """
        if isinstance(splits, str):
            splits = (splits,)
        splits = tuple(splits)
        unknown = sorted(set(splits) - set(SPLITS))
        if unknown:
            raise ValueError(f"未知的文件 {unknown}，可选 {list(SPLITS)}")

        records: list[dict] = []
        game_files: dict[int, str] = {}
        dialogues: set[tuple] = set()
        for split in splits:
            for row, where in self._read_rows(split):
                game_id = row["game_id"]
                if validate:
                    # 每局只出现在一个文件中；每对玩家在一局中只有一行
                    first_file = game_files.setdefault(game_id, split)
                    if first_file != split:
                        raise ValueError(
                            f"game {game_id} 同时出现在 {first_file} "
                            f"与 {split} 中"
                        )
                    dialogue = (game_id, frozenset(row["players"]))
                    if dialogue in dialogues:
                        raise ValueError(
                            f"{where}：这一对玩家在本局中已有一行"
                        )
                    dialogues.add(dialogue)
                    self._check_row(row, where)
                records.extend(self._expand_row(row, where))

        messages = pd.DataFrame.from_records(records, columns=list(COLUMNS))
        messages = messages.astype(
            {
                "game_id": "int64",
                "absolute_message_index": "int64",
                "relative_message_index": "int64",
                "years": "int64",
                "game_score": "int64",
                "game_score_delta": "int64",
                "sender_labels": "bool",
                "receiver_labels": "boolean",
            }
        )
        messages = messages.sort_values(
            ["game_id", "absolute_message_index"], ignore_index=True
        )

        if validate:
            self.validate(messages)
        return messages

    def _read_rows(self, split: str):
        """逐行读取一个原始文件，同时给出用于报错的位置描述。"""
        path = self.data_dir / f"{split}.jsonl"
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                where = (
                    f"{path.name} 第 {line_no} 行"
                    f"（game {row['game_id']}，{row['players']}）"
                )
                yield row, where

    @staticmethod
    def _check_row(row: dict, where: str) -> None:
        """检查一个原始行。

        平行数组等长，收发人是这一对玩家，行内序号连续且与全局
        顺序一致。
        """
        lengths = {field: len(row[field]) for field in ARRAY_FIELDS}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"{where}：平行数组长度不一致 {lengths}")

        players = set(row["players"])
        if len(players) != 2:
            raise ValueError(f"{where}：players 应为两名不同的玩家")
        for i, (speaker, receiver) in enumerate(
            zip(row["speakers"], row["receivers"], strict=True)
        ):
            if {speaker, receiver} != players:
                raise ValueError(
                    f"{where} 第 {i} 条：收发人 {speaker}→{receiver} "
                    "与 players 不符"
                )

        relative = row["relative_message_index"]
        if relative != list(range(len(relative))):
            raise ValueError(
                f"{where}：relative_message_index 不是从 0 连续编号"
            )
        absolute = row["absolute_message_index"]
        if any(a >= b for a, b in pairwise(absolute)):
            raise ValueError(
                f"{where}：行内 absolute_message_index 不是严格递增"
            )

    @staticmethod
    def _expand_row(row: dict, where: str) -> list[dict]:
        """把一个原始行按位置展开成多条消息记录，统一数值和标注类型。"""
        records = []
        for i in range(len(row["messages"])):
            record = {"game_id": row["game_id"]}
            record.update({field: row[field][i] for field in ARRAY_FIELDS})
            record["years"] = int(record["years"])
            record["game_score"] = int(record["game_score"])
            record["game_score_delta"] = int(record["game_score_delta"])
            record["sender_labels"] = _as_sender_label(
                record["sender_labels"], where, i
            )
            record["receiver_labels"] = _as_receiver_label(
                record["receiver_labels"], where, i
            )
            records.append(record)
        return records

    @staticmethod
    def validate(messages: pd.DataFrame) -> None:
        """检查展开后的消息表；不通过时抛出 ``ValueError``。

        ``(game_id, absolute_message_index)`` 唯一，且每局的
        ``absolute_message_index`` 从 0 连续编号。要求表已按
        ``(game_id, absolute_message_index)`` 排序。
        """
        key = ["game_id", "absolute_message_index"]
        duplicated = messages.duplicated(key, keep=False)
        if duplicated.any():
            raise ValueError(
                "(game_id, absolute_message_index) 有重复：\n"
                f"{messages.loc[duplicated, key].head()}"
            )

        indices = messages.groupby("game_id")["absolute_message_index"]
        for game_id, index in indices:
            if not np.array_equal(index.to_numpy(), np.arange(len(index))):
                raise ValueError(
                    f"game {game_id} 的 absolute_message_index "
                    "不是从 0 连续编号"
                )


def _as_sender_label(value, where: str, i: int) -> bool:
    if not isinstance(value, bool):
        raise ValueError(
            f"{where} 第 {i} 条：sender_labels 应为布尔值，实际为 {value!r}"
        )
    return value


def _as_receiver_label(value, where: str, i: int):
    if isinstance(value, bool):
        return value
    if value == NO_ANNOTATION:
        return pd.NA
    raise ValueError(
        f"{where} 第 {i} 条：receiver_labels 取值 {value!r} 无法识别"
    )


if __name__ == "__main__":
    # 直接运行本文件，检查三个原始文件的结构
    messages = Processor().load(validate=True)
    print(messages.info())
    print(messages.head())
