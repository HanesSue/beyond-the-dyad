"""Diplomacy 语料的读取。

数据来自 Peskov 等（2020）发布的原始 JSONL
（``datasets/diplomacy/{train,validation,test}.jsonl``）。原始文件的
一行是一局里一对玩家之间的全部消息，各字段是按位置对齐的平行数组。
``Processor.load()`` 把三个文件展开成一行一条消息的表，列名沿用原始
字段名，按 ``(game_id, absolute_message_index)`` 排序。语料的结构
由 ``tests/test_diplomacy.py`` 检验。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SPLITS = ("train", "validation", "test")

# 本文件位于 src/beyond_the_dyad/，数据在仓库根目录的
# datasets/diplomacy/
DATA_DIR = Path(__file__).resolve().parents[2] / "datasets" / "diplomacy"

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
    """

    def load(self) -> pd.DataFrame:
        records = []
        for split in SPLITS:
            path = DATA_DIR / f"{split}.jsonl"
            with path.open(encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    for i in range(len(row["messages"])):
                        record = {"game_id": row["game_id"]}
                        record.update({k: row[k][i] for k in ARRAY_FIELDS})
                        records.append(record)
        messages = pd.DataFrame.from_records(records)
        messages["receiver_labels"] = messages["receiver_labels"].replace(
            NO_ANNOTATION, pd.NA
        )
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
        return messages.sort_values(
            ["game_id", "absolute_message_index"], ignore_index=True
        )
