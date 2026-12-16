"""两份语料的统一表示。

Diplomacy 和 Enron 都整理成同一张消息表，认知模型、观测和行为特征
只读这张表。每行一条私信，按世界和时间排序，列为：

- ``world``：独立回放的单位。Diplomacy 的一局是一个世界，Enron 整个
  公司是一个世界；
- ``sender``、``recipient``：世界内的人；
- ``time``：世界内的先后（Diplomacy 是局内序号，Enron 是 UTC 秒）；
- ``period``：吸收共同时间变化的时段（Diplomacy 是年份 × 季节，
  Enron 是 ISO 周）；
- ``context``：标准化特征时扣除的语境（Diplomacy 是阶段，1908 年
  之后合并；Enron 是月份）；
- ``thread``：话题（Enron 是去掉 Re/Fw 的主题，Diplomacy 为空）；
- ``text``、``masked``：原文与遮盖后的文本。

学习者是收到的消息完整可见的人：Diplomacy 的全部玩家，Enron 的邮箱
所有人。学习者发出的私信是观测，发给学习者的私信是输入。
``cluster`` 是重抽样和留出预测的单位：Diplomacy 是局，Enron 是邮箱
所有人。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import diplomacy, enron, masking

COLUMNS = (
    "world",
    "sender",
    "recipient",
    "time",
    "period",
    "context",
    "thread",
    "text",
    "masked",
)
DIPLOMACY_LAST_YEAR = 1908  # 之后的年份消息很少，标准化时与 1908 合并
ENRON_UNSEEN_WINDOW = 30 * 24 * 3600  # 未见消息替换的检索窗口：30 天
DIPLOMACY_UNSEEN_WINDOW = 500  # 局内序号
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


@dataclass(frozen=True)
class Corpus:
    name: str
    messages: pd.DataFrame  # COLUMNS，按 (world, time) 排序
    learners: frozenset  # {(world, person)}
    cluster: str  # "world" 或 "person"
    unseen_window: int  # 未见消息替换的检索窗口，单位同 time

    def persons(self) -> pd.DataFrame:
        """全部的人：world、person、learner、cluster，按前两列排序。"""
        m = self.messages
        frame = pd.concat(
            [
                m[["world", "sender"]].set_axis(["world", "person"], axis=1),
                m[["world", "recipient"]].set_axis(
                    ["world", "person"], axis=1
                ),
            ]
        ).drop_duplicates()
        frame = frame.sort_values(["world", "person"], ignore_index=True)
        frame["learner"] = [
            key in self.learners
            for key in zip(frame["world"], frame["person"], strict=True)
        ]
        key = frame["world"] if self.cluster == "world" else frame["person"]
        # 非学习者没有观测，不属于任何重抽样单位（−1）
        frame["cluster"] = pd.factorize(
            key.where(frame["learner"]), sort=True
        )[0]
        return frame


def load_diplomacy() -> Corpus:
    raw = diplomacy.Processor().load()
    phase = raw["years"].astype(str) + raw["seasons"]
    context = (
        raw["years"].clip(upper=DIPLOMACY_LAST_YEAR).astype(str)
        + raw["seasons"]
    )
    messages = pd.DataFrame(
        {
            "world": raw["game_id"].astype(str),
            "sender": raw["speakers"],
            "recipient": raw["receivers"],
            "time": raw["absolute_message_index"],
            "period": phase,
            "context": context,
            "thread": "",
            "text": raw["messages"],
            "masked": mask("diplomacy", raw["messages"]),
        }
    )
    learners = frozenset(
        zip(messages["world"], messages["sender"], strict=True)
    ) | frozenset(zip(messages["world"], messages["recipient"], strict=True))
    return Corpus(
        "diplomacy", messages, learners, "world", DIPLOMACY_UNSEEN_WINDOW
    )


def load_enron() -> Corpus:
    raw = enron.Processor().load()
    local = raw["time"].dt.tz_convert(None)
    iso = local.dt.isocalendar()
    messages = pd.DataFrame(
        {
            "world": "enron",
            "sender": raw["sender"],
            "recipient": raw["recipient"],
            "time": (raw["time"] - EPOCH) // pd.Timedelta(seconds=1),
            "period": iso["year"].astype(str)
            + "-W"
            + iso["week"].astype(str).str.zfill(2),
            "context": local.dt.strftime("%Y-%m"),
            "thread": raw["thread"],
            "text": raw["text"],
            "masked": mask("enron", raw["text"]),
        }
    )
    learners = frozenset(
        ("enron", p) for p in raw.loc[raw["custodian_sender"], "sender"]
    )
    return Corpus("enron", messages, learners, "person", ENRON_UNSEEN_WINDOW)


LOADERS = {"diplomacy": load_diplomacy, "enron": load_enron}


def load(name: str) -> Corpus:
    return LOADERS[name]()


MASKS = {
    "diplomacy": lambda texts: masking.mask_many(texts)[0],
    "enron": lambda texts: [enron.mask(t) for t in texts],
}


def mask(name: str, texts) -> list[str]:
    """按语料的规则遮盖内容：Diplomacy 用 ``masking``，Enron 用
    ``enron.mask``。"""
    return MASKS[name](texts)
