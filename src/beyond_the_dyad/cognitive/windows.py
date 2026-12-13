"""Diplomacy 的 W/R/T 窗口、主要来源和留出折（docs/03 第 4 节）。

玩家是 (game_id, 国家)，只看自己的收发，按局内序号排列。P 的预热 W
截止于第一条满足条件的发送：此前 P 已发至少 20 条、已收至少 20 条，
且至少两个来源各发来 5 条。截止点之前来信最多的来源是主要来源 A，
并列取国家名字典序最前的一个。从截止点起的 20 条发送是行为参照 R，
按交替位置分成两半；此后每 10 条连续发送构成一个目标块，块内按
收信人分成给 A 和给其他伙伴。不足一块的尾段是辅助目标，不进入
评分和行为统计。

整局留出有 12 折：测试一局，按局号顺延的下一局作验证，其余 10 局
拟合，再在验证局与拟合局合并的 11 局上重拟合。留未来按每局的消息
序号切分：前 60% 拟合，60–80% 验证，前 80% 重拟合，最后 20% 测试。
训练均值 μ 和尺度只取自拟合或重拟合一侧的全部消息。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WARMUP_SENDS = 20
WARMUP_RECEIPTS = 20
SOURCE_RECEIPTS = 5  # 至少两个来源各发来这么多条
REFERENCE = 20
BLOCK = 10
FIRST_YEAR = 1901
FUTURE_SPLIT = (0.6, 0.8)
SCHEMES = ("leave_game_out", "leave_future_out")


@dataclass(frozen=True)
class Windows:
    # game_id、owner、source、received（W 内收信数）、from_source、
    # tied（与 A 并列最多的来源数）、blocks
    players: pd.DataFrame
    reference: np.ndarray  # (玩家, 20) R 的消息行号，按发送顺序
    # row、player、block、primary（属于完整块）、to_source
    targets: pd.DataFrame


def windows(messages: pd.DataFrame) -> Windows:
    """``messages`` 是 ``diplomacy.Processor().load()`` 的消息表。"""
    index = messages["absolute_message_index"].to_numpy()
    sender = messages["speakers"].to_numpy()
    recipient = messages["receivers"].to_numpy()
    players, reference, targets = [], [], []
    for game, rows in messages.groupby("game_id", sort=True).indices.items():
        for owner in np.unique(np.r_[sender[rows], recipient[rows]]):
            sent = rows[sender[rows] == owner]
            got = rows[recipient[rows] == owner]
            sources = np.unique(sender[got])  # 字典序
            one_hot = sender[got][:, None] == sources[None, :]
            cumulative = np.vstack(
                [np.zeros(len(sources), int), np.cumsum(one_hot, axis=0)]
            )
            received = np.searchsorted(index[got], index[sent])
            counts = cumulative[received]
            ok = (
                (np.arange(len(sent)) >= WARMUP_SENDS)
                & (received >= WARMUP_RECEIPTS)
                & ((counts >= SOURCE_RECEIPTS).sum(axis=1) >= 2)
            )
            if not ok.any():
                continue
            start = int(np.argmax(ok))
            future = sent[start + REFERENCE :]
            if len(future) < BLOCK:
                continue
            count = counts[start]
            source = sources[np.argmax(count)]
            player = len(players)
            players.append(
                {
                    "game_id": game,
                    "owner": owner,
                    "source": source,
                    "received": int(count.sum()),
                    "from_source": int(count.max()),
                    "tied": int((count == count.max()).sum()),
                    "blocks": len(future) // BLOCK,
                }
            )
            reference.append(sent[start : start + REFERENCE])
            block = np.arange(len(future)) // BLOCK
            targets.append(
                pd.DataFrame(
                    {
                        "row": future,
                        "player": player,
                        "block": block,
                        "primary": block < len(future) // BLOCK,
                        "to_source": recipient[future] == source,
                    }
                )
            )
    return Windows(
        pd.DataFrame(players),
        np.array(reference),
        pd.concat(targets, ignore_index=True),
    )


def phase(messages: pd.DataFrame) -> np.ndarray:
    """公开阶段：游戏年份相对 1901 年的偏移。"""
    return messages["years"].to_numpy() - FIRST_YEAR


@dataclass(frozen=True)
class Fold:
    id: str
    fit_messages: np.ndarray  # (N,) 拟合阶段计算 μ 与尺度的消息
    refit_messages: np.ndarray  # (N,)
    fit: np.ndarray  # (目标,) 拟合用的主目标
    validation: np.ndarray
    refit: np.ndarray
    test: np.ndarray  # 全部测试目标，含尾段


def folds(messages: pd.DataFrame, win: Windows, scheme: str) -> list[Fold]:
    game = messages["game_id"].to_numpy()
    rows = win.targets["row"].to_numpy()
    primary = win.targets["primary"].to_numpy()
    if scheme == "leave_game_out":
        games = np.unique(game)
        result = []
        for k, test in enumerate(games):
            held = games[(k + 1) % len(games)]
            fit = (game != test) & (game != held)
            refit = game != test
            result.append(
                Fold(
                    f"game-{test:02d}",
                    fit,
                    refit,
                    primary & fit[rows],
                    primary & (game[rows] == held),
                    primary & refit[rows],
                    game[rows] == test,
                )
            )
        return result
    index = messages["absolute_message_index"].to_numpy()
    size = messages.groupby("game_id")["game_id"].transform("size").to_numpy()
    low, high = (np.floor(q * size) for q in FUTURE_SPLIT)
    fit, refit = index < low, index < high
    return [
        Fold(
            "future",
            fit,
            refit,
            primary & fit[rows],
            primary & ~fit[rows] & refit[rows],
            primary & refit[rows],
            ~refit[rows],
        )
    ]


def game_groups(messages, win: Windows, n_groups: int) -> list[Fold]:
    """把局按编号顺序分成 ``n_groups`` 组，每折测试一组，其余各局直接
    拟合（不设验证）。用于生成数据上的恢复检验。"""
    game = messages["game_id"].to_numpy()
    rows = win.targets["row"].to_numpy()
    primary = win.targets["primary"].to_numpy()
    result = []
    for k, test in enumerate(np.array_split(np.unique(game), n_groups)):
        held = np.isin(game, test)
        result.append(
            Fold(
                f"games-{k}",
                ~held,
                ~held,
                primary & ~held[rows],
                np.zeros(len(rows), bool),
                primary & ~held[rows],
                held[rows],
            )
        )
    return result


def moments(values, valid, rows) -> tuple[np.ndarray, np.ndarray]:
    """``rows`` 中各维有效值的均值与标准差。"""
    x = np.where(valid[rows], values[rows], np.nan)
    return np.nanmean(x, axis=0), np.nanstd(x, axis=0)
