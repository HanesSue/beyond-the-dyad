"""学习者可见的收发事件流（docs/03 第 4 节）。

每名玩家只看到自己发出和收到的消息，事件按局内序号排列；收信和
发信都推进他的可见事件计数。对每条目标消息 k（P 写给 B），记录此前
的本人发送之和、全部收信，以及每对 (k, 此前收信 j) 之间的计数：j 之后
到 k 之前，P 又从 B 收到的有效坐标数和从其他来源收到的有效坐标数。
吸收类模型在 k 时的状态是这些计数的显式函数，对全部目标可以一次
算出，不需要逐事件循环。嵌入的有效性按行，计数只有一列。

收信的风格值按收信事件存放，与发信人自己的发送历史分开：只替换
P 收到的输入时，发信人自己的历史不变。
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np
import pandas as pd
import torch

BASELINE_SENDS = 20  # 个人基线 b 使用的最早发送数


@dataclass
class Streams:
    partners: tuple[str, ...]  # 编号 → 国家
    n_players: int
    # 目标 (K)
    target_row: torch.Tensor
    target_player: torch.Tensor
    target_game: torch.Tensor  # 0..局数−1
    target_partner: torch.Tensor  # 收信人编号
    target_phase: torch.Tensor
    target_events: torch.Tensor  # 此前的可见事件数，即在本人事件中的位置
    target_receipts: torch.Tensor  # 此前的收信数（含无效）
    target_same: torch.Tensor  # (K, Dm) 此前来自 B 的有效收信数
    target_other: torch.Tensor  # (K, Dm) 此前来自其他来源的有效收信数
    base_sum: torch.Tensor  # (K, D) 最早 20 条发送中此前部分的有效值之和
    base_count: torch.Tensor
    own_sum: torch.Tensor  # (K, D) 此前全部发送
    own_count: torch.Tensor
    # 收信 (R)
    receipt_row: torch.Tensor
    receipt_player: torch.Tensor
    receipt_partner: torch.Tensor  # 来源编号
    receipt_values: torch.Tensor  # (R, D)，无效处为 0
    receipt_valid: torch.Tensor  # (R, D) 0/1
    # 目标 × 此前收信 (M)，按 (目标, 收信) 排列
    pair_target: torch.Tensor
    pair_receipt: torch.Tensor
    pair_same: torch.Tensor  # 来源是该目标的收信人
    pair_age: torch.Tensor  # 目标与收信的可见事件间隔，至少为 1
    between_same: torch.Tensor  # (M, Dm) int16
    between_other: torch.Tensor  # (M, Dm) int16
    # 逐事件序列（M5、M6）
    player_receipts: torch.Tensor  # (P, 最多收信数)，−1 为空
    player_events: torch.Tensor  # (P, 最多事件数)：0 空、1 发信、2 收信
    player_event_receipt: torch.Tensor  # (P, 最多事件数)，非收信为 −1

    @property
    def n_partners(self) -> int:
        return len(self.partners)

    @property
    def n_targets(self) -> int:
        return len(self.target_row)

    def select(self, mask) -> Streams:
        """只保留 ``mask`` 选中的目标及其收信对。"""
        mask = torch.as_tensor(mask, device=self.target_row.device)
        keep = mask[self.pair_target]
        new = torch.cumsum(mask, 0) - 1
        changes = {
            f.name: getattr(self, f.name)[mask]
            for f in fields(self)
            if f.name.startswith(("target_", "base_", "own_"))
        }
        changes.update(
            {
                f.name: getattr(self, f.name)[keep]
                for f in fields(self)
                if f.name.startswith(("pair_", "between_"))
            }
        )
        changes["pair_target"] = new[self.pair_target[keep]]
        return replace(self, **changes)

    def with_receipts(self, values) -> Streams:
        """把收信的风格值换成 ``values``（R, D）。"""
        return replace(self, receipt_values=values)


def build(
    messages: pd.DataFrame,
    phase,
    values,
    valid,
    players: pd.DataFrame,
    target_rows,
    target_player,
    shared_mask: bool,
    device,
) -> Streams:
    """``players`` 有 game_id 与 owner 两列；目标的发信人必须是其玩家。

    ``shared_mask`` 为真时（嵌入）各维共用第一列的有效性。
    """
    game = messages["game_id"].to_numpy()
    sender = messages["speakers"].to_numpy()
    recipient = messages["receivers"].to_numpy()
    index = messages["absolute_message_index"].to_numpy()
    names = np.unique(np.r_[sender, recipient])
    code = {name: k for k, name in enumerate(names)}
    games = {g: k for k, g in enumerate(np.unique(game))}
    valid = np.asarray(valid, bool)
    x = np.where(valid, values, 0.0)
    v = valid.astype(float)
    counted = valid[:, :1] if shared_mask else valid
    target_rows = np.asarray(target_rows)
    target_player = np.asarray(target_player)
    by_game = messages.groupby("game_id", sort=True).indices

    targets, receipts, pairs = [], [], []
    seq_receipts, seq_events, seq_event_receipt = [], [], []
    offset = 0
    for p, (g, owner) in enumerate(
        zip(players["game_id"], players["owner"], strict=True)
    ):
        rows = by_game[g]
        sent = rows[sender[rows] == owner]
        got = rows[recipient[rows] == owner]
        mine = np.sort(target_rows[target_player == p])
        sources = np.array([code[s] for s in sender[got]], int)
        partners = np.array([code[r] for r in recipient[mine]], int)

        # 可见事件：发信与收信按局内序号合并
        events = np.r_[sent, got]
        kind = np.r_[np.ones(len(sent), int), np.full(len(got), 2)]
        order = np.argsort(index[events], kind="stable")
        events, kind = events[order], kind[order]
        position = np.empty(len(events), int)
        position[order] = np.arange(len(events))
        receipt_position = position[len(sent) :]
        event_receipt = np.full(len(events), -1)
        event_receipt[kind == 2] = offset + np.arange(len(got))

        n_before = np.searchsorted(index[got], index[mine])
        s_before = np.searchsorted(index[sent], index[mine])
        own = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x[sent], 0)])
        own_n = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(v[sent], 0)])
        first = np.minimum(s_before, BASELINE_SENDS)

        # 每个来源的有效收信累计数（含当前这条）
        by_source = (
            counted[got][:, None, :]
            * (sources[:, None] == np.arange(len(names))[None, :])[:, :, None]
        )
        cum_source = np.cumsum(by_source, 0)
        cum_all = np.cumsum(counted[got], 0)
        last = n_before - 1
        dm = counted.shape[1]
        same_total = np.where(
            (n_before > 0)[:, None],
            cum_source[np.maximum(last, 0), partners],
            0,
        )
        all_total = np.where(
            (n_before > 0)[:, None], cum_all[np.maximum(last, 0)], 0
        )
        targets.append(
            pd.DataFrame(
                {
                    "row": mine,
                    "player": p,
                    "game": games[g],
                    "partner": partners,
                    "phase": np.asarray(phase)[mine],
                    "events": n_before + s_before,
                    "receipts": n_before,
                }
            ).assign(
                same=list(same_total),
                other=list(all_total - same_total),
                base_sum=list(own[first]),
                base_count=list(own_n[first]),
                own_sum=list(own[s_before]),
                own_count=list(own_n[s_before]),
            )
        )
        receipts.append(
            pd.DataFrame({"row": got, "player": p, "partner": sources})
        )

        k = np.repeat(np.arange(len(mine)), n_before)
        j = np.arange(len(k)) - np.repeat(
            np.cumsum(n_before) - n_before, n_before
        )
        same_between = same_total[k] - cum_source[j, partners[k]]
        other_between = (all_total[k] - cum_all[j]) - same_between
        pairs.append(
            (
                k,
                offset + j,
                sources[j] == partners[k],
                n_before[k] + s_before[k] - receipt_position[j],
                same_between.reshape(-1, dm),
                other_between.reshape(-1, dm),
            )
        )
        seq_receipts.append(offset + np.arange(len(got)))
        seq_events.append(kind)
        seq_event_receipt.append(event_receipt)
        offset += len(got)

    target_offsets = np.cumsum([0] + [len(t) for t in targets])
    t = pd.concat(targets, ignore_index=True)
    r = pd.concat(receipts, ignore_index=True)
    pair_target = np.concatenate(
        [p[0] + target_offsets[i] for i, p in enumerate(pairs)]
    )

    def tensor(a, dtype=None):
        return torch.as_tensor(np.array(a), dtype=dtype, device=device)

    def padded(arrays, fill):
        out = np.full((len(arrays), max(map(len, arrays))), fill)
        for i, a in enumerate(arrays):
            out[i, : len(a)] = a
        return tensor(out)

    f64 = torch.float64
    return Streams(
        partners=tuple(names),
        n_players=len(players),
        target_row=tensor(t["row"]),
        target_player=tensor(t["player"]),
        target_game=tensor(t["game"]),
        target_partner=tensor(t["partner"]),
        target_phase=tensor(t["phase"], f64),
        target_events=tensor(t["events"], f64),
        target_receipts=tensor(t["receipts"]),
        target_same=tensor(np.stack(t["same"]), f64),
        target_other=tensor(np.stack(t["other"]), f64),
        base_sum=tensor(np.stack(t["base_sum"]), f64),
        base_count=tensor(np.stack(t["base_count"]), f64),
        own_sum=tensor(np.stack(t["own_sum"]), f64),
        own_count=tensor(np.stack(t["own_count"]), f64),
        receipt_row=tensor(r["row"]),
        receipt_player=tensor(r["player"]),
        receipt_partner=tensor(r["partner"]),
        receipt_values=tensor(x[r["row"]], f64),
        receipt_valid=tensor(v[r["row"]], f64),
        pair_target=tensor(pair_target),
        pair_receipt=tensor(np.concatenate([p[1] for p in pairs])),
        pair_same=tensor(np.concatenate([p[2] for p in pairs])),
        pair_age=tensor(np.concatenate([p[3] for p in pairs]), f64),
        between_same=tensor(
            np.concatenate([p[4] for p in pairs]), torch.int16
        ),
        between_other=tensor(
            np.concatenate([p[5] for p in pairs]), torch.int16
        ),
        player_receipts=padded(seq_receipts, -1),
        player_events=padded(seq_events, 0),
        player_event_receipt=padded(seq_event_receipt, -1),
    )
