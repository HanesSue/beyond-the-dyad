"""实验 A、B 的数据准备、流程与输入核对（docs/03 第 4 节）。

只用 forms20。``load`` 读入 Diplomacy 消息、W/R/T 窗口和本人发送
时间线；``experiment_a`` 在一种留出方式的各折上完成个人历史截断：
块首冻结的四种历史、等量窗口的配平、暂停反馈与自生成对照、配对
比较和 20 项的行为斜率；``experiment_b`` 完成社会输入的增量预测：
B0–B3 与 Bμ 的 λ 选择和测试、同局匹配来源、两条路线增益之差、
信号恢复和 7 个二元项的行为斜率。``audit`` 核对事件键、局内顺序、
特征行与二元维度的对应，把逐条 M1 与机制比较存档的预测对照，并做
直接切片抽查和篡改检查。

每个配对比较在共同目标和共同坐标上取左侧减右侧，局内按消息平均，
各局等权；正值表示右侧损失更小。μ 与训练尺度沿用机制比较的口径，
取自拟合或重拟合一侧的全部消息，于是 B0 与存档的逐条 M1 相同。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch

from .. import forms
from ..diplomacy import Processor
from . import evaluation as ev
from . import fitting, history, social, windows
from .mechanisms import EPS, KAPPA0

BINARY = (
    "exclamation_message",
    "emphatic_punctuation_message",
    "ellipsis_message",
    "terminal_period_message",
    "question_message",
    "laughter_message",
    "emoticon_message",
)


PERIOD = BINARY.index("terminal_period_message")


SCOPES = ("all", "to_source", "to_others")


METRICS_A = ("brier7", "brier6", "logloss7", "smae20")


METRICS_B = ("brier7", "brier6", "logloss7")


A_CONTRASTS = (
    # 左、右、掩码、子集；配对差为左减右，正值表示右侧损失更小
    ("earlier_balanced", "recent_balanced", "pairs", "all"),
    ("earlier_balanced", "recent_balanced", "pairs", "after_reference"),
    ("earlier_balanced", "recent_balanced", "pairs", "overlaps_reference"),
    ("earlier_balanced", "recent_balanced", "pairs", "same_audience"),
    ("earlier_balanced", "recent_balanced", "pairs", "same_year"),
    ("earlier_balanced", "recent_balanced", "complete", "all"),
    ("earlier", "recent", "valid", "all"),
    ("earlier", "recent", "valid", "after_reference"),
    ("recent", "full", "valid", "all"),
    ("fixed", "full", "valid", "all"),
    ("gap10", "gap0", "valid", "gap"),
    ("gap30", "gap0", "valid", "gap"),
    ("gap30", "gap10", "valid", "gap"),
)


B_CONTRASTS = (
    ("B0", "B1", "to_others"),
    ("B0", "B1", "to_source"),
    ("B0", "B1", "all"),
    ("Bmu", "B1", "to_others"),
    ("B0", "Bmu", "to_others"),
    ("B0", "B3", "to_others"),
    ("B1", "B3", "all"),
    ("B0", "B2", "to_source"),
)


MATCHED = (
    ("C_matched", "A_matched"),
    ("B0", "A_matched"),
    ("Bmu", "A_matched"),
    ("B0", "B1"),
)


N_GAMES = 12


@dataclass(frozen=True)
class Data:
    messages: pd.DataFrame
    win: windows.Windows
    tl: history.Timeline
    values: np.ndarray  # (N, 20)，无效为 NaN
    valid: np.ndarray
    weight: np.ndarray  # (N, 20) 合并用的机会数，无效为 0
    minimum: np.ndarray
    words: np.ndarray  # (N,) 作者文本的英文词数
    binary: np.ndarray  # (7,) 二元坐标在 20 项中的列号
    pre: history.Prefix
    game: np.ndarray  # (K,) 目标所在局的编号 0..11
    game_id: np.ndarray  # (K,)
    player: np.ndarray  # (K,)
    same: np.ndarray  # (K,) 写给 A
    message_id: np.ndarray  # (K,)


def load() -> Data:
    messages = Processor().load()
    win = windows.windows(messages)
    records = [forms.extract(t) for t in messages["messages"]]
    m = forms.matrix(records)
    valid = m.value_valid
    values = np.where(valid, m.values, np.nan)
    tl = history.timeline(messages, win)
    t = win.targets
    rows = t["row"].to_numpy()
    game_id = messages["game_id"].to_numpy()[rows]
    index = messages["absolute_message_index"].to_numpy()[rows]
    return Data(
        messages,
        win,
        tl,
        values,
        valid,
        np.where(valid, m.opportunities, 0).astype(float),
        np.array([f.minimum_opportunities for f in forms.FORMS]),
        np.array([r.word_count for r in records]),
        np.array([forms.FORM_IDS.index(a) for a in BINARY]),
        history.prefix(tl, values, valid),
        np.searchsorted(np.unique(game_id), game_id),
        game_id,
        t["player"].to_numpy(),
        t["to_source"].to_numpy(),
        np.array([f"g{g}-m{i}" for g, i in zip(game_id, index, strict=True)]),
    )


def context(s: Data, rows):
    ctx = fitting.training_context(
        s.values, s.valid, rows, np.zeros(20, bool), False, "cpu"
    )
    return ctx.mean.numpy(), ctx.scale.numpy()


def binary_prefix(s: Data) -> history.Prefix:
    b = s.binary
    return history.Prefix(s.pre.total[:, b], s.pre.count[:, b], s.pre.offset)


class Recorder:
    """配对比较的汇总行与逐局行。"""

    def __init__(self, seed):
        self.seed, self.rows, self.games = seed, [], []

    def add(self, labels, left, right, game, player):
        summary, by_game = history.contrast(
            left, right, game, player, self.seed
        )
        self.rows.append({**labels, **summary})
        self.games.append(by_game.assign(kind="contrast", **labels))


def version_scores(labels, losses, game) -> list[pd.DataFrame]:
    """各指标的逐局平均（局内按消息平均）。"""
    out = []
    for metric, value in losses.items():
        ok = np.isfinite(value)
        by_game = pd.Series(value[ok]).groupby(game[ok]).agg(["size", "mean"])
        out.append(
            by_game.reset_index()
            .rename(columns={"index": "game", "size": "messages"})
            .rename(columns={"mean": "value"})
            .assign(kind="version", metric=metric, **labels)
        )
    return out


def scope_masks(same) -> dict:
    return {"all": np.ones_like(same), "to_source": same, "to_others": ~same}


def experiment_a(s: Data, scheme, folds, seed, device, log) -> dict:
    tl, t = s.tl, s.win.targets
    rows = t["row"].to_numpy()
    n_blocks = len(tl.block_sent)
    fold_of = np.full(n_blocks, -1)
    partial = np.zeros(n_blocks, bool)
    for i, f in enumerate(folds):
        tested = f.test[tl.block_targets]
        fold_of[tested.all(1)] = i
        partial |= tested.any(1) & ~tested.all(1)
    use = np.flatnonzero(fold_of >= 0)
    d = s.values.shape[1]
    mean, scale = np.zeros((n_blocks, d)), np.ones((n_blocks, d))
    for i, f in enumerate(folds):
        mean[fold_of == i], scale[fold_of == i] = context(s, f.refit_messages)
    player = tl.block_player
    names = (*history.VERSIONS, *(f"gap{g}" for g in history.GAPS))
    block_pred, block_evidence, spans = {}, {}, {}
    for v in names:
        lo, hi = history.span(tl, v)
        spans[v] = (lo, hi)
        block_pred[v] = history.own(s.pre, player, lo, hi, mean)
        block_evidence[v] = history.evidence(s.pre, player, lo, hi)
    bal = history.balanced(tl, s.values, s.valid, mean)
    for v, p in (("earlier", bal.earlier), ("recent", bal.recent)):
        block_pred[f"{v}_balanced"] = p
        block_evidence[f"{v}_balanced"] = bal.pairs
        spans[f"{v}_balanced"] = spans[v]
    profile = history.windows_profile(tl, s.messages, s.win, s.words)
    since = tl.block_sent - tl.reference_end[player]
    profile = profile.assign(
        block=np.arange(n_blocks),
        player=player,
        game_id=s.win.players["game_id"].to_numpy()[player],
        sent=tl.block_sent,
        since_reference=since,
        fold=[folds[i].id if i >= 0 else "" for i in fold_of],
        partial=partial,
        gap=since >= max(history.GAPS),
        pairs_binary=bal.pairs[:, s.binary].mean(1),
        earlier_valid_binary=bal.earlier_valid[:, s.binary].mean(1),
        recent_valid_binary=bal.recent_valid[:, s.binary].mean(1),
        complete_binary=bal.complete[:, s.binary].all(1),
    )

    # 测试块的目标，按块展开
    k = tl.block_targets[use].ravel()

    def per_target(block_values):
        return np.repeat(block_values[use], history.BLOCK, axis=0)

    y = np.nan_to_num(s.values[rows[k]])
    valid = s.valid[rows[k]]
    masks = {
        "valid": valid,
        "pairs": valid & per_target(bal.pairs > 0),
        "complete": valid & per_target(bal.complete),
    }
    subsets = {
        "all": np.ones(len(k), bool),
        "after_reference": per_target(profile["after_reference"].to_numpy()),
        "overlaps_reference": ~per_target(
            profile["after_reference"].to_numpy()
        ),
        "same_audience": per_target(profile["same_audience"].to_numpy()),
        "same_year": per_target(profile["same_year"].to_numpy()),
        "gap": per_target(profile["gap"].to_numpy()),
    }
    scale_k = per_target(scale)
    game, gplayer, same = s.game_id[k], s.player[k], s.same[k]
    b = s.binary
    axes_b = list(BINARY)

    cache = {}

    def losses(version, mask):
        if (version, mask) not in cache:
            p, m = per_target(block_pred[version]), masks[mask]
            out = history.binary_losses(
                p[:, b], y[:, b], m[:, b], axes_b, PERIOD
            )
            out["smae20"] = history.scaled_error(p, y, m, scale_k)
            cache[version, mask] = out
        return cache[version, mask]

    # 自生成对照：间隔与块内的发送换成抽样
    gap_blocks = use[profile["gap"].to_numpy()[use]]
    in_gap = subsets["gap"]
    replay_rows = []
    pre_b = binary_prefix(s)
    for g in history.GAPS:
        probs = history.self_generated(
            tl,
            pre_b,
            s.valid[:, b],
            mean[gap_blocks][:, b],
            gap_blocks,
            g,
            history.REPLAY_DRAWS,
            seed + 3 + g,
            device,
        )
        n_draws = probs.shape[0]
        probs = probs.reshape(n_draws, -1, len(b))
        yy = torch.as_tensor(y[in_gap][:, b], device=device)
        mm = torch.as_tensor(valid[in_gap][:, b], device=device).double()
        per_draw = ((probs - yy) ** 2 * mm).sum(-1) / mm.sum(-1)
        mean_p = probs.mean(0).cpu().numpy()
        frozen = per_target(block_pred[f"gap{g}"])[in_gap][:, b]
        # 抽样写回的平均预测应等于冻结值（忽略裁剪时为鞅）
        deviation = mean_p - frozen
        per_block = deviation.reshape(len(gap_blocks), -1).mean(1)
        draw_game = np.stack(
            [
                pd.Series(row).groupby(game[in_gap]).mean().mean()
                for row in per_draw.cpu().numpy()
            ]
        )
        for name, value in (
            (
                f"replay{g}",
                history.binary_losses(
                    mean_p,
                    y[in_gap][:, b],
                    valid[in_gap][:, b],
                    axes_b,
                    PERIOD,
                )["brier7"],
            ),
            (f"replay{g}_draws", per_draw.mean(0).cpu().numpy()),
        ):
            full = np.full(len(k), np.nan)
            full[in_gap] = value
            cache[name, "valid"] = {"brier7": full}
        replay_rows.append(
            {
                "scheme": scheme,
                "gap": g,
                "blocks": len(gap_blocks),
                "draws": n_draws,
                "draw_brier7_mean": draw_game.mean(),
                "draw_brier7_mc_error": draw_game.std(ddof=1)
                / np.sqrt(n_draws),
                "mean_minus_frozen": float(deviation.mean()),
                "mean_minus_frozen_se": float(
                    per_block.std(ddof=1) / np.sqrt(len(per_block))
                ),
                "max_abs_mean_minus_frozen": float(np.abs(deviation).max()),
            }
        )
        del probs, per_draw
    log(f"{scheme} A: 自生成对照完成，{len(gap_blocks)} 块")

    rec = Recorder(seed + 2)
    scope = scope_masks(same)
    contrasts = [
        (left, right, mask, subset, METRICS_A)
        for left, right, mask, subset in A_CONTRASTS
    ] + [
        (f"replay{g}{suffix}", f"gap{g}", "valid", "gap", ("brier7",))
        for g in history.GAPS
        for suffix in ("", "_draws")
    ]
    for left, right, mask, subset, metrics in contrasts:
        lo, hi = losses(left, mask), losses(right, mask)
        for sc, keep in scope.items():
            rows_ok = keep & subsets[subset]
            for metric in metrics:
                rec.add(
                    {
                        "scheme": scheme,
                        "experiment": "A",
                        "left": left,
                        "right": right,
                        "mask": mask,
                        "subset": subset,
                        "scope": sc,
                        "metric": metric,
                    },
                    np.where(rows_ok, lo[metric], np.nan),
                    np.where(rows_ok, hi[metric], np.nan),
                    game,
                    gplayer,
                )
    scores = []
    for version in block_pred:
        mask = "pairs" if version.endswith("_balanced") else "valid"
        subset = subsets["gap"] if version.startswith("gap") else True
        out = losses(version, mask)
        for sc, keep in scope.items():
            part = {
                m: np.where(keep & subset, v, np.nan) for m, v in out.items()
            }
            scores += version_scores(
                {
                    "scheme": scheme,
                    "experiment": "A",
                    "version": version,
                    "mask": mask,
                    "scope": sc,
                },
                part,
                game,
            )

    # 行为斜率：20 项，真人与模型用同一批完整测试块
    beh = ev.behavior(s.messages, s.win, s.values, s.weight, s.minimum)
    real = s.values[rows]
    behavior = []
    for subset, versions in (
        ("all", ("earlier", "recent", "full", "fixed")),
        ("gap", ("earlier", "gap0", "gap10", "gap30")),
    ):
        blocks = np.zeros(n_blocks, bool)
        blocks[use] = True
        if subset == "gap":
            blocks &= profile["gap"].to_numpy()
        behavior += slopes_table(
            beh,
            real,
            blocks,
            versions,
            "earlier",
            {v: expand(block_pred[v], tl, use, len(t)) for v in versions},
            {"scheme": scheme, "experiment": "A", "subset": subset},
            list(forms.FORM_IDS),
        )

    predictions = []
    for version in block_pred:
        lo, hi = spans[version]
        p = per_target(block_pred[version])
        ev_k = per_target(block_evidence[version])
        cut_lo, cut_hi = (
            per_target(lo[:, None])[:, 0],
            per_target(hi[:, None])[:, 0],
        )
        keep = (
            subsets["gap"]
            if version.startswith("gap")
            else np.ones(len(k), bool)
        )
        for j, axis in enumerate(forms.FORM_IDS):
            predictions.append(
                pd.DataFrame(
                    {
                        "scheme": scheme,
                        "fold": profile["fold"].to_numpy()[tl.target_block[k]],
                        "game_id": game,
                        "message_id": s.message_id[k],
                        "block": tl.target_block[k],
                        "to_source": same,
                        "axis": axis,
                        "version": version,
                        "prediction": p[:, j],
                        "truth": np.where(valid[:, j], y[:, j], np.nan),
                        "valid": valid[:, j],
                        "history_from": cut_lo + 1,
                        "history_to": cut_hi,
                        "evidence": ev_k[:, j],
                    }
                )[keep]
            )
    log(f"{scheme} A: 完成，{len(use)} 块，{len(k)} 条目标")
    checks = {
        "windows_disjoint": bool(
            np.all(spans["earlier"][1] <= spans["recent"][0])
        ),
        "fixed_equals_full_on_first_blocks": float(
            np.abs(
                block_pred["fixed"][first_blocks(tl)]
                - block_pred["full"][first_blocks(tl)]
            ).max()
        ),
        "gap0_equals_full": float(
            np.abs(block_pred["gap0"] - block_pred["full"]).max()
        ),
        "blocks_tested": len(use),
        "blocks_partially_tested": int(partial.sum()),
        "blocks_gap_subset": len(gap_blocks),
        "messages": len(k),
    }
    return {
        "contrasts": rec.rows,
        "games": rec.games + scores,
        "behavior": behavior,
        "blocks": profile,
        "replay": replay_rows,
        "predictions": predictions,
        "checks": checks,
    }


def first_blocks(tl) -> np.ndarray:
    first = np.r_[True, tl.block_player[1:] != tl.block_player[:-1]]
    return np.flatnonzero(first)


def expand(block_values, tl, use, n_targets) -> np.ndarray:
    out = np.full((n_targets, block_values.shape[1]), np.nan)
    out[tl.block_targets[use].ravel()] = np.repeat(
        block_values[use], history.BLOCK, axis=0
    )
    return out


def slopes_table(beh, real, blocks, versions, base, predictions, labels, axes):
    human = ev.slopes(beh, real, blocks)[0]
    n = ev.counts(beh, real, blocks)
    y = ev.block_styles(beh, real)[0]
    used = np.isfinite(y) & np.isfinite(beh.x)[None] & blocks[None, :, None]
    beta = {v: ev.slopes(beh, predictions[v], blocks)[0] for v in versions}
    rows = []
    for c, scope in enumerate(ev.SCOPES):
        for j, axis in enumerate(axes):
            u = used[c, :, j]
            for v in versions:
                err = abs(beta[v][c, j] - human[c, j])
                rows.append(
                    {
                        **labels,
                        "scope": scope,
                        "axis": axis,
                        "version": v,
                        "base": base,
                        "human": human[c, j],
                        "model": beta[v][c, j],
                        "error": err,
                        "gain": abs(beta[base][c, j] - human[c, j]) - err,
                        "blocks": int(n[c, j]),
                        "players": len(np.unique(beh.player[u])),
                        "games": len(np.unique(beh.game[u])),
                    }
                )
    return rows


def experiment_b(s: Data, scheme, folds, seed, device, log) -> dict:
    t = s.win.targets
    rows = t["row"].to_numpy()
    k_all = len(t)
    b = s.binary
    values_b, valid_b = s.values[:, b], s.valid[:, b]
    y = np.nan_to_num(values_b[rows])
    mask = valid_b[rows]
    scorable = t["primary"].to_numpy() & mask.any(1)
    pre_b = binary_prefix(s)
    inp = social.inputs(s.messages, s.win, s.tl, pre_b, values_b, valid_b)

    def rates(selected, mu):
        idx = np.flatnonzero(selected & scorable)
        return social.rates(inp, idx, mu, s.same, y, mask, s.game, device)

    preds = {v: np.full((k_all, len(b)), np.nan) for v in social.VERSIONS}
    mu_t = np.full((k_all, len(b)), np.nan)
    lam_t = np.full(k_all, np.nan)
    fold_t = np.full(k_all, "", object)
    fits, lambdas, not_estimable = [], [], 0
    signal = []
    tested = np.zeros(k_all, bool)  # 可评分的测试目标
    in_test = np.zeros(k_all, bool)
    for i, f in enumerate(folds):
        fit_mu = context(s, f.fit_messages)[0][b]
        refit_mu = context(s, f.refit_messages)[0][b]
        r_fit, r_refit = rates(f.fit, fit_mu), rates(f.refit, refit_mu)
        for r in (r_fit, r_refit):
            not_estimable += int(not (r.same[:, None] & r.gate).any())
            not_estimable += int(not (~r.same[:, None] & r.gate).any())
        sel = social.select(
            r_fit, rates(f.validation, fit_mu), r_refit, N_GAMES
        )
        test = np.flatnonzero(f.test & scorable)
        r_test = rates(f.test, refit_mu)
        for v, p in social.predict(r_test, sel.lambdas).items():
            preds[v][test] = p
        mu_t[test], lam_t[test], fold_t[test] = (
            refit_mu,
            sel.lambdas["B1"][0],
            f.id,
        )
        tested[test] = True
        in_test |= f.test
        edge = (social.LAMBDAS[0], social.LAMBDAS[-1])
        at_edge = sel.rows["lambda_same"].isin(edge) | sel.rows[
            "lambda_cross"
        ].isin(edge)
        fits.append(
            sel.rows.assign(
                scheme=scheme,
                fold=f.id,
                boundary=sel.rows["chosen"] & at_edge,
            )
        )
        lambdas.append(
            {"scheme": scheme, "fold": f.id}
            | {
                f"{v}_{route}": sel.lambdas[v][n]
                for v in social.VERSIONS[1:]
                for n, route in enumerate(("same", "cross"))
            }
        )
        others = ~r_test.same
        for n_true, lam_true in enumerate(social.SIGNAL):
            chosen, delta, present = social.recovery(
                r_refit,
                social.subset(r_test, others),
                lam_true,
                social.SIGNAL_REPS,
                seed + 1000 * (n_true + 1) + i,
                N_GAMES,
            )
            signal.append(
                pd.DataFrame(
                    {
                        "scheme": scheme,
                        "fold": f.id,
                        "lambda_true": lam_true,
                        "rep": np.arange(len(chosen)),
                        "lambda_chosen": chosen,
                        "delta": np.nanmean(delta, 1),
                        "games": len(present),
                    }
                )
            )
        log(f"{scheme} B: {f.id} λ_B1 = {sel.lambdas['B1'][0]}")

    game, player, same = s.game_id, s.player, s.same
    loss = {
        v: history.binary_losses(
            np.where(tested[:, None], preds[v], 0.5),
            y,
            mask & tested[:, None],
            list(BINARY),
            PERIOD,
        )
        for v in social.VERSIONS
    }
    rec = Recorder(seed + 2)
    scope = scope_masks(same)
    for left, right, sc in B_CONTRASTS:
        for metric in METRICS_B:
            rec.add(
                {
                    "scheme": scheme,
                    "experiment": "B",
                    "left": left,
                    "right": right,
                    "subset": "all",
                    "scope": sc,
                    "metric": metric,
                },
                np.where(scope[sc] & tested, loss[left][metric], np.nan),
                np.where(scope[sc] & tested, loss[right][metric], np.nan),
                game,
                player,
            )
    scores = []
    for v in social.VERSIONS:
        for sc, keep in scope.items():
            part = {
                m: np.where(keep & tested, x, np.nan)
                for m, x in loss[v].items()
            }
            scores += version_scores(
                {
                    "scheme": scheme,
                    "experiment": "B",
                    "version": v,
                    "scope": sc,
                },
                part,
                game,
            )

    # 同局匹配来源
    tl = s.tl
    recipient = s.messages["receivers"].to_numpy()[rows]
    k_m = np.flatnonzero(tested & ~same & (tl.target_block >= 0))
    targets = pd.DataFrame(
        {
            "target": k_m,
            "block": tl.target_block[k_m],
            "recipient": recipient[k_m],
        }
    )
    matching = social.match(
        s.messages,
        s.win,
        tl,
        s.words,
        targets[["block", "recipient"]].drop_duplicates(),
        seed + 1,
    )
    fixed = {
        "mu": mu_t,
        "lambda": lam_t,
        "B0": preds["B0"],
        "B1": preds["B1"],
        "Bmu": preds["Bmu"],
    }
    pairs = social.matched_losses(
        s.messages, s.win, matching, targets, values_b, valid_b, fixed
    )
    columns = ["A_matched", "C_matched", "B0", "B1", "Bmu"]
    per = social.per_target(pairs, columns)
    matched = {c: np.full(k_all, np.nan) for c in [*columns, "support_rate"]}
    for c in matched:
        matched[c][per.index.to_numpy()] = per[c].to_numpy()
    for left, right in MATCHED:
        rec.add(
            {
                "scheme": scheme,
                "experiment": "B",
                "left": left,
                "right": right,
                "subset": "matched",
                "scope": "to_others",
                "metric": "brier7",
            },
            matched[left],
            matched[right],
            game,
            player,
        )
    used = pairs[pairs["weight"] > 0]
    groups = matching.groups
    g_ids = s.win.players["game_id"].to_numpy()
    coverage = {
        "scheme": scheme,
        "targets": len(k_m),
        "targets_with_candidates": int(
            targets.merge(
                groups[groups["matched"] > 0], on=["block", "recipient"]
            ).shape[0]
        ),
        "targets_with_support": int(np.isfinite(matched["A_matched"]).sum()),
        "groups": len(groups),
        "groups_without_candidate": int((groups["matched"] == 0).sum()),
        "independent_candidates": int(
            used.merge(
                matching.candidates[
                    ["block", "recipient", "candidate", "player"]
                ],
                on=["block", "recipient", "candidate"],
            )
            .assign(game_id=lambda x: g_ids[x["player"]])[
                ["game_id", "candidate"]
            ]
            .drop_duplicates()
            .shape[0]
        ),
        "games_with_support": int(
            len(np.unique(game[np.isfinite(matched["A_matched"])]))
        ),
        "mean_support_rate": float(np.nanmean(matched["support_rate"][k_m])),
        **{
            f"{c}_{stage}": float(groups[f"{c}_{stage}"].mean())
            for c in social.PARTS
            for stage in ("eligible", "matched")
        },
    }

    # 写给 A 与写给其他伙伴的增益之差
    relation = []
    for v in ("B1", "B3"):
        gain = loss["B0"]["brier7"] - loss[v]["brier7"]
        frame = pd.DataFrame({"game": game, "same": same, "gain": gain})[
            tested
        ]
        by = frame.groupby(["game", "same"])["gain"].mean().unstack()
        by = by.dropna()
        diff = (by[True] - by[False]).to_numpy()
        relation.append(
            {
                "scheme": scheme,
                "version": v,
                **history.summarize(diff, seed + 2),
                "gain_to_source": by[True].mean(),
                "gain_to_others": by[False].mean(),
            }
        )

    # 行为斜率：7 个二元项，完整测试块
    beh = ev.behavior(s.messages, s.win, s.values, s.weight, s.minimum)
    beh = replace(
        beh,
        weight=beh.weight[:, b],
        x=beh.x[:, b],
        reference=beh.reference[:, b],
        minimum=beh.minimum[b],
    )
    blocks = in_test[tl.block_targets].all(1)
    behavior = slopes_table(
        beh,
        values_b[rows],
        blocks,
        social.VERSIONS,
        "B0",
        {
            v: np.where(tested[:, None], preds[v], np.nan)
            for v in social.VERSIONS
        },
        {"scheme": scheme, "experiment": "B", "subset": "all"},
        list(BINARY),
    )

    k = np.flatnonzero(tested)
    predictions = [
        pd.DataFrame(
            {
                "scheme": scheme,
                "fold": fold_t[k],
                "game_id": game[k],
                "message_id": s.message_id[k],
                "block": tl.target_block[k],
                "to_source": same[k],
                "axis": axis,
                "version": v,
                "prediction": preds[v][k, j],
                "truth": np.where(mask[k, j], y[k, j], np.nan),
                "valid": mask[k, j],
                "own_sent": tl.target_sent[k],
                "own_evidence": inp.own_count[k, j],
                "source_evidence": inp.source_count[k, j],
            }
        )
        for v in social.VERSIONS
        for j, axis in enumerate(BINARY)
    ]
    no_source = tested[:, None] & (inp.source_count == 0)
    checks = {
        "b2_equals_b0_to_others": float(
            np.nanmax(np.abs(preds["B2"] - preds["B0"])[tested & ~same])
        ),
        "coordinates_without_source": int(no_source.sum()),
        "b2_b3_same_lambda": bool(
            all(r["B2_same"] == r["B3_same"] for r in lambdas)
        ),
        "routes_not_estimable": not_estimable,
        "matched_candidate_is_not_p_a_or_b": bool(
            (
                (
                    matching.candidates["candidate"]
                    != matching.candidates["source"]
                )
                & (
                    matching.candidates["candidate"]
                    != matching.candidates["recipient"]
                )
                & (
                    matching.candidates["candidate"].to_numpy()
                    != s.win.players["owner"].to_numpy()[
                        matching.candidates["player"].to_numpy()
                    ]
                )
            ).all()
        ),
        "messages": int(tested.sum()),
    }
    log(
        f"{scheme} B: 完成，{int(tested.sum())} 条目标，"
        f"匹配 {len(k_m)} 条非 A 目标"
    )
    return {
        "contrasts": rec.rows,
        "games": rec.games + scores,
        "behavior": behavior,
        "fits": fits,
        "lambdas": lambdas,
        "matching": pairs.merge(
            matching.candidates,
            on=["block", "recipient", "candidate", "weight"],
        ).assign(scheme=scheme),
        "matching_groups": matching.groups.assign(scheme=scheme),
        "coverage": coverage,
        "relation": relation,
        "signal": signal,
        "predictions": predictions,
        "checks": checks,
        "b0": preds["B0"],
        "tested": tested,
    }


def audit(s: Data, stored: dict, stored_scores) -> dict:
    """输入核对、逐条 M1 与存档预测的对照、直接切片抽查和篡改检查。"""
    messages, t = s.messages, s.win.targets
    rows = t["row"].to_numpy()
    index = messages["absolute_message_index"].to_numpy()
    game = messages["game_id"].to_numpy()
    sender = messages["speakers"].to_numpy()
    owner = s.win.players["owner"].to_numpy()
    b = s.binary
    by_game = messages.groupby("game_id", sort=True).indices
    checks = {
        "event_key_unique": not messages.duplicated(
            ["game_id", "absolute_message_index"]
        ).any(),
        "events_sorted_within_game": all(
            np.all(np.diff(index[r]) > 0) for r in by_game.values()
        ),
        "feature_rows_match_messages": len(s.values) == len(messages),
        "binary_axes_by_name": all(
            forms.FORMS[j].unit == "message" for j in s.binary
        ),
        "binary_values_are_0_or_1": bool(
            np.isin(s.values[:, b][s.valid[:, b]], (0.0, 1.0)).all()
        ),
        "no_self_messages": bool(
            (messages["speakers"] != messages["receivers"]).all()
        ),
        "targets_sent_by_their_player": bool(
            (sender[rows] == owner[s.player]).all()
            & (
                game[rows] == s.win.players["game_id"].to_numpy()[s.player]
            ).all()
        ),
    }
    mask_b = s.valid[rows][:, b]
    y_b = np.nan_to_num(s.values[rows][:, b])
    scorable = t["primary"].to_numpy() & mask_b.any(1)
    design = {
        "players": len(s.win.players),
        "games": int(s.win.players["game_id"].nunique()),
        "blocks": len(s.tl.block_sent),
        "primary_to_source": int((t["primary"] & s.same).sum()),
        "primary_to_others": int((t["primary"] & ~s.same).sum()),
        "scorable_to_source": int((scorable & s.same).sum()),
        "scorable_to_others": int((scorable & ~s.same).sum()),
        "tail": int((~t["primary"]).sum()),
    }
    m1 = {}
    for scheme in windows.SCHEMES:
        folds = windows.folds(messages, s.win, scheme)
        ours = np.full(stored[scheme].shape, np.nan)
        for f in folds:
            k = np.flatnonzero(f.test)
            mean = context(s, f.refit_messages)[0]
            ours[k] = history.own(
                s.pre, s.player[k], 0, s.tl.target_sent[k], mean
            )
        tested = np.isfinite(stored[scheme]).all(1)
        brier = history.binary_losses(
            np.where(tested[:, None], ours[:, b], 0.5),
            y_b,
            mask_b,
            list(BINARY),
            PERIOD,
        )["brier7"]
        keep = tested & scorable
        by = pd.Series(brier[keep]).groupby(s.game_id[keep]).mean()
        row = stored_scores[
            (stored_scores["scheme"] == scheme)
            & (stored_scores["model"] == "M1")
            & (stored_scores["scope"] == "all")
        ].iloc[0]
        blocks_tested = np.zeros(len(s.tl.block_sent), bool)
        partial = np.zeros_like(blocks_tested)
        for f in folds:
            hit = f.test[s.tl.block_targets]
            blocks_tested |= hit.all(1)
            partial |= hit.any(1) & ~hit.all(1)
        m1[scheme] = {
            "targets": int(tested.sum()),
            "max_abs_difference": float(
                np.abs(ours - stored[scheme])[tested].max()
            ),
            "brier7": by.mean(),
            "stored_brier7": float(row["brier7"]),
            "scored_messages": int(keep.sum()),
            "stored_messages": int(row["messages"]),
            "complete_test_blocks": int(blocks_tested.sum()),
            "partial_test_blocks": int(partial.sum()),
        }

    # 直接切片：每名玩家的首条、末条和换收件人的目标
    recipient = messages["receivers"].to_numpy()[rows]
    folds = windows.folds(messages, s.win, "leave_game_out")
    fold_mean = {f.id: context(s, f.refit_messages)[0] for f in folds}
    fold_of = np.empty(len(t), object)
    for f in folds:
        fold_of[f.test] = f.id
    sample = []
    for p in range(len(s.win.players)):
        k = np.flatnonzero(s.player == p)
        change = k[1:][recipient[k[1:]] != recipient[k[:-1]]]
        sample += [k[0], k[-1], *change[:3]]
    worst = 0.0
    for k in sample:
        sel = (game == s.game_id[k]) & (sender == owner[s.player[k]])
        sel &= index < index[rows[k]]
        v = s.valid[sel]
        total = np.where(v, s.values[sel], 0.0).sum(0)
        direct = np.clip(
            (KAPPA0 * fold_mean[fold_of[k]] + total) / (KAPPA0 + v.sum(0)),
            EPS,
            1 - EPS,
        )
        ours = history.own(
            s.pre, s.player[k], 0, s.tl.target_sent[k], fold_mean[fold_of[k]]
        )
        worst = max(worst, float(np.abs(direct - ours).max()))
    checks["direct_slices"] = {
        "targets": len(sample),
        "max_abs_difference": worst,
    }
    checks["tampering"] = tampering(s)
    checks["toy_example"] = toy_example()
    return {"checks": checks, "design": design, "m1": m1}


def tampering(s: Data) -> dict:
    """改动一条目标或一条第三方消息的笑声，比较改动前后的状态。"""
    t = s.win.targets
    rows = t["row"].to_numpy()
    tl, j = s.tl, forms.FORM_IDS.index("laughter_message")
    p = int(np.argmax(s.win.players["blocks"].to_numpy() >= 4))
    k0 = tl.block_targets[np.flatnonzero(tl.block_player == p)[1], 4]
    mine = np.flatnonzero(s.player == p)
    mean = np.full(s.values.shape[1], 0.1)

    def state(values):
        pre = history.prefix(tl, values, s.valid)
        lo, hi = history.span(tl, "full")
        blocks = history.own(pre, tl.block_player, lo, hi, mean)
        b = s.binary
        inp = social.inputs(
            s.messages,
            s.win,
            tl,
            history.Prefix(pre.total[:, b], pre.count[:, b], pre.offset),
            values[:, b],
            s.valid[:, b],
        )
        return blocks, inp

    def flipped(row):
        values = s.values.copy()
        values[row, j] = 1.0 - values[row, j]
        return values

    base_blocks, base_inp = state(s.values)
    blocks, inp = state(flipped(rows[k0]))
    sent = tl.target_sent
    later = mine[sent[mine] > sent[k0]]
    earlier = mine[sent[mine] <= sent[k0]]
    own = np.flatnonzero(tl.block_player == p)
    frozen = own[tl.block_sent[own] <= sent[k0]]
    after = own[tl.block_sent[own] > sent[k0]]
    out = {
        "target_valid": bool(s.valid[rows[k0], j]),
        "a_blocks_up_to_target_unchanged": bool(
            np.array_equal(blocks[frozen], base_blocks[frozen])
        ),
        "a_next_block_changed": bool(
            not np.array_equal(blocks[after[0]], base_blocks[after[0]])
        ),
        "b_targets_up_to_target_unchanged": bool(
            np.array_equal(inp.own_total[earlier], base_inp.own_total[earlier])
        ),
        "b_next_target_changed": bool(
            not np.array_equal(
                inp.own_total[later[0]], base_inp.own_total[later[0]]
            )
        ),
    }
    g, owner = s.win.players.loc[p, ["game_id", "owner"]]
    m = s.messages
    third = np.flatnonzero(
        (m["game_id"].to_numpy() == g)
        & (m["speakers"].to_numpy() != owner)
        & (m["receivers"].to_numpy() != owner)
        & s.valid[:, j]
    )[0]
    blocks, inp = state(flipped(third))
    out["third_party_leaves_player_unchanged"] = bool(
        np.array_equal(blocks[own], base_blocks[own])
        and np.array_equal(inp.own_total[mine], base_inp.own_total[mine])
        and np.array_equal(inp.source_total[mine], base_inp.source_total[mine])
    )
    return out


def toy_example() -> dict:
    """协议的算例：μ = 0.1，λ = 0.1。

    P 先前 20 条有 2 条笑声，A 先前 10 条有 4 条。
    """
    h = history.shrunk(np.array([2.0]), np.array([20.0]), np.array([0.1]))
    a = (social.KAPPA_SOURCE * 0.1 + 4) / (social.KAPPA_SOURCE + 10)
    nxt = history.shrunk(np.array([2.0]), np.array([21.0]), np.array([0.1]))
    return {
        "h": float(h[0]),
        "a": a,
        "shared": float(h[0] + 0.1 * (a - h[0])),
        "next_h": float(nxt[0]),
        "next_h_expected": 2.5 / 26,
    }
