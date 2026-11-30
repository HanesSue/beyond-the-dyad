"""先导分析：P 写给 B 的消息里的风格标记，跟随 B 的输入，还是跟随 P 其他伙伴的输入？

对每条 P → B 消息和每个二值标记，用逻辑回归（GLM）预测这条消息是否含该标记：

  B_in       B 发给 P 的最近一条消息是否含该标记（同伴）
  O_in       除 B 以外，任何人发给 P 的最近一条消息是否含该标记（第三方）
  U_unseen   两名其他玩家之间、P 没看到的最近一条消息是否含该标记
             （安慰剂，对应共同的游戏阶段和话题）
  控制变量   P 此前使用率（向全语料率收缩）的 logit；P 上一条发出的消息；
             P 在 B / 第三方回信之前写给对方的最后一条消息（P 的风格被反射回来）；
             当前消息的对数长度

标准误按“玩家—局”聚类。这是用粗略正则标记、只看最近一条输入的初步考察，
不检验项目的假设。方法与调研期的 pilot_carryover.py（commit 8473b5a 之前）一致，
数据改由 utils/diplomacy.py 读取。

在仓库根目录运行：
    uv run python project/src/pilot_carryover.py
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

from utils.diplomacy import Processor
from utils.markers import LABELS, marker_matrix

ALPHA = 10.0          # 伪计数：把 P 早期的使用率向全语料率收缩
MIN_PRIOR_OUT = 3     # P 此前至少发过这么多条消息
INBOX_LOOKBACK = 50   # 在 P 收件箱的最近多少条里找第三方输入
UNSEEN_LOOKBACK = 200 # 在全局的最近多少条消息里找 P 没看到的消息

PREDICTORS = ["B_in", "O_in", "U_unseen", "self_prev", "echo_B", "echo_O", "logit_base", "loglen"]


def _last_before(indices: list[int], t: int) -> int | None:
    """有序列表 ``indices`` 中最后一个小于 ``t`` 的元素，没有则为 None。"""
    p = np.searchsorted(indices, t) - 1
    return indices[p] if p >= 0 else None


def build_features(df: pd.DataFrame, X: np.ndarray) -> dict[str, np.ndarray]:
    """按局内顺序回放，返回每个可分析试次的行号、各预测变量（n × K）、玩家与距离。

    ``df`` 必须按 ``(game_id, absolute_message_index)`` 排序且使用 0..N-1 的行号，
    这样同一局内的行号是连续的，行号差就是局内序号差。
    """
    K = X.shape[1]
    corpus_rate = X.mean(axis=0)
    zeros = np.zeros(K)
    keys = ["i", "player", "base", "self_prev", "B_in", "O_in", "U_unseen",
            "echo_B", "echo_O", "gap_B", "gap_O"]
    out: dict[str, list] = {k: [] for k in keys}

    for game_id, g in df.groupby("game_id"):
        rows = g.index.to_numpy()
        S, R = g["speakers"].to_numpy(), g["receivers"].to_numpy()
        players = set(S) | set(R)
        count = {p: np.zeros(K) for p in players}   # P 已发消息中各标记的出现次数
        n_out = dict.fromkeys(players, 0)           # P 已发消息数
        prev_out = dict.fromkeys(players)           # P 上一条发出的消息
        sent_to: dict[tuple, list[int]] = {}        # (P, X) → P 发给 X 的消息行号
        last_from: dict[tuple, int] = {}            # (P, X) → X 发给 P 的最近一条消息
        inbox = {p: [] for p in players}            # P → [(行号, 发信人)]

        for j, (i, P, B) in enumerate(zip(rows, S, R)):
            other = next(((k, snd) for k, snd in reversed(inbox[P][-INBOX_LOOKBACK:]) if snd != B), None)
            unseen = next((rows[jj] for jj in range(j - 1, max(-1, j - UNSEEN_LOOKBACK), -1)
                           if S[jj] != P and R[jj] != P), None)
            b = last_from.get((P, B))
            if (n_out[P] >= MIN_PRIOR_OUT and prev_out[P] is not None
                    and b is not None and other is not None and unseen is not None):
                eb = _last_before(sent_to.get((P, B), []), b)
                eo = _last_before(sent_to.get((P, other[1]), []), other[0])
                out["i"].append(i)
                out["player"].append(f"{game_id}:{P}")
                out["base"].append((count[P] + ALPHA * corpus_rate) / (n_out[P] + ALPHA))
                out["self_prev"].append(X[prev_out[P]])
                out["B_in"].append(X[b])
                out["O_in"].append(X[other[0]])
                out["U_unseen"].append(X[unseen])
                out["echo_B"].append(X[eb] if eb is not None else zeros)
                out["echo_O"].append(X[eo] if eo is not None else zeros)
                out["gap_B"].append(i - b)
                out["gap_O"].append(i - other[0])

            # 观察之后再更新：这条消息计入 P 的发信历史和 B 的收件箱
            count[P] += X[i]
            n_out[P] += 1
            prev_out[P] = i
            sent_to.setdefault((P, B), []).append(i)
            last_from[(B, P)] = i
            inbox[B].append((i, P))

    return {k: np.asarray(v) for k, v in out.items()}


def fit_marker(F: dict[str, np.ndarray], X: np.ndarray, loglen: np.ndarray, k: int):
    """对第 k 个标记拟合逻辑回归，返回出现率、拟合结果和是否完全分离。"""
    y = X[F["i"], k]
    base = F["base"][:, k]
    d = pd.DataFrame({
        "B_in": F["B_in"][:, k], "O_in": F["O_in"][:, k], "U_unseen": F["U_unseen"][:, k],
        "self_prev": F["self_prev"][:, k], "echo_B": F["echo_B"][:, k], "echo_O": F["echo_O"][:, k],
        "logit_base": np.log(base / (1 - base)), "loglen": loglen[F["i"]],
    })[PREDICTORS]
    groups = pd.factorize(F["player"])[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = sm.GLM(y, sm.add_constant(d), family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": groups})
    # 稀有标记可能被某个预测变量完全预测，估计值会发散到正负无穷
    separated = any(issubclass(w.category, PerfectSeparationWarning) for w in caught) \
        or bool((fit.params.abs() > 10).any())
    return y.mean(), fit, separated


def run_pilot(df: pd.DataFrame) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """对 ``Processor().load()`` 读出的消息表跑完整个先导分析。

    返回 ``build_features`` 的试次特征，以及系数长表：每个标记 × 每个预测变量一行，列为
    marker、rate（出现率）、separated（是否完全分离）、term、coef、lo、hi（95% 置信区间）、p，
    以及该标记 O_in 与 U_unseen 系数相等的检验 p 值 p_O_eq_U。
    """
    M = marker_matrix(df["messages"])
    X = M.to_numpy().astype(float)
    loglen = np.log1p(df["messages"].str.split().str.len().to_numpy())
    F = build_features(df, X)

    records = []
    for k, name in enumerate(M.columns):
        rate, fit, separated = fit_marker(F, X, loglen, k)
        ci = fit.conf_int()
        p_eq = float(np.asarray(fit.t_test("O_in - U_unseen = 0").pvalue))
        for term in PREDICTORS:
            records.append({
                "marker": name, "rate": rate, "separated": separated, "term": term,
                "coef": fit.params[term], "lo": ci.loc[term, 0], "hi": ci.loc[term, 1],
                "p": fit.pvalues[term], "p_O_eq_U": p_eq,
            })
    return F, pd.DataFrame(records)


def main() -> None:
    df = Processor().load()
    F, coefs = run_pilot(df)

    print(f"可分析的 P->B 消息：{len(F['i'])} / {len(df)}")
    print(f"距 B 最近一条输入的序号差中位数：{np.median(F['gap_B']):g}；"
          f"距第三方最近一条输入：{np.median(F['gap_O']):g}")

    rows = []
    for name, g in coefs.groupby("marker", sort=False):
        g = g.set_index("term")
        first = g.iloc[0]
        rec = {"marker": name, "label": LABELS[name], "rate": round(first["rate"], 3)}
        for v in ["B_in", "O_in", "U_unseen", "self_prev"]:
            rec[v] = f"{g.at[v, 'coef']:+.2f} [{g.at[v, 'lo']:+.2f}, {g.at[v, 'hi']:+.2f}]"
        rec["p(O_in=U_unseen)"] = f"{first['p_O_eq_U']:.3f}"
        rec["note"] = "完全分离，无法估计" if first["separated"] else ""
        rows.append(rec)

    print("\n对数胜算系数与 95% 置信区间（按玩家—局聚类）")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(pd.DataFrame(rows).set_index("marker").to_string())


if __name__ == "__main__":
    main()
