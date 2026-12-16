"""forms20 与 CISR、StyleDistance 向量的测量性质，只用 Diplomacy。

forms20 的每一项：命中率、发信人合并比率的奇偶分半信度、按发信人
顺序每 K 条发送（K = 5、10、20）切块后达到最少机会数的块所占比例，
以及与 18 项特征中对应一项在发信人层面的相关。

两个编码器的 ``author`` 版本向量（只用向量可用的消息）：特征值谱和
平行分析；前 K 个标准化主成分的方差中说话人、局、阶段、长度和是否
含游戏内容各自解释的比例（η²）与分半信度；用一半消息的平均向量认出
同一发信人的比例；主成分与 forms20、C01、长度和内容计数的 Spearman
相关；以前 100 个主成分整局留出预测 forms20、C01、长度和是否含游戏
内容的 R²；与遮盖文本（``masked`` 版本）向量的余弦；两个编码器前 K
个主成分之间的典型相关。

结果写到 ``outputs/style_analysis/``。
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _output import output_dir, write_csv, write_json
from beyond_the_dyad import (
    descriptives,
    embeddings,
    features,
    forms,
    masking,
    measurement,
)
from beyond_the_dyad.diplomacy import Processor
from beyond_the_dyad.embeddings import analysis

ENCODERS = ("cisr", "styledistance")
BLOCKS = (5, 10, 20)
CONTENT = ("LOC", "POW", "ORDER", "GAME")
# forms20 中与 18 项特征（遮盖后计算）测量同一形式的项
COUNTERPARTS = {
    "first_person_singular": "F01",
    "first_person_plural": "F02",
    "second_person": "F03",
    "negation_forms": "F04",
    "emoticon_message": "F09",
    "laughter_message": "F11",
    "contraction_choice": "F12",
    "question_message": "F13",
    "exclamation_message": "F14",
    "ellipsis_message": "F15",
    "lowercase_starts": "F16",
    "lowercase_i": "F17",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--components", type=int, default=8, help="解读的主成分数 K"
    )
    parser.add_argument(
        "--probe-components",
        type=int,
        default=100,
        help="线性探针使用的主成分数",
    )
    parser.add_argument(
        "--permutations", type=int, default=3, help="平行分析的置乱次数"
    )
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--name", default="style_analysis")
    return parser.parse_args()


def form_table(m, senders, reference) -> pd.DataFrame:
    """forms20 每一项的命中率、分半信度、块覆盖和与 18 项特征的相关。"""
    fc, fn = reference
    rows = []
    for j, form in enumerate(forms.FORMS):
        c, n, valid = (
            m.counts[:, j],
            m.opportunities[:, j],
            m.count_valid[:, j],
        )
        observed = m.value_valid[:, j]
        row = {
            "id": form.id,
            "valid_messages": observed.sum(),
            "rate": c[valid].sum() / n[valid].sum(),
            "hit_rate": (c[observed] > 0).mean(),
            "reliability": measurement.form_reliability(c, n, valid, senders),
        }
        for size in BLOCKS:
            row[f"coverage_{size}"] = measurement.block_coverage(
                n, valid, senders, size, form.minimum_opportunities
            )
        counterpart = COUNTERPARTS.get(form.id)
        row["counterpart"] = counterpart or ""
        if counterpart:
            k = features.FEATURE_IDS.index(counterpart)
            row["counterpart_r"] = measurement.sender_agreement(
                (np.where(valid, c, 0), np.where(valid, n, 0)),
                (fc[:, k], fn[:, k]),
                senders,
            )
        rows.append(row)
    return pd.DataFrame(rows)


def message_covariates(messages, m, records):
    """每条消息的 forms20 比率、C01、长度、内容计数和分组变量。"""
    raw = messages["messages"]
    _, content = masking.mask_many(raw)
    cc, cn = features.extract_many(raw, (features.CONTROL,))
    lengths = descriptives.token_lengths([r.author.text for r in records])
    rates = pd.DataFrame(m.values, columns=list(forms.FORM_IDS))
    control = pd.DataFrame({features.CONTROL: analysis.rates(cc, cn)[:, 0]})
    counts = pd.DataFrame({f"n_{c}": content[c].to_numpy() for c in CONTENT})
    has_content = counts.to_numpy().sum(1) > 0
    groups = pd.DataFrame(
        {
            "speaker": messages["game_id"].astype(str)
            + "-"
            + messages["speakers"],
            "game": messages["game_id"],
            "phase": messages["years"].clip(upper=1908).astype(str)
            + messages["seasons"],
            "length": pd.qcut(np.log1p(lengths), 10, duplicates="drop"),
            "content": has_content,
        }
    )
    targets = pd.concat([rates, control], axis=1)
    targets["log_length"] = np.log1p(lengths)
    for c in CONTENT:
        targets[f"has_{c}"] = (counts[f"n_{c}"] > 0).astype(float)
    covariates = pd.concat(
        [
            rates,
            control,
            pd.DataFrame({"log_length": np.log1p(lengths)}),
            counts,
        ],
        axis=1,
    )
    return groups, targets, covariates


def analyse(name, messages, groups, targets, covariates, args) -> dict:
    result = embeddings.load(messages, name, "author")
    _, valid = embeddings.author_rows(messages, name)
    vectors = result.vectors[valid].astype(np.float64)
    senders = groups["speaker"].to_numpy()[valid]
    games = messages["game_id"].to_numpy()[valid]
    full = embeddings.fit_pca(vectors)
    k = args.components
    scores = full.truncate(k).transform(vectors)
    group = groups[valid].reset_index(drop=True)
    eta2 = analysis.explained_share(scores, group).T  # 行为主成分
    eta2["reliability"] = measurement.component_reliability(scores, senders)
    eta2["explained_variance_ratio"] = full.explained_variance_ratio[:k]
    correlations = analysis.spearman(
        scores, covariates[valid].reset_index(drop=True)
    )
    inputs = full.truncate(args.probe_components).transform(
        vectors, standardize=False
    )
    probes = analysis.probe(
        inputs, targets[valid].reset_index(drop=True), games
    )
    masked = embeddings.load(messages, name, "masked").vectors[valid]
    cosine = analysis.cosine_shift(result.vectors[valid], masked)
    return {
        "valid": valid,
        "scores": scores,
        "eta2": eta2,
        "correlations": correlations,
        "probes": probes,
        "summary": {
            "messages": int(valid.sum()),
            "spectrum": embeddings.spectrum(full),
            "parallel_retained": embeddings.parallel_analysis(
                vectors, n_permutations=args.permutations, seed=args.seed
            )["retained"],
            "identification": measurement.identification(
                vectors, senders, games
            ),
            "identification_components": measurement.identification(
                scores, senders, games
            ),
            "cosine_to_masked": {
                "median": float(np.median(cosine)),
                "p10": float(np.quantile(cosine, 0.1)),
            },
            "c01_max_abs_spearman": float(
                correlations.loc[features.CONTROL].abs().max()
            ),
        },
    }


def main() -> None:
    args = parse_args()
    out = output_dir(args.name)
    messages = Processor().load()
    records = [forms.extract(t) for t in messages["messages"]]
    m = forms.matrix(records)
    senders = (
        messages["game_id"].astype(str) + "-" + messages["speakers"]
    ).to_numpy()
    reference = features.extract_many(
        masking.mask_many(messages["messages"])[0]
    )
    table = form_table(m, senders, reference)
    write_csv(out / "forms20.csv", table)
    print(table.round(3).to_string(index=False))

    groups, targets, covariates = message_covariates(messages, m, records)
    results = {
        name: analyse(name, messages, groups, targets, covariates, args)
        for name in ENCODERS
    }
    a, b = (results[name] for name in ENCODERS)
    summary = {name: r["summary"] for name, r in results.items()}
    # 两个编码器可用的行相同（同一作者文本、相同的分词器和最大长度）
    summary["canonical_correlations"] = analysis.canonical_correlations(
        a["scores"], b["scores"]
    )
    write_json(out / "summary.json", summary)
    write_csv(
        out / "components.csv",
        pd.concat(
            [
                r["eta2"]
                .rename_axis("component")
                .reset_index()
                .assign(encoder=name)
                for name, r in results.items()
            ]
        ),
    )
    write_csv(
        out / "correlations.csv",
        pd.concat(
            [
                r["correlations"]
                .rename_axis("covariate")
                .reset_index()
                .assign(encoder=name)
                for name, r in results.items()
            ]
        ),
    )
    write_csv(
        out / "probes.csv",
        pd.concat(
            [r["probes"].assign(encoder=name) for name, r in results.items()]
        ),
    )
    for name, r in results.items():
        print(name, r["summary"])
        print(r["eta2"].round(3).to_string())
    print(f"结果写入 {out}")


if __name__ == "__main__":
    main()
