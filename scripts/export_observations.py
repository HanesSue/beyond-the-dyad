"""每条消息的风格观测和每名学习者的基线。

结果写到 ``outputs/<名称>/``：``messages.csv`` 每条消息一行，含收发
信息、18 项特征和 C01 的命中次数与适用机会数，以及保留各维的标准化
风格 x 与观测噪声 r（没有适用机会时为空）；``learners.csv`` 每名
学习者一行，含观测数和各维的基线及其后验方差；``dimensions.csv``
每个保留维度一行，含尺度、发信人内部方差、二项部分、有观测的消息数、
观测噪声的中位数和 V。
"""

from __future__ import annotations

import argparse

import pandas as pd
import torch

from _output import output_dir, write_csv
from beyond_the_dyad import corpus, features
from beyond_the_dyad.cognitive import estimation as est
from beyond_the_dyad.cognitive import observations, replay

KEYS = [c for c in corpus.COLUMNS if c not in ("text", "masked")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", choices=corpus.LOADERS, default="enron")
    parser.add_argument("--name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = output_dir(args.name or f"observations_{args.corpus}")
    source = corpus.load(args.corpus)
    obs = observations.from_features(source)
    ids = (*features.FEATURE_IDS, features.CONTROL)
    counts, opportunities = features.extract_many(
        source.messages["masked"].tolist(), ids
    )
    data = est.Data(
        replay.replay(source),
        torch.as_tensor(obs.x),
        torch.as_tensor(obs.r),
    )
    obs_w, person_w = est.unit_weights(data)
    base = est.baselines(data, obs_w, person_w)
    total_variance = est.total_variance(data, base, person_w).numpy()
    dims = list(obs.names)

    messages = source.messages[KEYS].reset_index(drop=True)
    messages.insert(3, "observation", data.rep.observed)
    write_csv(
        out / "messages.csv",
        pd.concat(
            [
                messages,
                pd.DataFrame(counts, columns=[f"c_{i}" for i in ids]),
                pd.DataFrame(opportunities, columns=[f"n_{i}" for i in ids]),
                pd.DataFrame(obs.x, columns=[f"x_{k}" for k in dims]),
                pd.DataFrame(obs.r, columns=[f"r_{k}" for k in dims]),
            ],
            axis=1,
        ),
    )

    persons = data.rep.persons
    learner = persons["learner"].to_numpy()
    sent = messages[messages["observation"]].groupby(["world", "sender"])
    sent = sent.size()
    learners = persons.loc[learner, ["world", "person"]].reset_index(drop=True)
    learners["messages"] = [
        int(sent.get((w, p), 0))
        for w, p in zip(learners["world"], learners["person"], strict=True)
    ]
    write_csv(
        out / "learners.csv",
        pd.concat(
            [
                learners,
                pd.DataFrame(
                    base.b.numpy()[learner], columns=[f"b_{k}" for k in dims]
                ),
                pd.DataFrame(
                    base.variance.numpy()[learner],
                    columns=[f"var_{k}" for k in dims],
                ),
            ],
            axis=1,
        ),
    )

    details = obs.details["features"]
    write_csv(
        out / "dimensions.csv",
        pd.DataFrame(
            [
                {"dimension": k, **details[k], "V": total_variance[j]}
                for j, k in enumerate(dims)
            ]
        ),
    )
    print(
        f"{args.corpus}：{len(messages)} 条消息，{int(learner.sum())} 名"
        f"学习者，{len(dims)} 个维度；结果在 {out}"
    )


if __name__ == "__main__":
    main()
