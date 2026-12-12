"""配对改写的测量验证：特征随表达改变、而不随内容改变。

每局抽取相同条数的消息，由指令模型做换内容、正式和随意三种改写
（``beyond_the_dyad.rewrites``），比较 18 项特征的变化，并以语义和
风格编码器的相似度检查改写是否达到了预期。结果写到
``outputs/<名称>/``。
"""

from __future__ import annotations

import argparse

import pandas as pd
import torch

from _output import output_dir, write_csv, write_json
from beyond_the_dyad import rewrites
from beyond_the_dyad.diplomacy import Processor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-game", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--name", default="rewrite_validation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = output_dir(args.name)
    sample = rewrites.sample(Processor().load(), args.per_game, args.seed)
    versions = {"original": sample["messages"].tolist()}
    rewriter = rewrites.Rewriter(args.device)
    for kind in rewrites.KINDS:
        versions[kind] = rewriter.rewrite(versions["original"], kind)
        print(kind, "done", flush=True)
    del rewriter
    torch.cuda.empty_cache()
    write_csv(
        out / "rewrites.csv",
        pd.DataFrame(
            {"game_id": sample["game_id"], "index": sample["index"]} | versions
        ),
    )
    rates = {k: rewrites.rates(v) for k, v in versions.items()}
    write_csv(
        out / "validation.csv",
        rewrites.validation(rates.pop("original"), rates),
    )
    write_json(
        out / "summary.json",
        {
            "messages": len(sample),
            "model": rewrites.MODEL,
            "revision": rewrites.REVISION,
            **rewrites.similarities(versions, args.device),
        },
    )


if __name__ == "__main__":
    main()
