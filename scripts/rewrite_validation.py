"""配对改写的测量验证：特征随表达改变、而不随内容改变。

从一份语料的学习者消息中随机抽取，由指令模型做换内容、正式和随意
三种改写（``beyond_the_dyad.rewrites``），比较 18 项特征的变化，并以
语义和风格编码器的相似度检查改写是否达到了预期。结果写到
``outputs/<名称>/``。
"""

from __future__ import annotations

import argparse

import pandas as pd
import torch

from _output import output_dir, write_csv, write_json
from beyond_the_dyad import corpus, rewrites


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", choices=corpus.LOADERS, default="enron")
    parser.add_argument("--messages", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = output_dir(args.name or f"rewrite_validation_{args.corpus}")
    data = corpus.load(args.corpus)
    sample = rewrites.sample(data, args.messages, args.seed)
    versions = {"original": sample["text"].tolist()}
    rewriter = rewrites.Rewriter(args.corpus, args.device)
    for kind in rewrites.KINDS:
        versions[kind] = rewriter.rewrite(versions["original"], kind)
        print(kind, "done", flush=True)
    del rewriter
    torch.cuda.empty_cache()
    write_csv(
        out / "rewrites.csv",
        pd.DataFrame(
            {"world": sample["world"], "index": sample["index"]} | versions
        ),
    )
    rates = {k: rewrites.rates(args.corpus, v) for k, v in versions.items()}
    write_csv(
        out / "validation.csv",
        rewrites.validation(rates.pop("original"), rates),
    )
    write_json(
        out / "summary.json",
        {
            "corpus": args.corpus,
            "messages": len(sample),
            "model": rewrites.MODEL,
            "revision": rewrites.REVISION,
            **rewrites.similarities(args.corpus, versions, args.device),
        },
    )


if __name__ == "__main__":
    main()
