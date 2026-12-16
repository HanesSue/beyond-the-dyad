"""编码全部消息，缓存到 .cache/embeddings/，可选导出向量和主成分得分。

``--export`` 把每组向量写成独立的 npz（向量、消息键、编码器版本），
同时给出 ``--pca K`` 时另写一个 CSV：消息键加前 K 个标准化主成分
得分，主成分在全部消息上拟合。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from beyond_the_dyad import embeddings
from beyond_the_dyad.diplomacy import Processor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    names = sorted(embeddings.ENCODERS)
    parser.add_argument(
        "--encoders", nargs="+", default=names, choices=names, metavar="NAME"
    )
    parser.add_argument(
        "--text",
        nargs="+",
        default=["raw", "masked"],
        choices=embeddings.TEXT_VARIANTS,
        help="原文 raw、遮盖后 masked、forms20 的作者文本 author",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu", help="cpu 或 cuda")
    parser.add_argument(
        "--export", type=Path, help="把向量导出到这个目录（npz）"
    )
    parser.add_argument(
        "--pca",
        type=int,
        metavar="K",
        help="与 --export 一起使用：另导出前 K 个主成分得分（CSV）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    messages = Processor().load()
    keys = messages[["game_id", "absolute_message_index"]]
    for name in args.encoders:
        encoder = None
        for variant in args.text:
            path = embeddings.cache_path(name, variant)
            if encoder is None and not path.exists():
                encoder = embeddings.load_encoder(name, args.device)
            result = embeddings.load(
                messages,
                name,
                variant,
                encoder=encoder,
                batch_size=args.batch_size,
                device=args.device,
            )
            n, d = result.vectors.shape
            print(f"{result.label}: {n} 条 × {d} 维，缓存 {path}")
            if args.export is None:
                continue
            stem = args.export / f"{name}-{variant}"
            print(f"  导出 {result.export(stem.with_suffix('.npz'))}")
            if args.pca:
                pca = embeddings.fit_pca(result.vectors, n_components=args.pca)
                scores = pd.DataFrame(
                    pca.transform(result.vectors),
                    columns=[f"PC{i + 1}" for i in range(args.pca)],
                )
                table = pd.concat([keys, scores], axis=1)
                csv = stem.with_name(f"{stem.name}-pca{args.pca}.csv")
                table.to_csv(
                    csv, index=False, encoding="utf-8", lineterminator="\n"
                )
                print(f"  导出 {csv}")


if __name__ == "__main__":
    main()
