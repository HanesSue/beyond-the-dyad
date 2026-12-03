"""用两个风格编码器编码全部消息，结果缓存到 .cache/embeddings/。

之后 ``embeddings.encode_messages`` 会直接读取缓存。第一次运行会
下载两个编码器，各约 500 MB。

    uv run python scripts/encode_messages.py
    uv run python scripts/encode_messages.py --encoders cisr
"""

from __future__ import annotations

import argparse

from beyond_the_dyad import embeddings
from beyond_the_dyad.diplomacy import Processor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    names = sorted(embeddings.ENCODERS)
    parser.add_argument("--encoders", nargs="+", default=names, choices=names)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    messages = Processor().load()
    for name in args.encoders:
        vectors = embeddings.encode_messages(
            messages, name, batch_size=args.batch_size
        )
        print(
            f"{name}: {vectors.shape[0]} 条消息 × {vectors.shape[1]} 维，"
            f"缓存在 {embeddings.CACHE_DIR}"
        )


if __name__ == "__main__":
    main()
