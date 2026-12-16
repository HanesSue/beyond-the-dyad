"""Diplomacy 全部消息的 forms20 与 CISR、StyleDistance 风格向量。

forms20 由 ``forms`` 在作者文本上计数。两个编码器的输入是作者文本经
``forms.encoder_text`` 遮盖之后的文本（向量缓存在 .cache/embeddings/
的 ``author`` 版本）；作者文本不可用或超过编码器最大长度的消息，向量
标为不可用。消息编号 ``g{game_id}-m{absolute_message_index}``，
``row`` 是消息表 ``diplomacy.Processor().load()`` 的行号。
"""

from __future__ import annotations

import argparse
import gzip
import json

import numpy as np
import torch

from _output import output_dir, write_json
from beyond_the_dyad import embeddings, forms
from beyond_the_dyad.diplomacy import Processor

ENCODERS = ("cisr", "styledistance")
COLUMNS = [
    "game_id",
    "speakers",
    "receivers",
    "absolute_message_index",
    "relative_message_index",
    "years",
    "seasons",
    "messages",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="style_vectors")
    parser.add_argument(
        "--encoders",
        nargs="*",
        default=list(ENCODERS),
        choices=ENCODERS,
        help="不给名称时只计算 forms20",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def write_author_texts(path, ids, records) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        for row, (message_id, r) in enumerate(zip(ids, records, strict=True)):
            line = {
                "row": row,
                "message_id": message_id,
                "own_text": r.author.text,
                "flags": {
                    "other_quotations": list(r.author.other_quotations),
                    "unresolved_quotations": list(
                        r.author.unresolved_quotations
                    ),
                    "block_quote_removed": r.author.block_quote_removed,
                    "ambiguous_units": r.ambiguous_segments,
                    "excluded_ambiguous_contractions": list(
                        r.excluded_contractions
                    ),
                },
                "auxiliary": {
                    "raw_word_count": r.word_count,
                    "sentence_units": r.segment_count,
                },
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    out = output_dir(args.name)
    messages = Processor().load()
    ids = np.array(
        [
            f"g{g}-m{i}"
            for g, i in zip(
                messages["game_id"],
                messages["absolute_message_index"],
                strict=True,
            )
        ]
    )
    rows = np.arange(len(messages))

    table = messages[COLUMNS].copy()
    table.insert(0, "message_id", ids)
    table.insert(0, "row", rows)
    table.to_csv(
        out / "messages.csv.gz",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )

    records = [forms.extract(t) for t in messages["messages"]]
    write_author_texts(out / "author-text.jsonl.gz", ids, records)
    write_json(out / "forms20-definitions.json", forms.definitions())
    m = forms.matrix(records)
    (out / "forms20").mkdir(exist_ok=True)
    np.savez_compressed(
        out / "forms20" / "message-vectors.npz",
        values=m.values,
        counts=m.counts,
        opportunities=m.opportunities,
        count_valid=m.count_valid,
        value_valid=m.value_valid,
        message_ids=ids,
        row_indices=rows,
        axes=np.array(forms.FORM_IDS),
    )
    usable = np.array([r.author.usable for r in records])
    summary = {
        "messages": len(messages),
        "games": messages["game_id"].nunique(),
        "author_text": {
            "unusable": int((~usable).sum()),
            "unresolved_quotations": sum(
                bool(r.author.unresolved_quotations) for r in records
            ),
            "empty": sum(not r.author.text.strip() for r in records),
            "reported_quotations_removed": sum(
                bool(r.author.other_quotations) for r in records
            ),
            "block_quotes_removed": sum(
                r.author.block_quote_removed for r in records
            ),
            "ambiguous_segments": sum(r.ambiguous_segments for r in records),
        },
        "forms20": [
            {
                "id": form.id,
                "name": form.name,
                "valid_messages": m.value_valid[:, j].sum(),
                "count": m.counts[m.count_valid[:, j], j].sum(),
                "opportunities": m.opportunities[m.count_valid[:, j], j].sum(),
            }
            for j, form in enumerate(forms.FORMS)
        ],
        "encoders": {},
    }

    for name in args.encoders:
        spec = embeddings.ENCODERS[name]
        result = embeddings.load(
            messages,
            name,
            "author",
            batch_size=args.batch_size,
            device=args.device,
        )
        lengths, valid = embeddings.author_rows(messages, name)
        folder = out / name
        folder.mkdir(exist_ok=True)
        np.savez_compressed(
            folder / f"{name}-message-vectors.npz",
            message_ids=ids,
            row_indices=rows,
            vectors=result.vectors,
            valid_rows=valid,
        )
        np.savez_compressed(
            folder / "token-diagnostics.npz",
            token_lengths=lengths,
            max_sequence_length=spec.max_tokens,
        )
        summary["encoders"][name] = {
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "dimension": result.vectors.shape[1],
            "valid_rows": valid.sum(),
            "max_tokens": lengths.max(),
            "over_max_tokens": (lengths > spec.max_tokens).sum(),
        }
        print(f"{name}: {valid.sum()} / {len(valid)} 条可用")
    write_json(out / "summary.json", summary)
    print(f"结果写入 {out}")


if __name__ == "__main__":
    main()
