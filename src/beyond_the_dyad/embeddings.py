"""用预训练风格编码器把消息变成 768 维单位向量。

两个编码器都以 sentence-transformers 格式发布（Transformer +
均值池化），用官方的 ``SentenceTransformer`` 加载，版本固定，
输出做 L2 归一化。不微调，也不对整个语料做中心化或降维。

- ``cisr``：Wegmann 等（2022）按对话控制内容训练的风格向量。
- ``styledistance``：StyleDistance 的标准版本（合成风格数据加
  真实作者数据训练）。

模型在第一次使用时下载到 HuggingFace 的默认缓存（可用环境变量
``HF_HOME`` 改位置），各约 500 MB。``tests/test_embeddings.py``
用一组参考向量检查输出。
"""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class Encoder:
    repo_id: str
    revision: str  # HuggingFace 提交号，固定版本以保证可复现


ENCODERS = {
    "cisr": Encoder(
        "AnnaWegmann/Style-Embedding",
        "d7d0f5ca829316a8f5695e49dfce80b86db5e76c",
    ),
    "styledistance": Encoder(
        "StyleDistance/styledistance",
        "b7df5f0b0480773c097ba3121d83ca32b71015ca",
    ),
}

# 本文件位于 src/beyond_the_dyad/，缓存放在仓库根目录被 Git 忽略的
# .cache/ 下
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "embeddings"


def load_encoder(name: str, device: str = "cpu") -> SentenceTransformer:
    import torch
    from sentence_transformers import SentenceTransformer

    spec = ENCODERS[name]
    # StyleDistance 以 bfloat16 保存，默认会按 bfloat16 加载；
    # 统一用 float32
    return SentenceTransformer(
        spec.repo_id,
        revision=spec.revision,
        device=device,
        trust_remote_code=False,
        model_kwargs={"dtype": torch.float32},
    )


def encode(
    texts: Sequence[str],
    encoder: SentenceTransformer,
    batch_size: int = 32,
    show_progress_bar: bool = False,
) -> np.ndarray:
    """返回 (len(texts), 768) 的 float32 单位向量。

    超出模型最大长度的文本会被截断并给出警告。
    """
    texts = list(texts)
    lengths = [len(ids) for ids in encoder.tokenizer(texts)["input_ids"]]
    truncated = sum(n > encoder.max_seq_length for n in lengths)
    if truncated:
        warnings.warn(
            f"{truncated} 条文本超过 {encoder.max_seq_length} 个 token，"
            "已截断",
            stacklevel=2,
        )
    vectors = encoder.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=show_progress_bar,
    )
    return vectors.astype(np.float32)


def encode_messages(
    messages: pd.DataFrame,
    name: str,
    cache_dir: Path = CACHE_DIR,
    batch_size: int = 32,
    show_progress_bar: bool = True,
) -> np.ndarray:
    """编码整张消息表，行与消息表一一对应。

    结果缓存在 ``cache_dir/{name}-{版本前 12 位}.npz``；缓存只在
    消息原文完全相同时复用。
    """
    spec = ENCODERS[name]
    texts = messages["messages"].tolist()
    digest = hashlib.sha256("\x1e".join(texts).encode("utf-8")).hexdigest()
    path = Path(cache_dir) / f"{name}-{spec.revision[:12]}.npz"
    if path.exists():
        with np.load(path) as cached:
            if str(cached["text_sha256"]) == digest:
                return cached["vectors"]
    vectors = encode(
        texts,
        load_encoder(name),
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        vectors=vectors,
        text_sha256=np.array(digest),
        game_id=messages["game_id"].to_numpy(),
        absolute_message_index=messages["absolute_message_index"].to_numpy(),
    )
    return vectors


def centroid(vectors: np.ndarray) -> tuple[np.ndarray | None, float | None]:
    """多条消息的等权平均，返回 (单位化的中心, 合向量长度)。

    合向量长度在 0 到 1 之间，反映这些向量方向的集中程度，不是
    置信度。没有消息时返回 (None, None)。
    """
    vectors = np.asarray(vectors)
    if len(vectors) == 0:
        return None, None
    mean = vectors.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    return (mean / norm if norm > 1e-12 else None), norm
