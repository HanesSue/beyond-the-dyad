"""全语料向量的计算、缓存和读取。

一组向量由编码器名称和文本版本确定：``raw`` 是原文，``masked`` 是
``masking.mask`` 之后的文本，``author`` 是 forms20 的作者文本经
``forms.encoder_text`` 遮盖之后的文本。缓存在
``.cache/embeddings/``，文件名是
``{编码器}-{提交号前 12 位}[-{文本版本}].npz``（原文没有后缀），只在
文本的 SHA-256 完全相同时复用。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .. import forms, masking
from . import encoders

TEXT_VARIANTS = ("raw", "masked", "author")

# 本文件位于 src/beyond_the_dyad/embeddings/，缓存放在仓库根目录被
# Git 忽略的 .cache/ 下
CACHE_DIR = Path(__file__).resolve().parents[3] / ".cache" / "embeddings"


@dataclass(frozen=True)
class EmbeddingSet:
    """一组向量，行与消息表一一对应。"""

    encoder: str
    variant: str
    vectors: np.ndarray  # (n, d) float32 单位向量
    game_id: np.ndarray
    absolute_message_index: np.ndarray

    @property
    def spec(self) -> encoders.EncoderSpec:
        return encoders.ENCODERS[self.encoder]

    @property
    def label(self) -> str:
        return f"{self.encoder}/{self.variant}"

    def export(self, path: Path) -> Path:
        """写成一个独立的 npz：向量、消息键和编码器信息。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            vectors=self.vectors,
            game_id=self.game_id,
            absolute_message_index=self.absolute_message_index,
            encoder=np.array(self.encoder),
            variant=np.array(self.variant),
            repo_id=np.array(self.spec.repo_id),
            revision=np.array(self.spec.revision),
        )
        return path


def texts(messages: pd.DataFrame, variant: str = "raw") -> list[str]:
    raw = messages["messages"].tolist()
    if variant == "raw":
        return raw
    if variant == "masked":
        return masking.mask_many(raw)[0]
    return [forms.encoder_text(forms.author_text(t).text) for t in raw]


def author_rows(
    messages: pd.DataFrame, name: str
) -> tuple[np.ndarray, np.ndarray]:
    """``author`` 版本每条输入的 token 数，以及向量可用的行。

    可用指作者文本可用（``forms.AuthorText.usable``），且不超过编码器
    的最大长度。
    """
    lengths = encoders.token_lengths(name, texts(messages, "author"))
    usable = np.array(
        [forms.author_text(t).usable for t in messages["messages"]]
    )
    return lengths, usable & (lengths <= encoders.ENCODERS[name].max_tokens)


def cache_path(name: str, variant: str) -> Path:
    revision = encoders.ENCODERS[name].revision[:12]
    suffix = "" if variant == "raw" else f"-{variant}"
    return CACHE_DIR / f"{name}-{revision}{suffix}.npz"


def _digest(items: list[str]) -> str:
    return hashlib.sha256("\x1e".join(items).encode("utf-8")).hexdigest()


def load(
    messages: pd.DataFrame,
    name: str,
    variant: str = "raw",
    encoder: encoders.Encoder | None = None,
    batch_size: int = 32,
    device: str = "cpu",
    progress: bool = True,
) -> EmbeddingSet:
    """读取缓存；缓存不存在或文本不同时重新编码并写入缓存。"""
    items = texts(messages, variant)
    digest = _digest(items)
    path = cache_path(name, variant)
    keys = (
        messages["game_id"].to_numpy(),
        messages["absolute_message_index"].to_numpy(),
    )
    if path.exists():
        with np.load(path) as cached:
            if str(cached["text_sha256"]) == digest:
                return EmbeddingSet(name, variant, cached["vectors"], *keys)
    if encoder is None:
        encoder = encoders.load(name, device)
    vectors = encoder.encode(items, batch_size=batch_size, progress=progress)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        vectors=vectors,
        text_sha256=np.array(digest),
        game_id=keys[0],
        absolute_message_index=keys[1],
    )
    return EmbeddingSet(name, variant, vectors, *keys)
