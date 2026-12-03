"""用预训练风格编码器把消息变成 768 维单位向量。

两个编码器都以 sentence-transformers 格式发布（Transformer + 均值池化），用官方的
``SentenceTransformer`` 加载，版本固定，输出做 L2 归一化。不微调，也不对整个语料做中心化或降维。

- ``cisr``：Wegmann 等（2022）按对话控制内容训练的风格向量。
- ``styledistance``：StyleDistance 的标准版本（合成风格数据加真实作者数据训练）。

需要可选依赖：``uv sync --extra embed``。模型在第一次使用时下载到 HuggingFace 的默认缓存
（可用环境变量 ``HF_HOME`` 改位置）。``project/tests/test_embeddings.py`` 用一组参考向量检查输出。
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
    revision: str   # HuggingFace 提交号，固定版本以保证可复现


ENCODERS = {
    "cisr": Encoder("AnnaWegmann/Style-Embedding", "d7d0f5ca829316a8f5695e49dfce80b86db5e76c"),
    "styledistance": Encoder("StyleDistance/styledistance", "b7df5f0b0480773c097ba3121d83ca32b71015ca"),
}

# 本文件位于 project/src/beyond_the_dyad/，缓存放在仓库根目录被 Git 忽略的 .cache/ 下
CACHE_DIR = Path(__file__).resolve().parents[3] / ".cache" / "embeddings"
CACHE_VERSION = 2


def cache_path(name: str, cache_dir: Path = CACHE_DIR) -> Path:
    return Path(cache_dir) / f"{name}-{ENCODERS[name].revision[:12]}.npz"


def message_digest(messages: pd.DataFrame) -> str:
    return hashlib.sha256("\x1e".join(messages["messages"].tolist()).encode("utf-8")).hexdigest()


def _read_cache(messages: pd.DataFrame, name: str, cache_dir: Path) -> dict | None:
    path = cache_path(name, cache_dir)
    if not path.exists():
        return None
    required = {"schema_version", "encoder_revision", "text_sha256", "vectors", "game_id",
                "absolute_message_index", "token_lengths", "max_sequence_length", "truncated"}
    try:
        with np.load(path, allow_pickle=False) as cached:
            if not required <= set(cached.files):
                return None   # 旧缓存缺少截断／身份信息，不能默默当作完整有效观测
            data = {k: cached[k] for k in cached.files}
        if (int(data["schema_version"]) != CACHE_VERSION
                or str(data["encoder_revision"]) != ENCODERS[name].revision
                or str(data["text_sha256"]) != message_digest(messages)):
            return None
        for key in ("game_id", "absolute_message_index"):
            if not np.array_equal(data[key], messages[key].to_numpy()):
                return None
        n = len(messages)
        if data["vectors"].shape != (n, 768) or data["token_lengths"].shape != (n,) or data["truncated"].shape != (n,):
            return None
        if int(data["max_sequence_length"]) <= 0 or (data["token_lengths"] < 0).any():
            return None
        if not np.array_equal(data["truncated"], data["token_lengths"] > int(data["max_sequence_length"])):
            return None
        data["valid"] = np.isfinite(data["vectors"]).all(1) & ~data["truncated"].astype(bool)
        return data
    except (OSError, ValueError, KeyError):
        return None


def cached_metadata(messages: pd.DataFrame, name: str, cache_dir: Path = CACHE_DIR) -> dict:
    """读取经身份、原文、版本和形状核查的状态；截断消息不作为完整观测。"""
    data = _read_cache(messages, name, cache_dir)
    if data is None:
        raise ValueError("没有匹配且带完整状态的缓存；请编码消息或运行 restore_legacy_artifacts.py")
    path = cache_path(name, cache_dir)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return {"valid": data["valid"], "truncated": data["truncated"], "token_lengths": data["token_lengths"],
            "provenance": {"encoder": ENCODERS[name].repo_id, "revision": ENCODERS[name].revision,
                           "text_sha256": str(data["text_sha256"]), "cache_sha256": digest.hexdigest(),
                           "cache_schema": CACHE_VERSION, "valid_messages": int(data["valid"].sum()),
                           "truncated_messages": int(data["truncated"].sum())}}


def load_encoder(name: str, device: str = "cpu") -> SentenceTransformer:
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError("没有匹配的向量缓存；编码新消息需要 uv sync --extra embed。也可先恢复历史向量缓存。") from exc

    spec = ENCODERS[name]
    # StyleDistance 以 bfloat16 保存，默认会按 bfloat16 加载；统一用 float32
    return SentenceTransformer(spec.repo_id, revision=spec.revision, device=device, trust_remote_code=False,
                               model_kwargs={"dtype": torch.float32})


def encode(texts: Sequence[str], encoder: SentenceTransformer, batch_size: int = 32,
           show_progress_bar: bool = False) -> np.ndarray:
    """返回 (len(texts), 768) 的 float32 单位向量。超出模型最大长度的文本会被截断并给出警告。"""
    texts = list(texts)
    lengths = [len(ids) for ids in encoder.tokenizer(texts)["input_ids"]]
    truncated = sum(n > encoder.max_seq_length for n in lengths)
    if truncated:
        warnings.warn(f"{truncated} 条文本超过 {encoder.max_seq_length} 个 token，已截断", stacklevel=2)
    vectors = encoder.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=show_progress_bar)
    return vectors.astype(np.float32)


def encode_messages(messages: pd.DataFrame, name: str, cache_dir: Path = CACHE_DIR,
                    batch_size: int = 32, show_progress_bar: bool = True) -> np.ndarray:
    """编码整张消息表，行与消息表一一对应。

    结果缓存在 ``cache_dir/{name}-{版本前 12 位}.npz``；缓存只在消息原文完全相同时复用。
    """
    texts = messages["messages"].tolist()
    cached = _read_cache(messages, name, cache_dir)
    if cached is not None:
        return cached["vectors"]
    encoder = load_encoder(name)
    lengths = np.array([len(ids) for ids in encoder.tokenizer(texts)["input_ids"]])
    vectors = encode(texts, encoder, batch_size=batch_size, show_progress_bar=show_progress_bar)
    path = cache_path(name, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, vectors=vectors, text_sha256=np.array(message_digest(messages)),
                        schema_version=CACHE_VERSION, encoder_revision=ENCODERS[name].revision,
                        token_lengths=lengths, max_sequence_length=encoder.max_seq_length,
                        truncated=lengths > encoder.max_seq_length,
                        game_id=messages["game_id"].to_numpy(),
                        absolute_message_index=messages["absolute_message_index"].to_numpy())
    return vectors


def centroid(vectors: np.ndarray) -> tuple[np.ndarray | None, float | None]:
    """多条消息的等权平均，返回 (单位化的中心, 合向量长度)。

    合向量长度在 0 到 1 之间，反映这些向量方向的集中程度，不是置信度。没有消息时返回 (None, None)。
    """
    vectors = np.asarray(vectors)
    if len(vectors) == 0:
        return None, None
    mean = vectors.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    return (mean / norm if norm > 1e-12 else None), norm
