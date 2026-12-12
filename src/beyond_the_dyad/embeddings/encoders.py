"""编码器组件：每个模型一个，统一成 ``encode(texts) -> (n, d)``。

- ``cisr``：AnnaWegmann/Style-Embedding，同作者对比、按会话控制
  内容，768 维；
- ``styledistance``：StyleDistance/styledistance，内容相同、风格
  受控的合成改写，768 维；
- ``luar``：rrivera1849/LUAR-MUD，Reddit 作者集合的作者表征，
  512 维；
- ``mpnet``：sentence-transformers/all-mpnet-base-v2，语义相似，
  作内容对照，768 维。

全部按固定提交号加载，float32，不微调，输出 L2 归一化。``cisr``、
``styledistance`` 和 ``mpnet`` 以 sentence-transformers 格式发布，用
官方的 ``SentenceTransformer`` 加载。LUAR 的官方实现需要
``trust_remote_code``；单条消息作为长度为 1 的 episode 时，它的
episode 注意力和最大池化都是恒等映射，所以这里直接用固定版本的
权重实现“RoBERTa 均值池化 + 线性层”，不执行远程代码。
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    repo_id: str
    revision: str  # HuggingFace 提交号
    kind: str  # style／authorship／semantic
    dimension: int
    max_tokens: int  # 单条输入的最大 token 数（含特殊标记），超出截断


ENCODERS: dict[str, EncoderSpec] = {
    spec.name: spec
    for spec in (
        EncoderSpec(
            "cisr",
            "AnnaWegmann/Style-Embedding",
            "d7d0f5ca829316a8f5695e49dfce80b86db5e76c",
            "style",
            768,
            512,
        ),
        EncoderSpec(
            "styledistance",
            "StyleDistance/styledistance",
            "b7df5f0b0480773c097ba3121d83ca32b71015ca",
            "style",
            768,
            512,
        ),
        EncoderSpec(
            "luar",
            "rrivera1849/LUAR-MUD",
            "f1db50251805ed69b43cf4f72ea2f0e231f36a1c",
            "authorship",
            512,
            512,
        ),
        EncoderSpec(
            "mpnet",
            "sentence-transformers/all-mpnet-base-v2",
            "e8c3b32edf5434bc2275fc9bab85f82640a19130",
            "semantic",
            768,
            384,
        ),
    )
}


class Encoder:
    """一个已加载的编码器。

    子类提供 ``token_lengths`` 和 ``_encode``。
    """

    def __init__(self, spec: EncoderSpec, device: str = "cpu"):
        self.spec = spec
        self.device = device

    @property
    def max_length(self) -> int:
        return self.spec.max_tokens

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        progress: bool = False,
    ) -> np.ndarray:
        """返回 (len(texts), d) 的 float32 单位向量。

        超出模型最大长度的文本会被截断并给出警告。
        """
        texts = list(texts)
        truncated = sum(n > self.max_length for n in self.token_lengths(texts))
        if truncated:
            warnings.warn(
                f"{self.spec.name}：{truncated} 条文本超过 "
                f"{self.max_length} 个 token，已截断",
                stacklevel=2,
            )
        vectors = self._encode(texts, batch_size, progress)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return (vectors / norms).astype(np.float32)


class SentenceTransformerEncoder(Encoder):
    def __init__(self, spec: EncoderSpec, device: str = "cpu"):
        super().__init__(spec, device)
        import torch
        from sentence_transformers import SentenceTransformer

        # StyleDistance 以 bfloat16 保存，默认会按 bfloat16 加载；
        # 统一用 float32
        self.model = SentenceTransformer(
            spec.repo_id,
            revision=spec.revision,
            device=device,
            trust_remote_code=False,
            model_kwargs={"dtype": torch.float32},
        )

    def token_lengths(self, texts):
        return [len(ids) for ids in self.model.tokenizer(texts)["input_ids"]]

    def _encode(self, texts, batch_size, progress):
        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=progress,
        )


class LuarEncoder(Encoder):
    """LUAR-MUD 的单条消息版本：RoBERTa 均值池化后接线性层。"""

    def __init__(self, spec: EncoderSpec, device: str = "cpu"):
        super().__init__(spec, device)
        import json

        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        def download(filename):
            return hf_hub_download(
                spec.repo_id, filename, revision=spec.revision
            )

        with open(download("config.json"), encoding="utf-8") as f:
            config = json.load(f)
        backbone = AutoConfig.for_model(**config["backbone_config"])
        self.tokenizer = AutoTokenizer.from_pretrained(
            spec.repo_id, revision=spec.revision
        )
        self.transformer = AutoModel.from_config(backbone)
        self.linear = torch.nn.Linear(
            backbone.hidden_size, config["embedding_size"]
        )
        weights = load_file(download("model.safetensors"))
        prefix = "transformer."
        self.transformer.load_state_dict(
            {
                k[len(prefix) :]: v
                for k, v in weights.items()
                if k.startswith(prefix)
            }
        )
        self.linear.load_state_dict(
            {
                "weight": weights["linear.weight"],
                "bias": weights["linear.bias"],
            }
        )
        self.transformer.to(device).eval()
        self.linear.to(device).eval()
        self._torch = torch

    def token_lengths(self, texts):
        return [len(ids) for ids in self.tokenizer(texts)["input_ids"]]

    def _encode(self, texts, batch_size, progress):
        torch = self._torch
        order = np.argsort([len(t) for t in texts])
        out = np.empty((len(texts), self.spec.dimension), dtype=np.float32)
        batches = range(0, len(texts), batch_size)
        if progress:
            from tqdm import tqdm

            batches = tqdm(batches, desc=self.spec.name)
        with torch.inference_mode():
            for start in batches:
                rows = order[start : start + batch_size]
                batch = self.tokenizer(
                    [texts[i] for i in rows],
                    max_length=self.max_length,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.transformer(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out[rows] = self.linear(pooled).cpu().numpy()
        return out


def token_lengths(name: str, texts: Sequence[str]) -> np.ndarray:
    """每条文本的 token 数（含首尾特殊标记），只加载分词器。"""
    from transformers import AutoTokenizer

    spec = ENCODERS[name]
    tokenizer = AutoTokenizer.from_pretrained(
        spec.repo_id, revision=spec.revision
    )
    return np.array([len(ids) for ids in tokenizer(list(texts))["input_ids"]])


def load(name: str, device: str = "cpu") -> Encoder:
    """按名称加载编码器；第一次使用时下载到 HuggingFace 缓存。"""
    spec = ENCODERS[name]
    if name == "luar":
        return LuarEncoder(spec, device)
    return SentenceTransformerEncoder(spec, device)
