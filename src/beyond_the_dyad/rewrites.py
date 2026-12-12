"""配对改写：检验风格特征是否随表达改变、而不随内容改变。

从学习者发出的消息中随机抽取，由固定版本的指令模型对原文做三种
改写：

- ``content``：换成另一件事务（Diplomacy 是另一件游戏事务，Enron 是
  另一件工作事务），保持原来的写法；
- ``formal`` 与 ``casual``：内容不变，分别改成正式和随意的语域。

改写和原文一样按语料的规则遮盖（``corpus.mask``）后再提取特征。
一项特征若测量的是表达，正式与随意两版之间的差应当大于原文与换
内容版本之间的差，且原文与换内容版本的取值高度相关。语义编码器
（MPNet）和风格编码器（CISR）的余弦相似度用作操纵检查：换内容的
版本语义相似度应当最低，正式与随意两版风格相似度应当最低。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch

from . import corpus, features
from .embeddings import load_encoder

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
KINDS = ("content", "formal", "casual")
MIN_WORDS, MAX_WORDS = 15, 150

# 每份语料的消息类型、可以替换的事务和不算改内容的替换
GENRES = {
    "diplomacy": (
        "message from an online game of Diplomacy",
        "proposal, request, question or piece of news",
        "names of countries, territories or units",
    ),
    "enron": (
        "work email",
        "request, question, arrangement or piece of news",
        "names, dates, numbers or company terms",
    ),
}
STYLE = (
    "Keep the writing style exactly as it is: the same tone, pronouns, "
    "hedges, politeness, punctuation, capitalization, contractions, "
    "emoticons, slang and typos. Do not add emoji, emoticons, laughter "
    "or punctuation that the original does not have. Keep about the same "
    "length. Output only the rewritten message."
)


def instruction(name: str, kind: str) -> str:
    genre, matters, details = GENRES[name]
    return {
        "content": (
            f"Rewrite the following {genre} so that it says something "
            f"different: a different {matters}, not only different "
            f"{details}. {STYLE}"
        ),
        "formal": (
            f"Rewrite the following {genre} in a formal, careful register: "
            "complete sentences, standard capitalization and punctuation, "
            "no contractions, no slang, laughter or emoticons. Keep the "
            "content exactly the same. Output only the rewritten message."
        ),
        "casual": (
            f"Rewrite the following {genre} in a casual texting register: "
            "lowercase, contractions, relaxed punctuation, slang, laughter "
            "or emoticons where natural. Keep the content exactly the "
            "same. Output only the rewritten message."
        ),
    }[kind]


def sample(data: corpus.Corpus, n: int, seed: int) -> pd.DataFrame:
    """随机抽 ``n`` 条学习者发出的、遮盖后有 15–150 个分析词的消息。"""
    m = data.messages
    words = np.array([len(features.analysis_words(t)) for t in m["masked"]])
    learner = [
        key in data.learners
        for key in zip(m["world"], m["sender"], strict=True)
    ]
    pool = m[(words >= MIN_WORDS) & (words <= MAX_WORDS) & learner]
    return pool.sample(n, random_state=seed).reset_index()


class Rewriter:
    """固定版本的指令模型，贪心解码；``name`` 选语料的改写指令。"""

    def __init__(self, name: str, device: str = "cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL, revision=REVISION, padding_side="left"
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16
        ).to(device)
        self.device = device
        self.name = name

    def rewrite(
        self, texts: Sequence[str], kind: str, batch_size: int = 16
    ) -> list[str]:
        out = [""] * len(texts)
        order = np.argsort([len(t) for t in texts])
        for start in range(0, len(texts), batch_size):
            rows = order[start : start + batch_size]
            prompts = [
                self.tokenizer.apply_chat_template(
                    [
                        {
                            "role": "user",
                            "content": f"{instruction(self.name, kind)}"
                            f"\n\nMessage:\n{texts[i]}",
                        }
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for i in rows
            ]
            batch = self.tokenizer(
                prompts, return_tensors="pt", padding=True
            ).to(self.device)
            longest = max(
                len(self.tokenizer(texts[i]).input_ids) for i in rows
            )
            with torch.no_grad():
                tokens = self.model.generate(
                    **batch,
                    max_new_tokens=2 * longest + 32,
                    do_sample=False,
                )
            decoded = self.tokenizer.batch_decode(
                tokens[:, batch.input_ids.shape[1] :],
                skip_special_tokens=True,
            )
            for i, text in zip(rows, decoded, strict=True):
                out[i] = text.strip()
        return out


def rates(name: str, texts: Sequence[str]) -> np.ndarray:
    """遮盖后的 18 项特征比率 c/n，没有机会时为 NaN。"""
    counts, opportunities = features.extract_many(corpus.mask(name, texts))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(opportunities > 0, counts / opportunities, np.nan)


def _mean_abs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.nanmean(np.abs(a - b), axis=0)


def _correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = []
    for k in range(a.shape[1]):
        ok = np.isfinite(a[:, k]) & np.isfinite(b[:, k])
        out.append(np.corrcoef(a[ok, k], b[ok, k])[0, 1])
    return np.array(out)


def validation(original: np.ndarray, rewritten: dict) -> pd.DataFrame:
    """逐特征比较内容改动与表达改动造成的变化。

    ``original`` 与 ``rewritten[kind]`` 都是 (消息数, 18) 的比率。变化
    以原文比率的标准差为单位：``content_change`` 是原文与换内容
    版本之差的平均绝对值，``style_change`` 是正式与随意两版之差的
    平均绝对值，``casual_minus_formal`` 是带符号的平均差；
    ``content_r`` 是原文与换内容版本之间的相关。
    """
    scale = np.nanstd(original, axis=0)
    content, formal, casual = (rewritten[k] for k in KINDS)
    table = pd.DataFrame(
        {
            "feature": features.FEATURE_IDS,
            "content_change": _mean_abs(original, content) / scale,
            "style_change": _mean_abs(casual, formal) / scale,
            "casual_minus_formal": np.nanmean(casual - formal, axis=0) / scale,
            "content_r": _correlation(original, content),
            "coverage": np.isfinite(original).mean(0),
        }
    )
    table["ratio"] = table["style_change"] / table["content_change"]
    return table


PAIRS = (
    ("original", "content"),
    ("original", "formal"),
    ("original", "casual"),
    ("formal", "casual"),
)


def similarities(name: str, versions: dict, device: str = "cuda") -> dict:
    """操纵检查：各对版本之间的平均余弦相似度。

    ``versions`` 把 ``original`` 和三种改写映射到文本列表。MPNet 用
    原文度量语义，CISR 用遮盖后的文本度量风格。
    """
    out = {}
    for encoder_name, masked in (("mpnet", False), ("cisr", True)):
        encoder = load_encoder(encoder_name, device)
        vectors = {
            k: encoder.encode(
                corpus.mask(name, v) if masked else v, batch_size=64
            )
            for k, v in versions.items()
        }
        for a, b in PAIRS:
            cosine = (vectors[a] * vectors[b]).sum(1)
            out[f"{encoder_name}_{a}_{b}"] = float(cosine.mean())
    return out
