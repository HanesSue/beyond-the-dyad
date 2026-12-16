"""消息向量组件，与认知模型解耦。

- ``encoders``：每个编码器一个组件（CISR、StyleDistance、LUAR、
  MPNet），统一的 ``encode(texts)``；
- ``store``：全语料向量的计算、缓存、读取和导出，文本可以是原文、
  ``masking`` 遮盖后的版本或 forms20 的作者文本；
- ``reduction``：主成分分析、谱和平行分析；
- ``analysis``：主成分与可解释特征、说话人、阶段和内容的对应，
  线性探针，遮盖前后的比较。
"""

from .encoders import ENCODERS, EncoderSpec, token_lengths
from .encoders import load as load_encoder
from .reduction import Reduction, fit_pca, parallel_analysis, spectrum
from .store import (
    CACHE_DIR,
    TEXT_VARIANTS,
    EmbeddingSet,
    author_rows,
    cache_path,
    load,
    texts,
)

__all__ = [
    "CACHE_DIR",
    "ENCODERS",
    "TEXT_VARIANTS",
    "EmbeddingSet",
    "EncoderSpec",
    "Reduction",
    "author_rows",
    "cache_path",
    "fit_pca",
    "load",
    "load_encoder",
    "parallel_analysis",
    "spectrum",
    "texts",
    "token_lengths",
]
