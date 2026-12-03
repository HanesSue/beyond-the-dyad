"""观测数据与每一折的变换。

消息表和风格向量都从核心包取。投影（PCA）、坐标尺度和公共阶段映射只用训练局拟合，
再原样用到留出局。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from beyond_the_dyad import embeddings
from beyond_the_dyad.diplomacy import Processor

from .config import ExperimentConfig


@dataclass
class Observations:
    messages: pd.DataFrame      # Processor().load() 的消息表，按局和局内顺序排列
    vectors: np.ndarray         # (n, 768)，行与 messages 对应
    valid: np.ndarray           # 向量可用的消息；不可用的消息仍保留在事件顺序里
    provenance: dict = field(default_factory=dict)

    @property
    def games(self) -> list[int]:
        return sorted(self.messages["game_id"].unique().tolist())


def load_observations(representation: str) -> Observations:
    processor = Processor()
    messages = processor.load()
    vectors = embeddings.encode_messages(messages, representation).astype(np.float64)
    status = embeddings.cached_metadata(messages, representation)
    raw = {f"{split}.jsonl": hashlib.sha256((processor.data_dir / f"{split}.jsonl").read_bytes()).hexdigest()
           for split in ("train", "validation", "test")}
    return Observations(messages, vectors, status["valid"], status["provenance"] | {"raw_sha256": raw})


def public_context(messages: pd.DataFrame, config: ExperimentConfig) -> np.ndarray:
    """每条消息发出前就公开的阶段变量，列按 ``config.environment_features`` 排列。"""
    year = messages["years"].to_numpy(dtype=float) - config.calendar_origin_year
    season = messages["seasons"].to_numpy()
    columns = {
        "year": year,
        "year_squared": year**2,
        "fall": (season == "Fall").astype(float),
        "winter": (season == "Winter").astype(float),
    }
    if not config.environment_features:
        return np.empty((len(messages), 0))
    return np.column_stack([columns[name] for name in config.environment_features])


@dataclass
class PreparedFold:
    observations: Observations
    train_games: tuple[int, ...]
    test_games: tuple[int, ...]
    transformed: np.ndarray             # (n, K) 投影并按训练局尺度标准化后的风格 z；不可用的行为 NaN
    residuals: np.ndarray               # z 减去环境分量；收信和发信都用这一口径
    environment: np.ndarray             # (n, K) 公共阶段分量 E
    projection: PCA
    projection_scale: np.ndarray
    context_mean: np.ndarray
    context_scale: np.ndarray
    context_coefficients: np.ndarray    # 环境映射 C 的后验均值，(1 + 阶段变量数, K)
    context_covariance: np.ndarray


def prepare_fold(observations: Observations, train_games, test_games,
                 config: ExperimentConfig) -> PreparedFold:
    train_games, test_games = tuple(sorted(train_games)), tuple(sorted(test_games))
    if not train_games or not test_games or set(train_games) & set(test_games):
        raise ValueError("训练局和留出局都不能为空，也不能重叠")
    if (set(train_games) | set(test_games)) - set(observations.games):
        raise ValueError("语料里没有这一局")
    messages, valid = observations.messages, observations.valid
    train = messages["game_id"].isin(train_games).to_numpy() & valid
    if train.sum() <= config.n_components:
        raise ValueError("训练局的可用消息少于 PCA 维数")

    pca = PCA(n_components=config.n_components, svd_solver="randomized", random_state=config.random_seed)
    train_z = pca.fit_transform(observations.vectors[train])
    scale = train_z.std(0, ddof=0)
    if np.any(scale < 1e-10):
        raise ValueError("有投影坐标在训练局里没有变化，请减小 n_components")
    z = np.full((len(messages), config.n_components), np.nan)
    z[valid] = pca.transform(observations.vectors[valid]) / scale

    context = public_context(messages, config)
    mean = context[train].mean(0)
    context_scale = context[train].std(0)
    context_scale = np.where(context_scale > 1e-10, context_scale, 1.0)
    q = np.column_stack([np.ones(len(context)), (context - mean) / context_scale])
    if config.include_environment:
        # 每个坐标一个零中心高斯先验的线性回归，取后验均值
        precision = np.eye(q.shape[1]) / config.environment_prior_sd**2
        a = precision + q[train].T @ q[train] / config.environment_noise_sd**2
        covariance = np.linalg.inv(a)
        coefficients = np.linalg.solve(a, q[train].T @ z[train] / config.environment_noise_sd**2)
        environment = q @ coefficients
    else:
        covariance = np.eye(q.shape[1]) * config.environment_prior_sd**2
        coefficients = np.zeros((q.shape[1], config.n_components))
        environment = np.zeros_like(z)
    return PreparedFold(observations, train_games, test_games, z, z - environment, environment,
                        pca, scale, mean, context_scale, coefficients, covariance)
