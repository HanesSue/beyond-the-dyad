"""认知模型：层级学习者、W/R/T 设计上的 13 个候选机制，个人历史
截断与社会输入增量预测两项实验，以及趋同斜率的玩家内分解和来源与
总体均值方向相反时的预测比较。
"""

from . import (
    estimation,
    evaluation,
    fitting,
    history,
    history_social,
    learner,
    mechanisms,
    observations,
    replay,
    signatures,
    simulation,
    social,
    streams,
    windows,
    within_opposition,
)

__all__ = [
    "estimation",
    "evaluation",
    "fitting",
    "history",
    "history_social",
    "learner",
    "mechanisms",
    "observations",
    "replay",
    "signatures",
    "simulation",
    "social",
    "streams",
    "windows",
    "within_opposition",
]
