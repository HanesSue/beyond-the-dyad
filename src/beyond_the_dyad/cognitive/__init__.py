"""层级学习者：观测、回放、估计、行为特征与模拟。

- ``observations``：消息 → 标准化风格 x 与观测噪声 r；
- ``learner``：以总先验方差 V 和先验相关 c 参数化的高斯后验与
  迁移系数；
- ``replay``：按局内顺序回放，把收发结构记成稀疏矩阵，任何风格值
  都经一次稀疏乘法得到每个观测的证据；
- ``estimation``：基线、V、c_env、四种控制设置下的产出方程、c 的
  剖面、整局重抽样与留一局预测；
- ``signatures``：行为特征的统计量；
- ``simulation``：在真实收发结构上用已知参数生成数据，可加入发信人
  自身的短程波动。

模型定义见 ``docs/03-methods.zh.md``。
"""

from . import (
    estimation,
    learner,
    observations,
    replay,
    signatures,
    simulation,
)

__all__ = [
    "estimation",
    "learner",
    "observations",
    "replay",
    "signatures",
    "simulation",
]
