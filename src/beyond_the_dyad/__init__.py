"""Beyond the Dyad 的核心代码。

- ``diplomacy``：读取原始 Diplomacy JSONL，展开成一行一条消息的表。
- ``exposure``：每条消息发出之前，发信人收到和发出过哪些消息。
- ``features``：18 项可解释风格特征（命中次数与适用机会）。
- ``embeddings``：CISR／StyleDistance 风格向量。
- ``cognitive``：认知模型：顺序回放、参数拟合、留出比较与模型恢复。

各模块按需导入，例如 ``from beyond_the_dyad.features import extract``。
"""
