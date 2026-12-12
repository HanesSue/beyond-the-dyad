"""Beyond the Dyad 的核心代码。

- ``diplomacy``：读取原始 Diplomacy JSONL，展开成一行一条消息的表；
- ``exposure``：每条消息发出之前，发信人收到和发出过哪些消息；
- ``masking``：把游戏内容替换成类别标记；
- ``features``：18 项可解释风格特征（命中次数与适用机会）；
- ``descriptives``：语料与经历结构的描述统计；
- ``embeddings``：编码器组件、向量缓存、主成分分析与向量分析；
- ``cognitive``：层级学习者的观测、回放、估计、行为特征与参数
  恢复。
"""
