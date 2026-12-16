"""Beyond the Dyad 的核心代码。

- ``diplomacy``：读取原始 Diplomacy JSONL，展开成一行一条消息的表；
- ``enron``：读取 Enron 邮件归档，整理成双向私信表，清理正文并遮盖
  网址、邮箱和数字；
- ``corpus``：两份语料的统一消息表（世界、收发双方、时间、时段、
  语境、话题、原文与遮盖文本）和学习者；
- ``masking``：把 Diplomacy 的游戏内容替换成类别标记；
- ``features``：18 项可解释风格特征（命中次数与适用机会）；
- ``forms``：Diplomacy 的 forms20：作者文本、20 项词形与形式计数和
  编码器的输入文本；
- ``measurement``：风格观测的覆盖、分半信度、发信人层面的一致和个体
  识别；
- ``descriptives``：语料与收发结构的描述统计；
- ``rewrites``：配对改写的测量验证；
- ``embeddings``：编码器组件、向量缓存、主成分分析与向量分析；
- ``cognitive``：层级学习者的观测、回放、估计、行为特征与生成
  数据。
"""
