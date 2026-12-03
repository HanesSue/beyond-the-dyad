# 风格测量实验

每个脚本独立运行，测量调用核心包 `beyond_the_dyad`；脚本本身不属于核心包。

```sh
uv sync --extra embed                                   # 大多数实验需要风格向量
uv run python project/experiments/style_challenge.py    # 在仓库根目录运行
```

结果写到 `project/outputs/<实验名>/`，这个目录被 Git 忽略。特征一律用 v1 规则；三元组距离只用三条文本共同有效的特征。各项试测的讨论和早期结果见 [docs/style-measurement-log/](../docs/style-measurement-log/README.md)。

| 脚本 | 做什么 | 材料 | 依赖 | 相关记录 |
| --- | --- | --- | --- | --- |
| `style_probe.py` | 三种表示在 16 组开发三元组上比较风格改动与内容改动的距离；60 条真实消息的特征覆盖和最近邻 | `style_probe_triplets.json` | embed | 07 |
| `style_challenge.py` | 36 组共同对照：20 组主比较、36 组目标坐标诊断、错误分析 | `style_challenge_triplets.json` | embed | 12–14 |
| `request_review.py` | F07：组员对 10 条消息的请求判断与规则候选的对照 | `request_review_001.json` | — | 09、10 |
| `feature_audit.py` | F07、F12、F18 在 60 条消息上的人工核查清单 | — | — | 11 |
| `style_reliability.py` | 两局里同一阶段单元的分半一致性、参照比较、先后两半、干扰变量分解，附总览图 | — | embed | 16 |
| `corpus_support.py` | 全语料的特征支持量、历史支持、同阶段一致性和一个示例目标 | — | 向量部分需 embed | 18、19 |
| `convokit_probe.py` | ConvoKit 礼貌策略和功能词标记的共同对照、一致性与长度关联（ConvoKit 已退出候选） | `style_challenge_triplets.json` | convokit | 17 |

- `_shared.py`、`_consistency.py` 是这些脚本共用的工具，测试在 `project/tests/test_experiment_helpers.py`。
- `materials/` 是人工材料，随 git 保存：组员审阅过的三元组、F07 的人工判断和补充说明。修改材料要记下是谁、在什么时候、为什么改。
- 60 条真实消息每次运行时按固定种子重新抽样：每局 5 条，按长度分层。
- 需要 embed 的实验第一次运行会下载两个编码器（各约 500 MB）。`style_reliability.py` 和 `corpus_support.py` 会编码全部消息，结果缓存在 `.cache/embeddings/`。
