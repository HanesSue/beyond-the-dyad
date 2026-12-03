# 研究过程记录

2026 年 11 月 30 日至 12 月 2 日风格测量和认知模型设计的计划、讨论、试测和核查记录，按时间顺序编号；正文里“见 07”“见 14”这类引用即指这些编号。06（特征定义）和 22（认知模型设计）是现行文档，在上级目录。

这些是历史记录，现行方案以上级目录的文档为准：

- [2026-12-02 仓库整理核查](2026-12-02-reorganization-audit.zh.md)：新旧路径、数值等价、已补回的来源链／缓存兼容／Notebook保存、历史产物恢复及实际验证；不改变组员研究决定。

- 文中的“用户”指 Luis Zhang，记录的是那一轮的决定。
- 文中引用的代码、数据和结果链接到 commit `e351b87`；认知模型最初的代码、notebook、代码指南（23）和结果在 commit `21b21e7`。
- 对应的实验脚本在 [project/experiments/](../../experiments/README.md)；重跑的数字不一定与文中完全相同。
- 18、19 描述的全语料观测数据和 `store.py` 接口已由核心包 `beyond_the_dyad` 取代，用法见根目录的 [README](../../../README.md)。05 的 S023 描述的独立虚拟环境、主 notebook 和 `project/results/` 已由 [cognitive_model/](../../experiments/cognitive_model/README.md) 取代，在 uv 环境里运行。

| 文档 | 内容 | 对应的实验 |
| --- | --- | --- |
| [04 风格建模阶段计划](04-style-modeling-plan.zh.md) | 按优先级安排测量定义、特征核查、验证集、短文本不确定性、预训练表征对照及模型衔接 | |
| [05 风格建模逐步讨论记录](05-style-modeling-worklog.zh.md) | 每步的依据、建议、决定和实施记录 | |
| [07 三种风格表示试测结果](07-style-probe-results.zh.md) | 16 组开发三元组与 60 条真实消息的结果、覆盖缺口、误报 | `style_probe.py` |
| [08 首轮试测后的推进建议](08-next-measurement-steps.zh.md) | 暂不新增特征；核查真实计数与分母、独立对照及多消息测量稳定性 | |
| [09 F07 第一轮十条真实消息审阅](09-request-review-001.zh.md) | 审阅材料：原文、中文翻译与此前语境 | `request_review.py` |
| [10 F07 首轮审阅对照与定义讨论](10-request-review-001-discussion.zh.md) | 组员的原判断及补充说明；请求计数与边界的讨论 | `request_review.py` |
| [11 复杂特征批量核查](11-complex-feature-audit.zh.md) | 60 条消息上 F07/F12/F18 的核查、缩约分母与条件用法诊断 | `feature_audit.py` |
| [12 v1 候选与新共同对照](12-baseline-v1-and-challenge.zh.md) | F07/F12 的 v1 修正，以及 36 组新对照材料的准备 | 核心包 `features.py`、`style_challenge.py` |
| [13 新共同对照材料](13-style-challenge-review.zh.md) | 准备时冻结的 36 组材料 | `materials/style_challenge_triplets.json` |
| [14 共同对照评分结果](14-challenge-scoring-results.zh.md) | 20 组主比较、36 组目标诊断、失败例 | `style_challenge.py` |
| [15 当前进度与研究用途](15-progress-and-research-use.zh.md) | 12 月 1 日的进度快照 | |
| [16 真实消息可靠性试测](16-real-message-reliability.zh.md) | 两局 5,920 条消息的支持量、分半一致性、嵌入几何、长度／阶段关联 | `style_reliability.py` |
| [17 ConvoKit 适用性与试测](17-convokit-evaluation.zh.md) | 官方模块及 21／18／8 维比较；ConvoKit 已退出候选 | `convokit_probe.py` |
| [18 完整风格观测交付](18-style-observation-handoff.zh.md) | 全语料观测数据与读取接口 | 核心包、`corpus_support.py` |
| [19 风格建模直观说明](19-style-modeling-quick-guide.zh.md) | 用真实消息说明观测数据包含什么 | 核心包、`corpus_support.py` |
| [20 双层贝叶斯模型草案](20-two-level-bayesian-model-draft.zh.md) | 共享层与伙伴层的结构、参数和手算例子；实现以 22 为准 | `cognitive_model/` |
| [21 真实交流的覆盖缺口](21-real-conversation-model-coverage.zh.md) | 语境与信息内容、本人表达延续、即时回应、产出读取、近期性和社会因素，以及扩展的优先级 | `cognitive_model/` |
