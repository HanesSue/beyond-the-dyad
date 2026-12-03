# 修正版候选、同样本比较与新共同对照

**日期：2026 年 12 月 1 日**

**状态：本篇记录候选修正与表示准备；用户后续已整批通过 36 组材料，评分与缺口分析见 [14](14-challenge-scoring-results.zh.md)。**

## 1 本轮授权和范围

用户确认“没问题，继续开展下一步”，授权按上一轮工作包推进。本轮一次完成候选修正、原样本新旧比较、新共同对照准备及本地编码。18 项坐标不变，v0 原代码和结果保留，用户标签及第 1／3 条解释不被改写。

这轮处理的是测量实现，没有检验历史输入导致的风格变化，也没有训练认知模型或微调编码器。

## 2 v1 实际改动

| 坐标 | 候选修正 | 刻意保留的限制 |
| --- | --- | --- |
| F07 | 不再把 do＋主语的疑问结构误入直接祈使分支；补充 talk to me/us 的明确结构候选 | 仍是形式候选比例，没有把用户对 can you 的直接请求判断重写成程序类别；could we、引用、建议、隐含诉求和省略仍待核查 |
| F12 | 排除明确句末／分句末的肯定展开形式机会；保留否定缩约机会 | 不把所有 have 都当可靠助动词选择；不自动补入所有 's／'d；换行本身不保证是分句末尾 |
| F18 | 沿用原定义与规则 | 不通过机械添加 assuming 假装完成条件句识别；新对照继续暴露其覆盖范围 |
| 其他 15 项 | 未改动 | 各自原有核查限制仍有效 |

F07 的分子在代码中仍记录既有情态疑问候选，不能解释为已经识别了所有语境中的间接诉求。用户的语言判断和该结构事实分别保存；尚未统一定义，因此不计算语用分类准确率。

缩约边界依据参考 [Cambridge：Contractions](https://dictionary.cambridge.org/grammar/british-grammar/contractions)，请求形式参考既有 [Danescu-Niculescu-Mizil 等，2013](https://aclanthology.org/P13-1025/)；具体规则是本项目候选实现，不是复现论文完整系统。

## 3 原样本的逐条变化

原批次为 48 条构造文本＋60 条真实消息。先重新计算 v0 并核对冻结结果，再用 v1 对同一批次运行。真实消息中仅以下三个特征值发生变化。

| 消息 | 坐标 | v0 | v1 候选 | 实际含义 |
| --- | --- | --- | --- | --- |
| g5-m177：Talk to me… | F07 | 无机会，缺失 | 0/1 | 补上祈使形式候选；后文隐含合作诉求没有被程序自动判定 |
| g6-m23：Do you want… | F07 | 0/1 | 无机会，缺失 | 去掉因疑问助动词 do 误入直接分支的匹配，不等于证明该消息没有请求 |
| g8-m356：which you have. | F12 | 0/1 | 无机会，缺失 | 不再把不成立的肯定缩约选择当作玩家未缩约 |

其他 16 个坐标在每条记录上逐项一致；原 48 条构造文本的数值均未变。v0 两种编码器向量校验值也保持一致。

| 汇总 | v0 | v1 候选 |
| --- | --- | --- |
| F07 有候选机会的消息 | 4 | 4 |
| F07 总计数／总候选机会 | 2/4 | 2/4 |
| F12 有候选机会的消息 | 26 | 25 |
| F12 总计数／总机会 | 32/46 | 32/45 |
| F18 命中消息／总句子单位 | 16 条／124 | 16 条／124 |

**F07 汇总未变，并不表示没有修正。** 一条误匹配被移除，另一条漏覆盖被补上，必须看消息级差异。F12 比例的变化来自分母修正，不是人的风格变了。

本轮结果说明已处理可定位的实现问题，不提供广义风格识别的总体准确率。

## 4 回归核查

3 组测试覆盖 21 个参数化句例及缺失／范围检查，包括：

- do you 问句与 do the move 祈使句分开；Talk to me 命中，Talk shows 不因首词 talk 被误加为请求。
- 句末肯定展开不当作自由缩约机会；句末 do not／don't 的否定选择仍保留。
- `I have` 换行后接 `been waiting` 仍保留机会，避免把排版换行误认成句界。
- 所有格不记缩约；没有 I 时仍缺失；F18 的原有识别范围未被静默扩大。

实现中曾发现裸换行可能把跨行补语误排除，已在最终候选中修正，再重新计算基线输出。挑战集的输入和编码方式未改变，复用已校验的编码器向量，未重复运行神经网络。测试与数据一致性检查通过不等于已完成独立语言学验证。

## 5 新共同对照：18 项各两组

[完整材料见 13](13-style-challenge-review.zh.md)。共 36 组三元组、108 条文本，使用普通行动与对象变化作为内容竞争，不再主要依靠国家替换。

| 例子 | A 原句 | B 目标变化 | C 内容变化 | 用途 |
| --- | --- | --- | --- | --- |
| F12 缩约 | I don't think the plan is ready. | I do not think the plan is ready. | I don't think the route is safe. | 表达／内容竞争候选 |
| F17 小写 i | Well, i can check the route. | Well, I can check the route. | Well, i can send the orders. | 表达／内容竞争候选 |
| F05 立场 | Perhaps we should defend the harbor. | Certainly we should defend the harbor. | Perhaps we should protect the border. | 目标坐标诊断；承诺强度有意变化 |
| F18 条件 | If the road is clear, we can advance. | The road is clear. We can advance. | If the bridge is safe, we can proceed. | 目标坐标诊断；逻辑关系有意变化 |

其中 16 组涉及代词、否定、立场、问号或条件关系，不能用来证明“语义已排除”；用于相应坐标是否响应预定变化的检查。其余 20 组为表达／内容竞争候选，仍需审查自然度、功能可比性和非目标差异。这是验证任务分工，不把语义敏感风格排除出研究。

基线 v0、v1 与两个冻结编码器都已处理相同文本。每个神经输出为 108×768，零截断；CPU float32、eval、离线本地权重，无微调或文本上传。原模型版本与首轮相同。

本轮将表示准备与评分分开。36 组尚未独立审阅，因此没有将其报告成新的准确率，也没有用这些材料调整 v1 规则。后续应显式报告有效材料、缺失坐标与各组结果，不能让容易的标点例子掩盖复杂表达的失败。[STEL](https://aclanthology.org/2021.emnlp-main.569/) · [内容控制研究](https://aclanthology.org/2022.repl4nlp-1.26/)

## 6 当前各类结果可承担的角色

| 结果 | 当前用途 | 需要满足的下一条件 |
| --- | --- | --- |
| 全部 18 项基线 | 可审计的候选测量和实现参照 | 逐项核查、机会数可靠性及新材料有效性；尚无坐标因本轮被宣布全面有效 |
| F07/F12/F18 等复杂项 | 保留候选、错误类型和人工解释，用于辅助检查 | 语境、语法和分母定义确认；不能只看有输出就直接解释心理状态 |
| CISR／StyleDistance | 冻结表征对照，准备比较更广的差异 | 共同材料审阅、内容竞争与短文本检查；不能默认包含全部隐含意义 |
| 用户十条判断与补充 | 发现定义分歧、提供项目成员解释 | 与统一操作定义衔接；不是新的独立行为实验或自动金标准 |

## 7 文件与复现

- [v1 候选实现](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/experiments/style_probe/baseline_features_v1.py)、[回归测试](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/experiments/style_probe/test_baseline_v1.py)、[同样本比较脚本](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/experiments/style_probe/compare_baseline_versions.py)。
- [同样本比较汇总](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_probe_v1/comparison_summary.json)、[逐条变化](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_probe_v1/changed_rows.jsonl)及[原始 v1 特征输出](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_probe_v1/baseline_details.jsonl)。
- [新材料](https://github.com/HanesSue/beyond-the-dyad/tree/e351b87/project/data/style-probes/challenge-001)、[对应四套表示](https://github.com/HanesSue/beyond-the-dyad/tree/e351b87/project/results/style_challenge_001)及[编码脚本](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/experiments/style_probe/encode_challenge.py)。
- [一致性核查脚本](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/experiments/style_probe/verify_candidate_outputs.py)；完整命令见[实验说明](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/experiments/style_probe/README.md)。

后续用户已确认全部材料通过，评分、目标缺失及反向案例均已完成，见 [14](14-challenge-scoring-results.zh.md)。以上待审阅表述保留为准备阶段记录，不表示当前仍在等待同一项确认。
