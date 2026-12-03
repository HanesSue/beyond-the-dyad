# 共同对照评分：结果、缺口与后续测量路线

**日期：2026 年 12 月 1 日**

**状态：36 组材料已获用户整批通过；评分、目标诊断、失败分析和核查已完成。**

## 1 审阅与评分范围

用户确认：

> 我已经完成了审阅，所有材料均达标通过，可以进行下一步的任务

[审阅通过记录](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/data/style-probes/challenge-001/review-acceptance.json)关联原始材料校验值。它表示项目成员接受这批构造材料，没有推定逐条置信度、模型标签或新增的人类行为数据。原材料、空白模板及准备阶段 manifest 保留为冻结快照；其中的 pending／未评分状态描述准备阶段，当前状态以本记录和评分 manifest 为准。

沿用之前的用途分工：20 组表达／内容竞争用于距离排序，16 组意义敏感材料用于目标坐标诊断。助手先记录[评分协议](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/data/style-probes/challenge-001/scoring-protocol.json)，再计算结果，没有调整特征、模型权重、组权重或材料使分数更高。

## 2 怎样评分

每组 A 为原句，B 为目标变化，C 为内容变化。对同一种表示比较：

$$
\Delta=D(A,B)-D(A,C).
$$

正值表示对该组目标变化的响应大于内容变化；负值则相反。容差固定为 10⁻⁷，单列平局与无法评分。基线使用按原特征组等权的平均绝对频率差；两个编码器使用保存的归一化向量余弦距离。距离绝对大小不用于跨方法排名。

为使缺失处理对等，基线的 A/B 与 A/C 都使用 A、B、C 三者共同有效的相同坐标和相同组权重。目标坐标是否缺失另外报告，不能因为其他坐标恰好将排序排对，就宣布目标提取完整。这是对原先两对各自取有效坐标的评分方式的明确化；没有修改文本提取值。

## 3 二十组表达／内容竞争的结果

| 方法 | 正向排序 | 平局 | 反向排序 | 无法评分 |
| --- | ---: | ---: | ---: | ---: |
| 可解释基线 v0 | 20/20 | 0 | 0 | 0 |
| 可解释基线 v1 候选 | 20/20 | 0 | 0 | 0 |
| CISR | 20/20 | 0 | 0 | 0 |
| StyleDistance | 18/20 | 0 | 2 | 0 |

按目标分组，每组仅两例：

| 组 | v0 | v1 | CISR | StyleDistance |
| --- | ---: | ---: | ---: | ---: |
| F07 请求形式 | 2/2 | 2/2 | 2/2 | 2/2 |
| F08 礼貌标记 | 2/2 | 2/2 | 2/2 | 2/2 |
| F09 表情 | 2/2 | 2/2 | 2/2 | 2/2 |
| F10 句首标记 | 2/2 | 2/2 | 2/2 | 2/2 |
| F11 笑声 | 2/2 | 2/2 | 2/2 | 2/2 |
| F12 缩约 | 2/2 | 2/2 | 2/2 | 2/2 |
| F14 感叹号 | 2/2 | 2/2 | 2/2 | 0/2 |
| F15 省略号 | 2/2 | 2/2 | 2/2 | 2/2 |
| F16 小写句首 | 2/2 | 2/2 | 2/2 | 2/2 |
| F17 小写 i | 2/2 | 2/2 | 2/2 | 2/2 |

这些是项目审阅过的构造样例表现，不称为总体准确率 100%／90%。样例围绕现有形式设计，基线已包含相应词表与规则，因此高分不能证明它覆盖所有自然风格。每组两例也不足以推断普遍差异或统计显著性。

v0 与 v1 的本批排序相同，不代表先前修正无意义：原 60 条消息中的实现错误，和这 36 组新材料，是不同检查对象。

## 4 StyleDistance 的两组反向案例

| ID | A | B | C | D(A,B) | D(A,C) |
| --- | --- | --- | --- | ---: | ---: |
| F14-01 | The northern border is secure! | The northern border is secure. | The coastal route is open! | 0.106871 | 0.235723 |
| F14-02 | We finally secured the bridge! | We finally secured the bridge. | We nearly captured the harbor! | 0.036756 | 0.182924 |

模型对 !→. 有非零响应，但在这两例中，普通内容改写造成的距离更大。因此应说“没有满足本例的相对排序”，不能说它完全看不到感叹号。自然文本的语用差异与命名风格特征也不必完全等同。

保留这两组及全部原分数，不删除失败例，也不在看过结果后更换控制句或调权重。首轮简单材料中 StyleDistance 全部正向，本轮更强内容竞争下则有两例反向，说明单次满分不能确立最终方法。

## 5 基线的满排序分掩盖了一项请求缺失

`challenge-F07-01` 为：

- A：`Could you review the northern plan?`
- B：`Please review the northern plan.`
- C：`Could you inspect the coastal defenses?`

两版基线均未在 B 中提取到请求机会，因为直接候选动词表未覆盖 review。F07 在 A/C 中为 1/1，在 B 中缺失，不能作为完整的请求形式测量。

完整向量仍得到 D(A,B)=0.111111、D(A,C)=0。原因来自其他坐标：

| 坐标 | 改写产生的变化 | 对 A/B 总距离的加权贡献 |
| --- | --- | ---: |
| F03 第二人称 | you 被移除 | 0.011111 |
| F08 礼貌标记 | please 出现 | 0.050000 |
| F13 问号 | ? 改为 . | 0.050000 |

三项合计为 0.111111，F07 本身因共同有效掩码被排除。因此“排序正确”和“请求坐标完整”必须分别检查。本次没有马上给规则加 review，让同一评估例变成修补后的验证结果。

## 6 三十六组的目标坐标诊断

对 v0、v1 分别检查实际命名坐标，而不是从整体距离推断：

- 35 组在 A/B/C 中目标坐标完整，A→B 的变化方向全部符合所设操作。
- 1 组目标不完整，即上述 F07-01；不将其按零填入或计为通过。
- A/C 的目标坐标在 36 组中均有值且相同。这项稳定性只依赖 A/C，不因 B 缺失而被抹去。
- 意义敏感的 16 组仍只用于目标诊断，没有混进 20 组排序总分。

这些结果说明既有形式坐标对这批操作的响应；不代表 F05 的某个频率就等于真实犹豫程度，也不能给 CISR／StyleDistance 的无名坐标套用同样的逐维通过率。

## 7 内容控制仍有非目标变化

评分后的补充分析发现，20 组中有一组在 A/C 间改变了另一个已命名坐标：

- F09-01 A：`I agree with your plan :)`
- F09-01 C：`I approve of this route :)`

表情被保留，但 your 被替换成 this，F03 第二人称频率从 0.20 变为 0。项目成员已接受材料，不意味着所有非目标属性严格不变。该组继续保留在原评分中，单独记录这一限制，不事后排除。

这是评分后的描述性诊断，未改变预先保存的用途划分、指标或结果。未在 18 项中检测到非目标变化，也不等于全部隐式风格已经相同。

## 8 当前可采取的路线

建议以 v1 作为下一阶段可解释参照，以 CISR 作为优先嵌入候选，同时保留 StyleDistance 做对照。依据是本批结果与已知提取限制，尚不宣布通用优胜方法，也不据此删除维度。

**后续进展：** 用户已确认该组合，并授权检查可靠性；两局 5,920 条连续消息的实际结果见 [16](16-real-message-reliability.zh.md)。以下保留从本批评分提出下一步的逻辑。

现在更有价值的工作是检查真实连续消息的测量质量，而不是继续凑一批容易满分的改写：

1. 按游戏、玩家、来源和发送对象组织多条消息，保留 A→P、B→P 与 P→A、P→B，不混成整局平均。
2. 检查短消息合并后，每维机会数、缺失和表示波动如何变化；基线保留分子／分母，嵌入保留个体消息与聚合映射。
3. 在可比游戏阶段下区分测量噪声、内容／长度变化与真实时间变化。暂不拟合“别人如何影响我”的认知参数，也不把平滑后的曲线直接当成迁移证据。

这一步是测量进入历史轨迹的检查，仍遵守此前按来源保留多条历史的研究要求。具体样本和聚合候选作为下一批实施内容，不以哪个参数最容易得到显著迁移来选择。

## 9 文件、复现与核查

- [评分汇总](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_challenge_001_scores/summary.json)、[全部距离](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_challenge_001_scores/all_distances.json)、[逐目标诊断](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_challenge_001_scores/target_coordinate_diagnostics.json)。
- [反向及缺失案例](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_challenge_001_scores/failure_and_missing_cases.json)、[补充错误分析](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_challenge_001_scores/error_analysis.json)。
- [评分脚本](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/experiments/style_probe/score_challenge.py)、[六项评分协议测试](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/experiments/style_probe/test_challenge_scoring.py)、[补充分析脚本](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/experiments/style_probe/analyze_challenge_errors.py)。
- [输入／输出校验值](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_challenge_001_scores/run_manifest.json)与[核查结果](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_challenge_001_scores/verification.json)。

六项测试验证共同掩码、组权重、全缺失、平局容差、A/B 与 A/C 的独立缺失处理和保留无法评分样例。首次实现中 A/C 稳定性曾错误依赖 B 完整性，按协议修正并通过专门测试；此修正不改变四种方法的排序结果。缓存向量校验值保持一致，本轮没有训练、重新编码或修改原提取规则。
