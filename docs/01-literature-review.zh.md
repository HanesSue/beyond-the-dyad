# 文献综述

“风格”在计算文体学、社会语言学、心理语言学、自然语言处理和认知建模中都有使用，建模目标却不同：有的研究测量两段文本的相似性，有的识别作者，有的解释人为什么在接触他人之后改变表达。本综述按方法梳理与本项目相关的研究，以原始论文和正式发表的代表性成果为主。第 1 节界定风格的对象，讨论如何把文本变成可比较的风格表示，是[数据集与处理](02-data.zh.md)的依据；第 2 节讨论经验如何改变表达，是[建模与方法](03-methods.zh.md)的依据；第 3 节讨论在观察数据中区分学习与其他来源的相关，是[实验设计与实验](04-experiments.zh.md)的依据。

## 1. 风格的对象与测量

计算文体学通常用词频、字符序列、句法和篇章特征描述写作方式。Biber 的多维度分析表明，口语与书面语之间的差别由多组共同变化的语言特征刻画，不能压缩为一条“正式—非正式”轴，不同维度可能对应参与性、信息密度等不同功能（[文献 2](https://doi.org/10.1017/CBO9780511621024)；[文献 3](https://doi.org/10.1002/asi.21001)）。具体研究至少要区分下表中的四个对象。它们可以相关，但不能直接互换：擅长识别作者的模型可能主要保留长期稳定的特征，改写礼貌程度的模型可能只学到某个属性，二者能否测量同一个人在几条消息之间的变化需要另行检验。

| 对象 | 例子 | 对应的问题 |
| --- | --- | --- |
| 语域与情境风格（register） | 同一个人在论文中写得正式，在聊天中使用缩写 | 任务和场景如何改变表达 |
| 作者风格（idiolect） | 某人长期偏爱短句、特定标点或词语搭配 | 哪些习惯稳定地区分不同的人 |
| 局部表达选择 | 此次请求采用疑问句还是祈使句 | 相同交流目的下为什么选这种说法 |
| 适应与对齐（alignment） | 听过 A 的表达后，P 更常采用相似形式 | 表达如何随经历变化，影响是否迁移到 B |

风格与内容只能在明确的任务下相对分开。以三句请求为例：A 是“Could you support my move to Belgium?”，B 是“Support my move to Belgium.”，C 是“Could you support my move to Munich?”。A 与 B 请求的行动相近而间接程度不同，A 与 C 句式相同而地点不同；测量请求方式的指标应当感受到 A 与 B 的差异，同时不被地点的变化主导。但 A 与 B 也带来礼貌、权力关系和请求强度上的差异，“保持内容不变”需要说明保持的是命题、交流目的还是交际效果。Jin 等的综述（[文献 1](https://doi.org/10.1162/coli_a_00426)）显示，各任务对风格的定义并不相同。

三种常被称为“风格向量”的量承担不同的工作：

$$
\mathbf z_t=e(u_t),\qquad
\mathbf s_{P,t}=\operatorname{Update}(H_{P,\lt t}),\qquad
u_{\mathrm{new}}\sim p_\psi(u\mid c,\mathbf v).
$$

文本表征 $\mathbf z_t$ 是从已经出现的消息 $u_t$ 提取的测量值；潜在适应状态 $\mathbf s_{P,t}$ 是根据 P 的历史经历推断的当前状态，不等于某一条消息的向量；生成控制量 $\mathbf v$ 让生成器在给定内容 $c$ 时采用某种表达方式。三者可以通过模型连接，但不能因为都是向量，就把测量结果当成人脑中的状态，或把控制大模型的方向当作已经验证的心理维度。本项目只使用前两种：消息的风格观测和学习者的预期。

传统 stylometry 的特征包括字符或词语 n-gram、功能词比例、词汇丰富度、词长、句长、标点、词性序列和句法模式；字符 n-gram 不需要完整的句法分析，常用于作者识别（[文献 3](https://doi.org/10.1002/asi.21001)）。这些维度的分母不一定相同：功能词频率可以按总词数归一化，情态请求更适合在可识别的请求中计算，没有请求的消息不能解释成偏爱直接命令。特征向量能指明变化发生在哪种形式上，代价是研究者必须选择特征，规则也可能误识别语境。词典式分析的代表 LIWC（[文献 22](https://liwc.app/help/psychometrics-manuals)）的类别涵盖功能词及心理、社会和主题内容，只有与研究问题对应的类别才可以作为风格特征。Burrows 的 Delta（[文献 4](https://doi.org/10.1093/llc/17.3.267)）把常见词的相对频率按参考语料标准化后取各维度绝对差的平均，为文学作者归属设计；用于十几个词的聊天消息时，许多维度只能取零或一次出现，距离很不稳定。

Language Style Matching 比较代词、冠词、介词等功能词类别的使用比例，Ireland 与 Pennebaker 用它研究作文、书信和诗歌中的语言同步（[文献 5](https://doi.org/10.1037/a0020386)）：

$$
\operatorname{LSM}_k=1-\frac{\lvert p_{A,k}-p_{B,k}\rvert}{p_{A,k}+p_{B,k}+\epsilon}.
$$

相似性不包含变化方向，两个人一开始就相似也会得到高分，极短文本中两边都没有某个类别也会显得高度匹配。Danescu-Niculescu-Mizil 等研究语言协调与权力差异时改用条件比较（[文献 6](https://www.cs.cornell.edu/~cristian/Echoes_of_power_files/echoes_of_power.pdf)）：

$$
\Pr(P\text{ 在回复中使用标记}\mid A\text{ 使用该标记})-\Pr(P\text{ 在回复中使用标记}).
$$

它比较 P 的回复是否随 A 的上一条表达而改变，包含了方向和本人基线，但仍会受回复目的和共同情境影响。统计模型进一步把“谁说的、对谁说、在什么情境说”放进模型。Biber 的路线用因子分析从一批可解释特征中提取共同变化的维度（[文献 2](https://doi.org/10.1017/CBO9780511621024)），因子的含义取决于特征、语域和样本。SAGE 为每个因素学习相对于背景词分布的稀疏对数频率偏移并相加（[文献 9](https://research.google/pubs/sparse-additive-generative-models-of-text/)），作者始终只谈一种主题时，作者因素与主题因素无法区分。Doyle 与 Frank 的 WHAM（[文献 7](https://aclanthology.org/P16-1050/)）以标记次数和总词数为观测，在词语、类别和参与者层级估计基线与对齐，并区分复用同一个词和改用同类别的其他词，结果显示抽象类别的对齐不能由词语复用推出。这类模型不会因为某人恰好回复了问句就把本来常用问句的人判为强对齐，也把长消息有更多机会出现标记纳入了观测过程。统计上的层级模型与认知上的层级模型仍要区分：为参与者设随机效应是在处理个体差异，解释学习还需要规定经历怎样改变内部状态、内部状态怎样预测下一次表达。

内容遮盖是减少主题干扰的另一条路。POSNoise 保留选定的功能表达，把许多承载内容的词替换为词性标记（[文献 8](https://arxiv.org/abs/2005.06605)），减少模型通过主题词识别作者的机会，但不保证主题信息完全消失。本项目只替换游戏内容的六个类别，保留其余词语。

监督学习把特定风格属性变成预测任务。Danescu-Niculescu-Mizil 等把礼貌策略转化为可计算特征，用人工标注的请求检验礼貌识别及其社会关联（[文献 10](https://aclanthology.org/P13-1025/)）；XSLUE 汇集多种风格任务，表明同一文本可以同时在多个维度上有特点（[文献 11](https://aclanthology.org/2021.acl-long.185/)）。属性分数构成的向量受已标注属性的范围限制，各分数也不是可以等权相加的心理量。神经风格嵌入不预先枚举风格维度，编码器在训练中让某些文本更接近、另一些更远，例如

$$
\mathcal L=\max\lbrace 0,\ d(e(u),e(u^+))-d(e(u),e(u^-))+m\rbrace,
$$

其中 $u^+$ 是应当相似的样本，$u^-$ 是应当不同的样本，$m$ 是间隔。决定模型学到什么的是配对依据：同作者、同风格和同主题是三种不同的正例定义。

| 方法 | 训练依据 | 适合的用途 |
| --- | --- | --- |
| LUAR | 同一作者的文本集合 | 作者习惯、作者验证、聚合表征 |
| Wegmann 等的风格嵌入（CISR） | 作者关系加会话内容控制 | 内容干扰较小的风格相似性 |
| LISA | 语言化的风格属性及其预测 | 可解释的多维测量 |
| StyleDistance | 内容接近、风格受控的合成对比样本 | 开放式风格距离 |

LUAR 把同一作者的一组文本编码并聚合成一个向量，作者表征可以跨 Amazon、fanfiction 和 Reddit 迁移（[文献 12](https://aclanthology.org/2021.emnlp-main.70/)）；聚合减少单条消息的偶然性，也可能平滑掉短时适应。Wegmann、Schraagen 与 Nguyen 利用作者和会话关系构造训练样本，降低模型依赖共同话题的机会，并用 STEL-Or-Content 让风格相似与内容相似直接竞争，专门训练的表征在困难样例中仍受内容影响（[文献 14](https://aclanthology.org/2022.repl4nlp-1.26/)）；STEL 本身把风格相似性组织为受控比较任务，使评估不依赖作者分类准确率（[文献 13](https://aclanthology.org/2021.emnlp-main.569/)）。LISA 用 LLM 辅助生成风格属性标注并蒸馏，得到 768 个对应语言化属性的分数，部分属性与内容的边界不清（[文献 15](https://aclanthology.org/2023.findings-emnlp.1020/)）。StyleDistance 用 LLM 构造接近同义、风格受控的文本，围绕 40 种风格特征建立对比样本（[文献 16](https://aclanthology.org/2025.naacl-long.436/)）。这些表征的距离较小，不说明谁受了谁的影响、改变发生在何时、为什么改变；它们可以作为认知模型的观测，但本身不解释学习机制。

## 2. 认知适应模型

Chang、Dell 与 Bock 的 dual-path 模型把句子产出与连接主义学习联系起来：接触的结构偏离已有预测时，学习会改变后续表达倾向，句法启动因而是持续学习的副产品（[文献 17](https://www.kecl.ntt.co.jp/clip/member/chang/papers/chang%2Cdell%2Cbock.pdf)）。同一学习系统的参数若被不同伙伴共享，局部经历就可能影响面向其他伙伴的表达。

层级贝叶斯模型描述局部经验与共享规律之间的信息传递。Xu 与 Futrell 区分动词特定的句式倾向和跨动词的抽象倾向，用贝叶斯更新预测后续的句式选择，并模拟了同动词优势、低频结构带来的较大变化和差异衰减（[文献 18](https://arxiv.org/abs/2405.15964)）。CHAI 把伙伴特定的词义系统与群体预期分层建模，再结合 RSA 决定如何表达，比较共享、分伙伴和部分汇聚，解释局部约定如何推广到其他伙伴（[文献 19](https://doi.org/10.1037/rev0000348)）。用于连续风格观测时，本项目借用层级结构和后验预测，观测分布、伙伴层级和产出规则则重新定义。

Reitter、Keller 与 Moore 在 ACT-R 框架下用使用频率、新近程度和当前线索决定记忆激活，解释近期输入为什么更容易在后续表达中复用（[文献 20](https://homepages.inf.ed.ac.uk/keller/papers/cogsci_journal11.pdf)）。数据支持近期经历权重更大，不等于支持记忆提取成本是原因：指数折扣、持续学习和显式记忆模型都能产生近期性。Ostrand 与 Ferreira 比较总体输入及其在伙伴之间的分配，没有发现可靠的伙伴特异句法匹配（[文献 21](https://rostrand.github.io/papers/Ostrand_Ferreira.2019-JML.pdf)）。这一结果要求把伙伴表征、学习更新和产出分别建模：仅观察到 P 对 A 和 B 说得相似，无法判断 P 没有记住来源，还是记住了却没有用于这次表达。

伙伴之间的泛化在受控实验中有直接证据。Hawkins 等让四人网络中的参与者按轮换顺序与每位邻居反复完成指称游戏（[文献 19](https://doi.org/10.1037/rev0000348)）：同一伙伴内的描述逐渐缩短，换伙伴时回到较长的描述，而与每位新伙伴的第一次交流，即尚未获得任何伙伴特定信息时，描述随伙伴序号逐渐缩短（$b=-0.2$）。只有部分汇聚的模型同时预测这三项结果；作者指出，第一次交流的缩短也可以来自对任务的熟练，网络内的趋同是反对这一解释的主要证据。Kronmüller 与 Guerra 在多方对话中考察互斥推理（[文献 23](https://doi.org/10.1017/langcog.2026.10086)）：听者没有按说话人调整推理，实验 1 出现了跟随整体语境的调整，实验 2 未能重复。两项研究提示，跨伙伴泛化最可能出现在缺少伙伴特定证据的时刻。

## 3. 观察数据中的社会影响识别

在自然交流中，P 的输入与 P 的产出相关，可以来自学习，也可以来自其他来源。Manski 的反射问题指出，若个体的结果取决于所在群体的平均结果，从群体均值与个体结果的相关无法区分内生的社会影响、群体特征的作用和共同环境的作用（[文献 24](https://doi.org/10.2307/2298123)）。Bramoullé 等证明，在社会网络中，若存在不直接相连的“朋友的朋友”，即不传递的三元组，同伴效应在线性模型中可以识别，前提是网络本身与误差无关（[文献 25](https://doi.org/10.1016/j.jeconom.2008.12.021)）。Shalizi 与 Thomas 证明，在观察性的网络数据中，同质性造成的相似与传染造成的相似一般无法区分，除非对潜在特征作很强的假设（[文献 26](https://doi.org/10.1177/0049124111404820)）。

这些结论对本项目有三点直接含义。第一，伙伴之间的风格相关并不说明 P 从伙伴那里学到了什么：P 与伙伴可能共处同一局势和时段，伙伴也可能在向 P 靠拢，二者都使 P 的输入与 P 的产出相关。第二，未见消息作为负对照暴露（[文献 27](https://doi.org/10.1097/EDE.0b013e3181d61eeb)），排除的是与 P 是否接收消息无关的混杂；由于风格沿收发网络传播，P 未接收的消息也带有 P 此前消息的影响，真实存在的迁移会在负对照上留下非零的效应，负对照的预期值需要在生成数据上确定。第三，两份语料中伙伴的来源不同。Diplomacy 的玩家各自扮演分配给自己的国家（[文献 28](https://aclanthology.org/2020.acl-main.353/)），不能选择同局的其他玩家，伙伴之间因相互选择而产生的同质性弱于一般社交网络，但与谁通信、结盟和谈论什么仍由玩家决定。Enron 语料是一家公司员工的邮箱（[文献 29](https://www.ceas.cc/papers-2004/168.pdf)），通信对象随职位、部门和业务而定，同一时期写给 P 的人、他们的写法和 P 自己的写法可能随 P 的工作一起缓慢变化，这种共同的变化同样使 P 的输入与产出相关。P 在一条消息之后才收到的消息不可能被 P 学到，却同样带有这种变化，可以作为它的对照。

## 参考文献

1. Jin, D., Jin, Z., Hu, Z., Vechtomova, O., & Mihalcea, R. (2022). [Deep Learning for Text Style Transfer: A Survey](https://doi.org/10.1162/coli_a_00426). *Computational Linguistics, 48*(1), 155–205.
2. Biber, D. (1988). [Variation across Speech and Writing](https://doi.org/10.1017/CBO9780511621024). Cambridge University Press.
3. Stamatatos, E. (2009). [A Survey of Modern Authorship Attribution Methods](https://doi.org/10.1002/asi.21001). *Journal of the American Society for Information Science and Technology, 60*(3), 538–556.
4. Burrows, J. (2002). [‘Delta’: a Measure of Stylistic Difference and a Guide to Likely Authorship](https://doi.org/10.1093/llc/17.3.267). *Literary and Linguistic Computing, 17*(3), 267–287.
5. Ireland, M. E., & Pennebaker, J. W. (2010). [Language style matching in writing: Synchrony in essays, correspondence, and poetry](https://doi.org/10.1037/a0020386). *Journal of Personality and Social Psychology, 99*(3), 549–571.
6. Danescu-Niculescu-Mizil, C., Lee, L., Pang, B., & Kleinberg, J. (2012). [Echoes of Power: Language Effects and Power Differences in Social Interaction](https://www.cs.cornell.edu/~cristian/Echoes_of_power_files/echoes_of_power.pdf). *WWW*.
7. Doyle, G., & Frank, M. C. (2016). [Investigating the Sources of Linguistic Alignment in Conversation](https://aclanthology.org/P16-1050/). *ACL*.
8. Halvani, O., & Graner, L. (2021). [POSNoise: An Effective Countermeasure Against Topic Biases in Authorship Analysis](https://arxiv.org/abs/2005.06605). *ARES*. DOI 10.1145/3465481.3470050.
9. Eisenstein, J., Ahmed, A., & Xing, E. P. (2011). [Sparse Additive Generative Models of Text](https://research.google/pubs/sparse-additive-generative-models-of-text/). *ICML*.
10. Danescu-Niculescu-Mizil, C., Sudhof, M., Jurafsky, D., Leskovec, J., & Potts, C. (2013). [A computational approach to politeness with application to social factors](https://aclanthology.org/P13-1025/). *ACL*.
11. Kang, D., & Hovy, E. (2021). [Style is NOT a single variable: Case Studies for Cross-Stylistic Language Understanding](https://aclanthology.org/2021.acl-long.185/). *ACL-IJCNLP*.
12. Rivera-Soto, R. A., Miano, O. E., Ordonez, J., Chen, B. Y., Khan, A., Bishop, M., & Andrews, N. (2021). [Learning Universal Authorship Representations](https://aclanthology.org/2021.emnlp-main.70/). *EMNLP*. [Code](https://github.com/LLNL/LUAR).
13. Wegmann, A., & Nguyen, D. (2021). [Does It Capture STEL? A Modular, Similarity-based Linguistic Style Evaluation Framework](https://aclanthology.org/2021.emnlp-main.569/). *EMNLP*.
14. Wegmann, A., Schraagen, M., & Nguyen, D. (2022). [Same Author or Just Same Topic? Towards Content-Independent Style Representations](https://aclanthology.org/2022.repl4nlp-1.26/). *RepL4NLP*. [Code](https://github.com/nlpsoc/Style-Embeddings).
15. Patel, A., Rao, D., Kothary, A., McKeown, K., & Callison-Burch, C. (2023). [Learning Interpretable Style Embeddings via Prompting LLMs](https://aclanthology.org/2023.findings-emnlp.1020/). *Findings of EMNLP*.
16. Patel, A., Zhu, J., Qiu, J., Horvitz, Z., Apidianaki, M., McKeown, K., & Callison-Burch, C. (2025). [StyleDistance: Stronger Content-Independent Style Embeddings with Synthetic Parallel Examples](https://aclanthology.org/2025.naacl-long.436/). *NAACL*.
17. Chang, F., Dell, G. S., & Bock, K. (2006). [Becoming Syntactic](https://www.kecl.ntt.co.jp/clip/member/chang/papers/chang%2Cdell%2Cbock.pdf). *Psychological Review, 113*(2), 234–272.
18. Xu, W., & Futrell, R. (2024). [A hierarchical Bayesian model for syntactic priming](https://arxiv.org/abs/2405.15964). arXiv:2405.15964.
19. Hawkins, R. D., Franke, M., Frank, M. C., Goldberg, A. E., Smith, K., Griffiths, T. L., & Goodman, N. D. (2023). [From Partners to Populations: A Hierarchical Bayesian Account of Coordination and Convention](https://doi.org/10.1037/rev0000348). *Psychological Review, 130*(4), 977–1016. [Author manuscript](https://cocosci.princeton.edu/papers/hawkinspartners.pdf).
20. Reitter, D., Keller, F., & Moore, J. D. (2011). [A Computational Cognitive Model of Syntactic Priming](https://homepages.inf.ed.ac.uk/keller/papers/cogsci_journal11.pdf). *Cognitive Science, 35*(4), 587–637.
21. Ostrand, R., & Ferreira, V. S. (2019). [Repeat after us: Syntactic alignment is not partner-specific](https://rostrand.github.io/papers/Ostrand_Ferreira.2019-JML.pdf). *Journal of Memory and Language, 108*, 104037.
22. Boyd, R. L., Ashokkumar, A., Seraj, S., & Pennebaker, J. W. (2022). [The Development and Psychometric Properties of LIWC-22](https://liwc.app/help/psychometrics-manuals). The University of Texas at Austin.
23. Kronmüller, E., & Guerra, E. (2026). [Adapting pragmatic interpretation in multiparty conversations: mutual exclusivity inferences across speaker and context](https://doi.org/10.1017/langcog.2026.10086). *Language and Cognition, 18*, e43.
24. Manski, C. F. (1993). [Identification of Endogenous Social Effects: The Reflection Problem](https://doi.org/10.2307/2298123). *The Review of Economic Studies, 60*(3), 531–542.
25. Bramoullé, Y., Djebbari, H., & Fortin, B. (2009). [Identification of peer effects through social networks](https://doi.org/10.1016/j.jeconom.2008.12.021). *Journal of Econometrics, 150*(1), 41–55.
26. Shalizi, C. R., & Thomas, A. C. (2011). [Homophily and Contagion Are Generically Confounded in Observational Social Network Studies](https://doi.org/10.1177/0049124111404820). *Sociological Methods & Research, 40*(2), 211–239.
27. Lipsitch, M., Tchetgen Tchetgen, E., & Cohen, T. (2010). [Negative Controls: A Tool for Detecting Confounding and Bias in Observational Studies](https://doi.org/10.1097/EDE.0b013e3181d61eeb). *Epidemiology, 21*(3), 383–388.
28. Peskov, D., Cheng, B., Elgohary, A., Barrow, J., Danescu-Niculescu-Mizil, C., & Boyd-Graber, J. (2020). [It Takes Two to Lie: One to Lie, and One to Listen](https://aclanthology.org/2020.acl-main.353/). *ACL*.
29. Klimt, B., & Yang, Y. (2004). [Introducing the Enron Corpus](https://www.ceas.cc/papers-2004/168.pdf). *First Conference on Email and Anti-Spam (CEAS)*.
