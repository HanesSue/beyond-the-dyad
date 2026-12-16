# Beyond the Dyad: Linguistic Style Transfer Across Conversational Partners

本项目研究跨伙伴的语言风格迁移：P 收到 A 的消息之后，写给另一位伙伴 B 的消息是否向 A 的风格靠拢，即使已经考虑了 P 此前的用法和 B 发给 P 的消息。主语料是 Enron 公司 138 名员工的邮箱（65,100 封双向的一对一邮件），第二份语料是 Diplomacy 游戏的 17,289 条私信。每条消息在遮盖内容之后转换成可解释的风格特征；一个层级贝叶斯学习者按时间回放每名学习者收到的消息，同时形成对每位来信人的预期和对来信人整体的共享预期，两层之间的先验相关 $c$ 表示 P 在多大程度上把对一位伙伴的了解推广到另一位。Diplomacy 上另在同一组留出窗口里比较 13 个候选机制，把 A 的风格或全部来信换成训练均值作消融，再截断最好的机制读到的本人历史，在它之上加入 A 的风格做增量预测，并把跨对象斜率分解为玩家内与玩家间两部分。每种估计、对照和行为特征都在语料真实收发结构上生成的数据中检验。

结论是提案的预测不成立：两份语料中，P 读过 A 的消息之后，写给 B 的消息并不更接近 A 的风格。作者按收信对象调整风格，Enron 中 P 写给不同对象的风格与这些对象的来信风格强烈相关，但这种相符按关系固定：在同一段关系里不随对方来信增多而加强，也不扩散到其他对象；P 已收到的消息不比随后才收到的消息更能预测 P 的写法，最近收到的一条别人的消息也没有作用。层级学习者假设的机制，即按每位伙伴的来信逐条积累预期、再经共享层推广到其他伙伴，被数据否定；风格适应是为每段关系选定、此后基本不变的语域。Diplomacy 上不读任何来信、只用 P 自己发送历史的机制在每一局的留出预测中都最好，它读到的本人发送越完整越好；把来信换成训练均值几乎不改变读取来信的机制的预测，在它之上加入 A 的风格的改进不超过向总体均值收缩的改进。跨对象斜率几乎全部来自玩家之间的差异，不读来信、只向总体均值收缩的机制就能产生它（[结论](docs/05-conclusions.zh.md)）。

## 文档

| 文档 | 内容 |
| --- | --- |
| [01 文献综述](docs/01-literature-review.zh.md) | 风格的对象与测量、认知适应模型、观察数据中社会影响的识别 |
| [02 数据集与处理](docs/02-data.zh.md) | 两份语料与收发结构、内容遮盖、18 项风格特征与观测、Diplomacy 的 forms20、风格编码器与向量结构 |
| [03 建模与方法](docs/03-methods.zh.md) | 层级学习者与产出方程，回放、输入流与估计，行为特征与生成数据，Diplomacy 上的 13 个候选机制与留出评估、个人历史截断、社会输入的增量预测与跨对象斜率的玩家内分解 |
| [04 实验设计与实验](docs/04-experiments.zh.md) | 配对改写、生成数据上的检验、人类数据上的估计与行为特征、候选机制的比较、输入替换、增量预测与斜率分解 |
| [05 结论](docs/05-conclusions.zh.md) | 跨伙伴迁移的结论与识别 |
| [论文](docs/paper/main.tex) | 英文，课程指定的 CogSci 论文模板，正文六页 |
| [论文中文版](docs/paper/main.zh.tex) | 论文的中文译本，版式与英文版相同 |
| [展示 slide](docs/slides/main.tex) | 与论文配套的英文展示，beamer，16:9，NYU 紫色版式 |
| [Poster](docs/poster/main.tex) | 论文主线的英文 poster，beamerposter，36 × 24 英寸横版，NYU 紫色版式 |
| [Poster 案例版](docs/poster/story.tex) | 英文，36 × 24 英寸横版。第一栏用四局私信对照四种语言标记，再用第 4 局消息 668 说明风格测量和趋同斜率 |
| [课程提案](docs/proposal/proposal.tex) | 研究问题与预测的最初表述 |

仓库的约束见 [AGENTS.md](AGENTS.md)，文档的撰写规范见 [WRITING.md](WRITING.md)。探索阶段的脚本、材料和记录保存在标签 [`exploration-2026-12`](https://github.com/HanesSue/beyond-the-dyad/tree/exploration-2026-12)。研究中阅读过的文献原文放在被 git 忽略的 `literature/`，文件名为第一作者姓氏、年份和题名关键词。

## 环境与数据

依赖由 uv 管理，Python 版本为 3.12，声明在 `pyproject.toml`，版本锁在 `uv.lock`。`uv sync` 把核心包以可编辑方式装进 `.venv`；第一次编码或运行 `embed` 测试会下载四个编码器（各约 300–500 MB），全部消息的向量按编码器和文本版本缓存在 `.cache/embeddings/`。配对改写第一次运行时下载 Qwen3-4B-Instruct-2507（约 8 GB）到 HuggingFace 的默认缓存。认知模型、候选机制、模拟和改写在有 CUDA 时默认用 GPU（`--device` 可改）。

Diplomacy 语料随仓库提供（`datasets/diplomacy/`）。Enron 归档约 440 MB，不随仓库提供，下载到 `datasets/enron/`：

```sh
mkdir datasets/enron
curl -L -o datasets/enron/enron_mail_20150507.tar.gz https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz
```

`enron.Processor` 第一次读取归档约需一分钟，整理后的邮件表缓存在 `.cache/enron/`。

```sh
uv sync
uv run pytest                     # -m "not embed and not enron" 跳过需要编码器或 Enron 归档的测试
uv run ruff format && uv run ruff check
```

论文在 `docs/paper/` 中用 TeX Live 编译，英文版用 pdfLaTeX，中文版用 XeLaTeX，参考文献由 biber 按 biblatex 的 APA 样式生成：

```sh
pdflatex main
biber main
pdflatex main
pdflatex main

xelatex main.zh
biber main.zh
xelatex main.zh
xelatex main.zh
```

`docs/paper/cogsci.sty` 是课程指定模板 [cogscisoc](https://github.com/neilbramley/cogscisoc) 2.2027.1 版的原样副本。英文版 PDF 提交时命名为 `wu-su-zhang-ccm-final.pdf`。

展示 slide 在 `docs/slides/` 中用 pdfLaTeX 编译两次（`pdflatex main`），图取自 `docs/assets/figures/`。`docs/assets/logos/` 里的两个白色 NYU 标志由 Wikimedia Commons 的 [`Nyu long white.svg`](https://commons.wikimedia.org/wiki/File:Nyu_long_white.svg) 和 [`Nyu short white.svg`](https://commons.wikimedia.org/wiki/File:Nyu_short_white.svg) 转成 PDF，原出处是 [NYU 品牌指南的下载页](https://www.nyu.edu/employees/resources-and-services/media-and-communications/styleguide/downloads.html)；标志不受版权保护，但 NYU 的名称和标志是商标，只用于本课程的展示。版式的紫色是 NYU Violet（#57068C）。

Poster 在 `docs/poster/` 中用 pdfLaTeX 编译一次（`pdflatex main`），尺寸为 36 × 24 英寸（91.44 × 60.96 cm）横版，标志和配色与展示 slide 相同。数据图取自 `docs/assets/figures/`；研究问题、风格测量和模型结构三张示意图用 TikZ 画在源文件里，测量示意中的消息是虚构的例句，其 forms20 取值由 `forms.extract` 算出，模型结构图中的拟合值取自 04 第 4 节；右上角的二维码指向本仓库。

案例版在 `docs/poster/` 中用 `pdflatex story` 编译。第 1 块的[关系图](docs/assets/figures/figure1-aligned.svg)每行展示一局中不相邻的两条消息。海报引用去掉标题栏的矢量文件 `figure1-aligned-body.pdf`，所有分区共用 `story.tex` 中的圆角标题栏。第 2、3 块中的消息编号为第 4 局局内序号，发送块从 1 开始编号。`scripts/poster_story.py` 读取 Diplomacy 原文、Forms20 和 `style_vectors.py` 导出的两组作者文本向量，生成 `poster-story-data.tex` 和 `poster-story-slope`。编译海报时无需加载编码器。

## 运行

结果写到被 git 忽略的 `outputs/<名称>/`，图写到 `docs/assets/figures/`。每个脚本用命令行参数配置，`--help` 列出全部选项，`--name` 改结果目录名，`--no-figure` 不重新生成图。`--corpus` 选择语料（`enron` 或 `diplomacy`，默认 `enron`），默认的结果目录名带语料名。下面的命令依次完成数据分析、编码与向量分析和 forms20 风格观测（只用于 Diplomacy）、配对改写、人类数据上的认知模型和生成数据上的检验、导出每条消息的风格观测，再在 Diplomacy 上比较候选机制，再做个人历史截断和社会输入的增量预测、跨对象斜率的玩家内分解和来源与总体均值方向相反时的预测比较，最后作出论文、展示 slide 和 poster 的图。`simulation_study.py` 的图与人类数据比较，需要先运行同一语料的 `cognitive_model.py`。

```sh
uv run python scripts/data_analysis.py
uv run python scripts/embed.py                       # 四个编码器 × 原文与遮盖文本
uv run python scripts/embedding_analysis.py
uv run python scripts/style_vectors.py               # forms20 与 CISR、StyleDistance 向量
uv run python scripts/style_analysis.py
uv run python scripts/rewrite_validation.py --corpus enron
uv run python scripts/rewrite_validation.py --corpus diplomacy
uv run python scripts/cognitive_model.py --corpus enron
uv run python scripts/cognitive_model.py --corpus diplomacy
uv run python scripts/simulation_study.py --corpus enron
uv run python scripts/simulation_study.py --corpus diplomacy
uv run python scripts/export_observations.py --corpus enron
uv run python scripts/export_observations.py --corpus diplomacy
uv run python scripts/mechanism_comparison.py --representation forms20
uv run python scripts/mechanism_comparison.py --representation cisr
uv run python scripts/mechanism_comparison.py --representation styledistance
uv run python scripts/mechanism_recovery.py
uv run python scripts/mechanism_figures.py
uv run python scripts/history_social.py audit
uv run python scripts/history_social.py smoke
uv run python scripts/history_social.py run-a
uv run python scripts/history_social.py run-b
uv run python scripts/history_social_figures.py
uv run python scripts/within_opposition.py audit --checks <校验表> --results <结果表>
uv run python scripts/within_opposition.py run
uv run python scripts/paper_figures.py
uv run python scripts/slide_figures.py
uv run python scripts/poster_figures.py
uv run python scripts/poster_story.py
```

`embed.py` 可以只编码部分编码器或文本版本（`--encoders cisr luar --text masked`，`author` 是 forms20 的作者文本）；`style_vectors.py` 的 `--encoders` 不给名称时只计算 forms20；`--export DIR` 把每组向量连同消息键和编码器版本写成 npz，再加 `--pca K` 另写一个 CSV，含消息键和前 K 个标准化主成分得分。`rewrite_validation.py` 的 `--messages` 改抽取的消息数；`cognitive_model.py` 的 `--bootstrap` 改重抽样的次数，`--chunk` 改每批同时计算的重抽样次数（受显存限制），`--seed` 改随机种子；`simulation_study.py` 的 `--worlds` 改每个真值生成的世界数，`--chunk` 改每批估计的世界数。三个 `mechanism_*` 脚本只用于 Diplomacy，没有 `--corpus` 和 `--no-figure`：`mechanism_comparison.py` 的 `--representation` 选择风格表示，CISR 和 StyleDistance 的作者文本向量取自 `.cache/embeddings/`，`--models` 和 `--schemes` 只运行部分机制或留出方式，结果目录默认为 `mechanisms_<表示>`；`mechanism_recovery.py` 的 `--replicates` 改每个生成机制的数据份数；`mechanism_figures.py` 读取前两个脚本的默认结果目录，作出全部图。`history_social.py` 只用于 Diplomacy 的 forms20，需要先运行 `mechanism_comparison.py --representation forms20`：`audit` 核对输入，并把逐条 M1 与 `--reference`（默认 `outputs/mechanisms_forms20`）存档的预测对照；`smoke` 只在整局留出的第一折上跑通两项检验，结果写到 `smoke/`；`run-a`、`run-b` 完成个人历史截断和社会输入的增量预测，`--schemes` 只运行部分留出方式，`--seed` 改随机种子；四个子命令写入同一结果目录，`checks.json` 和 `manifest.json` 按子命令分节，`run.log` 追加每一步的记录。`history_social_figures.py` 读取它的结果目录，写报告并作图。`paper_figures.py` 读取 `mechanism_comparison.py --representation forms20`、`mechanism_recovery.py`、`history_social.py` 和 `within_opposition.py` 的默认结果目录（`--forms20`、`--recovery`、`--history-social`、`--within-opposition` 可改），图 1 的消息和角色取自 Diplomacy 原始语料，作出论文英文版和中文版的全部图，中文版的文件名加 `-zh`；图中的 Linux Biolinum、Inconsolata 和 FandolHei 字体经 `kpsewhich` 取自 TeX Live，运行前需要装好编译论文用的 TeX Live。`slide_figures.py` 用 `paper_figures.py` 的作图函数和字体，把论文图 1、图 3 和附录图 S2 的各个面板分开作成展示 slide 的单面板图，S2 右图另加等距步幅下按 A 的预测高于或低于个人预测拆分的两行，读取 `history_social.py` 和 `within_opposition.py` 的默认结果目录（`--history-social`、`--within-opposition` 可改），消息和角色同样取自 Diplomacy 原始语料。`poster_figures.py` 没有参数，从 Diplomacy 原始语料和 forms20 中为四个二元标记各选一名 P 写给其他收信人的标记率向 A 靠拢最多的玩家，作出 poster 的轨迹图，并按 poster 的栏宽重画论文图 1b 的观测窗口示意，选择规则写在脚本的文档字符串里，字体同 `paper_figures.py`。`within_opposition.py` 只用于 Diplomacy 的 forms20，读取 `mechanism_comparison.py --representation forms20` 和 `history_social.py` 的默认结果目录（`--forms20`、`--history-social` 可改），不重新拟合模型：`audit` 核对共同样本、人类斜率、实验 B 的逐条预测与 λ，`--checks` 是旧结果的精简校验表（每行含记录号、实验、模型、指标和值），`--results` 是它所摘自的完整结果表，两者都不随仓库提供；结果目录里已有 `audit.json` 时 `audit` 拒绝写入，需要换 `--name`。`run` 只运行核对状态为 verified 的分析，`--analyses` 选择 `C`、`D`，`--seed`、`--draws` 改按局重抽的种子和次数（默认 20261215 和 5000）；它在结果目录里另存的图 `diagnostic` 与论文附录图 S2 相同，只运行 C 时只有左图。

| 脚本 | 输出 | 文档中的位置 |
| --- | --- | --- |
| `data_analysis.py` | `summary.json`：两份语料的规模、长度、遮盖、收发结构、Enron 的整理步骤和特征筛选；`features_<语料>.csv`：每项特征的命中率、分半信度、合并结果、尺度和观测噪声；`masking_<语料>.csv`：遮盖对特征的影响；图 `data-overview` | 02 第 1–3 节 |
| `embedding_analysis.py` | `summary.json`：谱、平行分析、遮盖前后的余弦与子空间重合度、编码器间的典型相关；`eta2.csv`、`correlations.csv`、`probes.csv`、`cumulative_variance.csv`：主成分的方差来源、与特征的相关、探针 $R^2$ 和累积方差；`feature_masking.csv`：遮盖前后 18 项特征的变化；图 `embedding-structure`、`embedding-masking` | 02 第 2、4 节 |
| `rewrite_validation.py` | `rewrites.csv`：抽取的消息及三种改写；`validation.csv`：逐特征的内容变化、语域变化和相关；`summary.json`：模型版本与编码器相似度 | 04 第 1 节 |
| `cognitive_model.py` | `fits.csv`：各设置下四个模型和三种输入流的估计；`profiles.csv`：$c$ 的剖面似然；`signatures.csv`：行为特征及对照之差的点估计与重抽样区间；`scores.csv`：留出一折的预测对数似然；`bootstrap.csv`：每次重抽样的估计；`per_feature.csv`：逐特征（Diplomacy 含 C01）的估计和行为特征；`gamma.csv`：记忆衰减；`summary.json`：区间与留出预测的合计 | 04 第 3 节 |
| `simulation_study.py` | `calibration.json`：生成参数；`predictions.csv`：学习者对输入分配的预测；`worlds.csv`：每个世界的估计和行为特征；`summary.csv`：按真值和设置汇总的均值、标准差和 95% 范围；图 `model-predictions-<语料>`、`simulation-signatures-<语料>` | 03 第 1 节，04 第 2、3 节 |
| `style_vectors.py` | `messages.csv.gz`：行号 `row`、消息编号 `message_id`（`g{局}-m{局内序号}`）、收发人、序号、阶段和原文；`author-text.jsonl.gz`：作者文本、转述与未解决引用、句段歧义和不计入选择的缩约，以及词数和句段数；`forms20-definitions.json`：20 项的编号、名称、机会单位、最少机会数和词表；`forms20/message-vectors.npz`：17,289 × 20 的 `values`（$c/n$）、`counts`、`opportunities`、`count_valid`、`value_valid`，以及 `message_ids`、`row_indices`、`axes`；`<编码器>/<编码器>-message-vectors.npz`：17,289 × 768 的 `vectors` 与 `valid_rows`；`<编码器>/token-diagnostics.npz`：每条输入的 token 数；`summary.json`：作者文本的标记计数、各项的可用消息与合计、编码器版本与可用行数 | 02 第 3、4 节 |
| `style_analysis.py` | `forms20.csv`：forms20 每一项的可用消息、合并比率、命中率、分半信度、5／10／20 条发送块的覆盖和与 18 项特征对应项的发信人层面相关；`components.csv`：两个编码器前 K 个主成分的方差比例、方差来源（$\eta^2$）和分半信度；`correlations.csv`：主成分与 forms20、C01、长度和内容计数的 Spearman 相关；`probes.csv`：探针 $R^2$；`summary.json`：谱、平行分析、个体识别、与遮盖文本向量的余弦和两个编码器的典型相关 | 02 第 3、4 节 |
| `export_observations.py` | `messages.csv`：每条消息的收发信息、18 项特征和 C01 的命中次数（`c_`）与适用机会数（`n_`），以及保留各维的标准化风格（`x_`）和观测噪声（`r_`）；`learners.csv`：每名学习者的观测数、各维基线（`b_`）及其后验方差（`var_`）；`dimensions.csv`：各维的尺度、发信人内部方差、二项部分、有观测的消息数、观测噪声中位数和 $V$ | 02 第 3 节，03 第 2 节 |
| `mechanism_comparison.py` | `design.json`：玩家、块和各类目标的计数；`targets.csv`：每个目标的消息行号与编号、玩家、块、是否主目标、是否写给 A、是否可评分；`fits.csv`、`fits.json`：每个机制、留出方式和折的各起点与重拟合的参数、损失、迭代次数、是否收敛和落在边界上的参数；`scores.csv`、`by_game.csv`：全部目标、写给其他伙伴和写给 A 的逐条指标（各局等权）与逐局值；`by_axis.csv`：forms20 逐项的 Brier 分或绝对误差；`human.csv`：人类数据的跨对象斜率 $\beta$、野自助 $t$、单侧 $p$ 与 Holm 校正；`behavior.csv`：模型均值轨迹和 32 次条件重放的 $\beta$；`source_ablation_by_game.csv`、`input_ablation_by_game.csv`：只替换 A 与替换全部来信的逐局预测增益 $\Delta$，`source_ablation.csv`、`input_ablation.csv` 为其汇总（各局均值、真实输入更好与更差的局数、逐次去掉一局的范围），`*_ablation_behavior.csv` 为行为增益 $D$；`checks.json`：替换前后预测的最大变化；`predictions/`：测试目标的预测均值 | 03 第 4 节，04 第 4 节 |
| `mechanism_recovery.py` | `generators.json`：生成参数；`recovery.csv`：每份生成数据和人类数据（`generator` 为 `human`）上各候选机制的留出负对数似然与拟合参数；`slopes.csv`：生成数据的 $\beta$；`confusion.csv`：每个生成机制和人类数据下各候选机制被选中的比例 | 04 第 4 节 |
| `mechanism_figures.py` | 图 `mechanism-scores`、`mechanism-behavior`、`mechanism-slopes`、`mechanism-human-slopes`、`mechanism-parameters`、`source-ablation`、`input-ablation`、`mechanism-recovery` | 04 第 4 节 |
| `history_social.py` | `manifest.json`：命令、代码版本、环境、输入文件的 SHA256 和全部设置；`checks.json`：输入核对、与存档 M1 的对照、直接切片抽查、篡改检查、手算例和两项检验各自的核对；`contrasts_A.csv`、`contrasts_B.csv`：每个配对比较、子集、收件人范围和指标的各局等权差、重抽样区间、正／零／负局数和逐次去掉一局的范围；`scores_by_game_A.csv`、`scores_by_game_B.csv`：各版本与各对比的逐局值；`predictions_A.csv.gz`：块内测试目标在 20 项上各种历史的预测、真值、有效位置、读到的历史区间和证据量；`predictions_B.csv.gz`：测试目标在 7 个二元项上 B0–B3 和 Bμ 的逐条预测、真值、有效位置和本人与来源的证据量；`blocks_A.csv`：每块两个窗口的构成和所属子集；`replay_A.csv`：自生成对照的块数、逐次 Brier7 及其蒙特卡洛误差和平均概率与冻结预测之差；`behavior_A.csv`、`behavior_B.csv`：各版本的 $\beta$、人类值、误差和相对基线的改善；`fit_B.csv`、`lambdas_B.csv`：$\lambda$ 网格上各阶段的损失与选出的值；`matching_B.csv.gz`、`matching_groups_B.csv`、`matching_coverage_B.csv`：匹配来源的候选、权重、距离与覆盖；`relation_B.csv`：两条路线的增益之差；`signal_B.csv`：信号恢复每次重复选出的 $\lambda$ 和逐局增益 | 03 第 4 节，04 第 4 节 |
| `history_social_figures.py` | `report.zh.md`：两项检验的主表、子集、暂停与自生成、$\lambda$、匹配覆盖、路线之差、信号恢复和行为斜率；图 `history-truncation`、`social-increment` | 04 第 4 节 |
| `paper_figures.py` | 图 `study-design`、`replay-slopes`、`history-source-contrasts`、`slope-profile`、`human-slopes`、`recovery-checks`、`within-opposition` | 论文图 1–3、附录图 S1–S4；文件名加 `-zh` 的为中文版论文的图；英文版的图 2 和 S1、S3、S4 也用于展示 slide，图 2 和 S4 也用于 poster 第 6、11 块 |
| `slide_figures.py` | 图 `slides-case`、`slides-windows`、`slides-within`、`slides-history`、`slides-source`、`slides-opposition` | 展示 slide 第 2、3、4、7、8、9 页；`slides-within`、`slides-history`、`slides-source` 和 `slides-opposition` 也用于 poster 第 5、8、9、10 块 |
| `poster_figures.py` | 图 `poster-windows`、`poster-examples` | poster 第 3、4 块 |
| `within_opposition.py` | `audit.json`：输入文件与校验表的 SHA256、字段映射、样本规则、参数、共同样本与 C 样本的逐级计数、旧结果对照、不变量、每项分析的状态（verified 或 variant）及运行记录、D 的冲突覆盖和冲突坐标键的 SHA256；`within.csv`：七个标记的汇总斜率 β、玩家内斜率 β_W、玩家间斜率 β_B、w_W、两项加权贡献、有玩家内变异的玩家与局数、单局最大 SS_W 份额，以及按局重抽区间、有效重复数和逐次去掉一局的范围；`opposition.csv`：全部有效坐标的 Brier7 复核，冲突坐标（及按 A 的方向拆开）上 L(Bμ) − L(B1)、两项基线差和等距敏感性的损失、各局等权差、区间、正／零／负局数和逐次去掉一局的范围；`by_game.csv`：C 每局的块数、Σx、Σy、Σx²、Σxy、SS_W、SP_W，D 每局各子集的损失与配对差；图 `diagnostic`（PDF 与 300 dpi PNG） | 03 第 4 节，04 第 4 节；论文“方向性趋同”“个人历史与来源替换”“玩家之间与玩家内部的趋同”“主要来源与总体均值”各小节和讨论，附录图 S2 |

核心包也可以直接调用：

```python
import torch

from beyond_the_dyad import corpus
from beyond_the_dyad.cognitive import estimation, observations, replay

data = corpus.load("enron")  # 或 "diplomacy"：统一的消息表与学习者
obs = observations.from_features(data)  # 遮盖后的特征 → x、r
rep = replay.replay(data)  # 每个观测之前的收发历史
fit = estimation.estimate(
    estimation.Data(rep, torch.as_tensor(obs.x), torch.as_tensor(obs.r)),
    estimation.SETTINGS["pair"],
)
print(fit.row())  # c、ρ、η、φ 与对数似然
```

## 目录结构

```text
datasets/diplomacy/        Diplomacy 原始语料（Peskov 等，2020，CC BY 4.0），只读
datasets/enron/            Enron 邮件归档（按上面的命令下载，被 git 忽略）
src/beyond_the_dyad/       核心包
  diplomacy.py             读取 Diplomacy 的 JSONL，展开成一行一条消息的表
  enron.py                 读取 Enron 归档：去重、私信、正文清理、双向关系
  corpus.py                两份语料的统一消息表与内容遮盖
  masking.py               遮盖 Diplomacy 的游戏内容（国家、地名、部队指令等）
  features.py              18 项可解释风格特征（命中次数与适用机会）
  forms.py                 forms20：作者文本与 20 项词形和形式计数（Diplomacy）
  measurement.py           风格观测的覆盖、分半信度和个体识别
  descriptives.py          数据分析的描述统计
  rewrites.py              配对改写的测量验证
  embeddings/              编码器组件、向量缓存、主成分分析与向量分析
  cognitive/               层级学习者（观测、回放、估计、行为特征与生成数据）、13 个候选机制（W/R/T 窗口、事件流、拟合与评分）、个人历史截断与社会输入的增量预测、跨对象斜率的玩家内分解与方向相反时的预测比较
scripts/                   命令行入口（参数用 argparse 配置）
tests/                     测试
docs/                      文档、论文与课程提案
literature/                阅读过的文献原文（被 git 忽略）
outputs/                   运行结果（被 git 忽略）
```
