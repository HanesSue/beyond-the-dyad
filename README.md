# Beyond the Dyad: Linguistic Style Transfer Across Conversational Partners

本项目研究跨伙伴的语言风格迁移：在 Diplomacy 语料中，玩家 P 收到伙伴 A 的消息之后，写给另一位伙伴 B 的消息是否向 A 的风格靠拢。每条消息在遮盖游戏内容之后转换成可解释的风格特征；一个层级贝叶斯学习者按局内顺序回放每位玩家收到的消息，同时形成对每位伙伴的预期和对同局所有人的共享预期，两层之间的先验相关 $c$ 表示 P 在多大程度上把对一位伙伴的了解推广到另一位。每种估计和负对照都在语料真实收发结构上生成的数据中检验。以前 10 条消息为基线的设计给出接近完全汇聚的估计（$\hat c=0.98$），但没有迁移的生成数据给出同样方向的结果；只用玩家之内的变异并吸收关系阶段截距之后，学习带来的改进与无学习的生成数据相当，排除了中等强度的伙伴特异学习，$c$ 不可识别。唯一的跨伙伴信号出现在首次接触：P 写给尚未来信的对象时，非正式的书写形式向此前读到的其他伙伴靠拢（系数 0.12 [0.05, 0.17]），B 来信后随即消失，以 CISR 主成分为观测时未检出；这一形状符合部分汇聚的预测，幅度超出在人类数据上校准的学习者所能产生的范围（[结论](docs/05-conclusions.zh.md)）。

## 文档

| 文档 | 内容 |
| --- | --- |
| [01 文献综述](docs/01-literature-review.zh.md) | 风格的对象与测量、认知适应模型、观察数据中社会影响的识别 |
| [02 数据集与处理](docs/02-data.zh.md) | 语料与收发结构、内容遮盖、18 项风格特征与观测、风格编码器与向量结构 |
| [03 建模与方法](docs/03-methods.zh.md) | 层级学习者与产出方程、回放与输入流、估计与控制设置、行为特征与生成数据 |
| [04 实验设计与实验](docs/04-experiments.zh.md) | 配对改写、生成数据上的检验、人类数据上的估计、行为特征 |
| [05 结论](docs/05-conclusions.zh.md) | 研究结论与限制 |
| [论文](docs/paper/main.tex) | 英文，ACM sigconf |
| [课程提案](docs/proposal/proposal.tex) | 研究问题与预测的最初表述 |

仓库的约束见 [AGENTS.md](AGENTS.md)，文档的撰写规范见 [WRITING.md](WRITING.md)。探索阶段的脚本、材料和记录保存在标签 [`exploration-2026-12`](https://github.com/HanesSue/beyond-the-dyad/tree/exploration-2026-12)。研究中阅读过的文献原文放在被 git 忽略的 `literature/`，文件名为第一作者姓氏、年份和题名关键词。

## 环境

依赖由 uv 管理，Python 版本为 3.12，声明在 `pyproject.toml`，版本锁在 `uv.lock`。`uv sync` 把核心包以可编辑方式装进 `.venv`；第一次编码或运行 `embed` 测试会下载四个编码器（各约 300–500 MB），全部消息的向量按编码器和文本版本缓存在 `.cache/embeddings/`。配对改写第一次运行时下载 Qwen3-4B-Instruct-2507（约 8 GB）到 HuggingFace 的默认缓存。认知模型、模拟和改写在有 CUDA 时默认用 GPU（`--device` 可改）。

```sh
uv sync
uv run pytest                     # 加 -m "not embed" 可跳过需要编码器的测试
uv run ruff format && uv run ruff check
```

论文在 `docs/paper/` 中用 TeX Live 编译：

```sh
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

## 运行

结果写到被 git 忽略的 `outputs/<名称>/`，图写到 `docs/assets/figures/`。每个脚本用命令行参数配置，`--help` 列出全部选项，`--name` 改结果目录名，`--no-figure` 不重新生成图。下面的命令依次完成数据分析、编码、向量分析、配对改写、人类数据上的认知模型和生成数据上的检验；最后一条用遮盖后 CISR 向量的前 8 个主成分代替风格特征作为学习者的观测。`simulation_study.py` 的图与人类数据比较，需要先运行 `cognitive_model.py`。

```sh
uv run python scripts/data_analysis.py
uv run python scripts/embed.py                       # 四个编码器 × 原文与遮盖文本
uv run python scripts/embedding_analysis.py
uv run python scripts/rewrite_validation.py
uv run python scripts/cognitive_model.py
uv run python scripts/simulation_study.py
uv run python scripts/cognitive_model.py --observations embedding \
    --encoder cisr --components 8 --bootstrap 200 --no-figure \
    --name cognitive_model_cisr
```

`embed.py` 可以只编码部分编码器或文本版本（`--encoders cisr luar --text masked`）；`--export DIR` 把每组向量连同消息键和编码器版本写成 npz，再加 `--pca K` 另写一个 CSV，含消息键和前 K 个标准化主成分得分。`cognitive_model.py` 的 `--bootstrap` 改整局重抽样的次数，`--seed` 改重抽样的随机种子；`simulation_study.py` 的 `--worlds` 和 `--model-worlds` 改每个真值和模型恢复的世界数，`--human` 指定作图时比较的人类结果目录；`rewrite_validation.py` 的 `--per-game` 改每局抽取的消息数。

| 脚本 | 输出 | 文档中的位置 |
| --- | --- | --- |
| `data_analysis.py` | `summary.json`：语料、遮盖和收发结构的描述统计；`structure.csv`：每条消息发出前的收发结构；图 `data-overview` | 02 第 1、2 节 |
| `embedding_analysis.py` | `summary.json`：谱、平行分析、遮盖前后的余弦与子空间重合度、编码器间的典型相关；`eta2.csv`、`correlations.csv`、`probes.csv`、`cumulative_variance.csv`：主成分的方差来源、与特征的相关、探针 $R^2$ 和累积方差；`feature_masking.csv`：遮盖前后 18 项特征的变化；图 `embedding-structure`、`embedding-masking` | 02 第 2、4 节 |
| `rewrite_validation.py` | `rewrites.csv`：抽取的消息及三种改写；`validation.csv`：逐特征的内容变化、语域变化和相关；`summary.json`：模型版本与编码器相似度 | 04 第 1 节 |
| `cognitive_model.py` | `estimates.csv`：各设置和观测子集的估计、95% 区间、留一范围、对照模型和未见消息；`profile.csv`：$c$ 的剖面似然；`bootstrap.csv`：每次重抽样的估计；`predictive.csv`：留一局预测对数似然；`gamma.csv`：记忆衰减；`features.csv`：逐特征估计；`control.csv`：C01；`signatures.csv`：行为特征；`persistence.csv`：发信人自身的滞后协方差；`summary.json`：$V$、$c_{\text{env}}$ 与波动参数；图 `model-profile` | 04 第 3、4 节 |
| `simulation_study.py` | `calibration.json`：生成参数；`estimates.csv`、`signatures.csv`：每个世界的估计和行为特征；`model_recovery.csv`：模型恢复的预测对数似然；图 `model-recovery`、`model-signatures` | 04 第 2、4 节 |
| `cognitive_model.py --observations embedding` | 同上，写到 `outputs/cognitive_model_cisr/` | 04 第 3 节末段 |

核心包也可以直接调用：

```python
import torch

from beyond_the_dyad import embeddings, features, masking
from beyond_the_dyad.cognitive import estimation, observations, replay
from beyond_the_dyad.diplomacy import Processor

messages = Processor().load()  # 17,289 条消息，按局内顺序排列
masked, content = masking.mask_many(messages["messages"])
counts, opportunities = features.extract_many(masked)
cisr = embeddings.load(messages, "cisr", "masked")  # 读缓存，没有时编码

obs = observations.from_features(messages)  # 遮盖后的特征 → x、r
rep = replay.replay(messages, unseen=True)  # 收发结构
data = estimation.Data(rep, torch.as_tensor(obs.x), torch.as_tensor(obs.r))
fit = estimation.estimate(data, estimation.SETTINGS["player"])
print(fit.row())  # c、ρ、η、φ 与对数似然
```

## 目录结构

```text
datasets/diplomacy/        原始语料（Peskov 等，2020，CC BY 4.0），只读
src/beyond_the_dyad/       核心包
  diplomacy.py             读取 JSONL，展开成一行一条消息的表
  exposure.py              每条消息发出之前，发信人收到和发出过哪些消息
  masking.py               遮盖游戏内容（国家、地名、部队指令等）
  features.py              18 项可解释风格特征（命中次数与适用机会）
  descriptives.py          数据分析的描述统计
  rewrites.py              配对改写的测量验证
  embeddings/              编码器组件、向量缓存、主成分分析与向量分析
  cognitive/               层级学习者：观测、回放、估计、行为特征与生成数据
scripts/                   命令行入口（参数用 argparse 配置）
tests/                     测试
docs/                      文档、论文与课程提案
literature/                阅读过的文献原文（被 git 忽略）
outputs/                   运行结果（被 git 忽略）
```
