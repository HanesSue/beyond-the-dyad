# Beyond the Dyad: Linguistic Style Transfer Across Conversational Partners

CCM 课程项目（Eric Wu、Hao Su、Luis Zhang）。研究问题：在 Diplomacy 语料里，玩家 P 接触到伙伴 A 的表达风格后，写给另一位伙伴 B 时会不会带上这种风格。研究问题、文档地图和任务进度见 [project/docs/README.md](project/docs/README.md)。

**参与开发的组员和 AI 代理，先读 [AGENTS.md](AGENTS.md)。** 里面是项目约束：文件放在哪里、只用 uv 管理环境、运行结果不提交等。

## 目录结构

```text
datasets/diplomacy/          原始语料（Peskov 等 2020，CC BY 4.0），只读；csv/ 是早期导出，项目代码不读
project/
  src/beyond_the_dyad/       核心包（由 uv 安装）
    diplomacy.py             读取原始 JSONL，展开成一行一条消息的表
    exposure.py              每条消息发出之前，发信人收到和发出过哪些消息
    features.py              18 项可解释风格特征（命中次数与适用机会）
    embeddings.py            CISR／StyleDistance 风格向量
    markers.py               先导分析用的 13 个粗略正则标记
  experiments/               实验脚本，不属于核心包；cognitive_model/ 是认知模型，materials/ 是人工材料
  scripts/                   为文档出图出表的分析脚本
  tests/                     测试
  notebooks/                 检查风格观测和认知模型的 Notebook
  docs/                      文档；过程记录在 docs/research-log/，论文草稿在 docs/paper/
  outputs/                   运行结果（被 git 忽略）
```

## 环境

依赖由 uv 管理，Python 3.12，见 `pyproject.toml` 和 `uv.lock`。`uv sync` 会把核心包以可编辑方式装进 `.venv`，任何脚本和 Notebook 都能直接 `import beyond_the_dyad`。

```sh
uv sync                                  # 核心依赖和开发工具
uv sync --extra embed                    # 另外安装风格向量需要的 sentence-transformers 和 torch
uv sync --extra embed --extra convokit   # 再加 ConvoKit 实验需要的包和 spaCy 英文模型
uv run pytest                            # 测试；没装 embed 时自动跳过需要模型的测试
```

`uv sync` 会让环境和声明完全一致，不带 `--extra` 时，之前装的可选依赖会被卸载。添加依赖用 `uv add`，不要用 pip，也不要另建虚拟环境。

在加入 `.gitattributes` 之前克隆的仓库，文本文件可能是 CRLF 行尾。在没有未提交改动时重新检出一次即可：`git rm -r --cached -q . && git reset -q --hard`。

### 从整理前的版本继续研究

不必重新下载编码器：`uv run python project/scripts/restore_legacy_artifacts.py`可从历史提交恢复已核查的完整向量、观测、人工审阅记录和结果到忽略目录，并导入当前缓存。两套完整缓存存在时，认知模型和两个检查Notebook可在核心uv环境运行。新旧路径、补回功能及实际验证见[迁移核查报告](project/docs/research-log/2026-12-02-reorganization-audit.zh.md)。

## 用法

```python
from beyond_the_dyad import features
from beyond_the_dyad.diplomacy import Processor
from beyond_the_dyad.exposure import Exposure

messages = Processor().load()                                   # 17,289 条消息，按局内顺序排列
counts, opportunities = features.extract_many(messages["messages"])
exposure = Exposure(messages)

t = 5000                                                        # 以第 5000 条消息为目标
for partner, rows in exposure.by_partner(t, "incoming").items():
    c, n, rate = features.pool(counts[rows], opportunities[rows])   # 先合并计数和机会再相除
```

风格向量需要 `--extra embed`。第一次使用会下载两个编码器（各约 500 MB）；编码全部消息后，结果缓存在 `.cache/embeddings/`：

```python
from beyond_the_dyad import embeddings
vectors = embeddings.encode_messages(messages, "cisr")              # 行与 messages 对应
centre, concentration = embeddings.centroid(vectors[rows])
```

实验和分析脚本都在仓库根目录用 `uv run` 运行，结果写到 `project/outputs/`：

```sh
uv run python project/experiments/style_challenge.py     # 各实验见 project/experiments/README.md
uv run python project/experiments/model_comparison.py    # 四种认知模型的整局留出比较
uv run python project/scripts/pilot_carryover.py         # 先导分析
uv run python project/scripts/plot_pilot_carryover.py    # 先导分析的图，输出到 project/docs/assets/pilot/
uv run python project/scripts/encode_messages.py         # 预先编码全部消息
```

18 项特征和收发历史的全语料结果由 `project/tests/` 用哈希锁定，两种向量用一组参考向量检查（余弦相似度须大于 0.9999）。
