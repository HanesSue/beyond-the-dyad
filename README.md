# Beyond the Dyad: Linguistic Style Transfer Across Conversational Partners

CCM 课程项目（Eric Wu、Hao Su、Luis Zhang）。研究问题：在 Diplomacy 语料里，玩家 P 接触到伙伴 A 的表达风格后，写给另一位伙伴 B 时会不会带上这种风格。研究问题、文档和任务进度见 [docs/README.md](docs/README.md)。

**参与开发的组员和 AI 代理，先读 [AGENTS.md](AGENTS.md)。** 里面是项目约束：文件放在哪里、只用 uv 管理环境、运行结果不提交等。

## 目录结构

```text
datasets/diplomacy/        原始语料（Peskov 等 2020，CC BY 4.0），只读
src/beyond_the_dyad/       核心包（由 uv 安装）
  diplomacy.py             读取原始 JSONL，展开成一行一条消息的表
  exposure.py              每条消息发出之前，发信人收到和发出过哪些消息
  features.py              18 项可解释风格特征（命中次数与适用机会）
  embeddings.py            CISR／StyleDistance 风格向量
  cognitive/               认知模型：顺序回放、参数拟合、留出比较与模型恢复
scripts/                   命令行入口：编码消息、模型比较、模型恢复
configs/                   命名的分析设置（JSON），供模型比较读取
tests/                     测试
docs/                      文档；论文草稿在 docs/paper/
outputs/                   运行结果（被 git 忽略）
```

## 环境

依赖由 uv 管理，Python 3.12，见 `pyproject.toml` 和 `uv.lock`。`uv sync` 会把核心包以可编辑方式装进 `.venv`，脚本和测试都能直接 `import beyond_the_dyad`。

```sh
uv sync          # 全部依赖和开发工具，含 sentence-transformers 和 torch
uv run pytest    # 测试；第一次运行会下载两个编码器
uv run ruff format && uv run ruff check   # PEP 8 格式与检查
```

添加依赖用 `uv add`，不要用 pip，也不要另建虚拟环境。

在加入 `.gitattributes` 之前克隆的仓库，文本文件可能是 CRLF 行尾。在没有未提交改动时重新检出一次即可：`git rm -r --cached -q . && git reset -q --hard`。

## 用法

```python
from beyond_the_dyad import embeddings, features
from beyond_the_dyad.diplomacy import Processor
from beyond_the_dyad.exposure import Exposure

messages = Processor().load()                                   # 17,289 条消息，按局内顺序排列
counts, opportunities = features.extract_many(messages["messages"])
exposure = Exposure(messages)

t = 5000                                                        # 以第 5000 条消息为目标
for partner, rows in exposure.by_partner(t, "incoming").items():
    c, n, rate = features.pool(counts[rows], opportunities[rows])   # 先合并计数和机会再相除

vectors = embeddings.encode_messages(messages, "cisr")          # 行与 messages 对应
centre, concentration = embeddings.centroid(vectors[rows])      # 一组消息的平均方向与集中程度
```

第一次编码会下载两个编码器（各约 500 MB），全部消息的向量缓存在 `.cache/embeddings/`。

脚本在仓库根目录用 `uv run` 运行，结果写到 `outputs/`：

```sh
uv run python scripts/encode_messages.py                  # 预先编码全部消息
uv run python scripts/model_comparison.py --all-folds     # 四种认知模型的 12 折整局留出比较
uv run python scripts/model_comparison.py --all-folds --config configs/placebo_unseen.json
uv run python scripts/compare_runs.py main placebo_unseen # 比较两次运行的增益
uv run python scripts/model_recovery.py                   # 用已知机制生成的数据检查模型能否被找回
```

模型和各项设置见 [docs/03-cognitive-model.zh.md](docs/03-cognitive-model.zh.md)，现行设置下的结果见 [docs/06-results.zh.md](docs/06-results.zh.md)。18 项特征和收发历史的全语料结果由 `tests/` 用哈希锁定，两种向量用一组参考向量检查（余弦相似度须大于 0.9999）。
