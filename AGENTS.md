# AGENTS.md

本文件是 Beyond the Dyad 项目的约束，供所有组员和所有 AI 编程代理（Codex、Cursor、GitHub Copilot、Claude Code、Gemini CLI 等）遵守。各工具自己的指令或记忆文件（`CLAUDE.md`、`GEMINI.md`、`.github/copilot-instructions.md`）只引用本文件，不另写规则。项目级的新约定写进本文件；只存在个人 AI 记忆里的约定，其他组员和工具看不到。

项目简介和用法见 [README.md](README.md)，研究问题和文档地图见 [project/docs/README.md](project/docs/README.md)。

## 目录与放置

| 位置 | 放什么 | 规则 |
| --- | --- | --- |
| `datasets/diplomacy/` | 原始语料（JSONL） | 只读，不改不增。用 `beyond_the_dyad.diplomacy.Processor` 读取；`csv/` 是旧导出，不要使用 |
| `project/src/beyond_the_dyad/` | 核心包：后续研究复用的代码 | 每个改动都要有测试；不放一次性分析、不写文件到仓库 |
| `project/experiments/` | 实验脚本 | 不进核心包；调用核心包完成测量；共用工具放 `_shared.py`、`_consistency.py`，认知模型的模块放 `cognitive_model/` |
| `project/experiments/materials/` | 人工材料：审阅过的三元组、人工标注 | 随 git 保存；修改时记下谁、何时、为什么 |
| `project/scripts/` | 为文档出图出表的分析脚本 | 文档引用的图写到 `project/docs/assets/` |
| `project/tests/` | pytest 测试 | 参考数据放 `project/tests/data/`，保持在 KB 级 |
| `project/notebooks/` | 检查用 notebook | 提交前清空输出 |
| `project/outputs/` | 实验与脚本的运行结果 | 被 git 忽略，不提交 |
| `.cache/` | 向量缓存等可再生的中间文件 | 被 git 忽略，不提交 |
| `project/docs/` | 文档 | 见下文“文档” |

## 不重复造轮子

- 读语料用 `diplomacy.Processor`，每条消息之前的收发历史用 `exposure.Exposure`，18 项特征用 `features`，风格向量用 `embeddings`（sentence-transformers，模型版本已固定）。不要另写一套读取、特征、历史或编码。
- 新增工具之前，先看核心包和 `project/experiments/_shared.py`、`_consistency.py` 里有没有现成的；能用成熟的库就不要手写。
- 18 项特征的规则定义见 `project/docs/06-interpretable-feature-spec.zh.md`。

## 环境：只用 uv

- Python 3.12（见 `.python-version`）。依赖只写在 `pyproject.toml`，版本锁在 `uv.lock`，两者一起提交。
- 常用命令（在仓库根目录）：

  ```sh
  uv sync                                  # 核心依赖和开发工具
  uv sync --extra embed                    # 风格向量（torch、sentence-transformers）
  uv sync --extra embed --extra convokit   # 再加 ConvoKit 实验
  uv run pytest
  uv run python project/experiments/<脚本>.py
  ```

- 加依赖：`uv add 包名`；可选依赖 `uv add --optional <组名> 包名`；开发工具 `uv add --dev 包名`。
- 禁止 `pip install`、另建虚拟环境、新增 `requirements*.txt`，也不要在代码里安装包。
- `uv sync` 会让环境与声明完全一致：不带 `--extra` 时，之前装的可选依赖会被卸载。

## 跨平台

组员同时使用 Windows 和 macOS。

- 读写文本一律指定 `encoding="utf-8"`。Windows 的默认编码不是 UTF-8，语料里有表情和非 ASCII 字符。
- 路径用 `pathlib`，不要写死绝对路径或某台机器上的目录。
- 文档里的命令写成 `uv run python ...`，不要写 `.venv/bin/python`、`python3` 或只能在一种 shell 里运行的命令。
- 行尾由 `.gitattributes` 统一为 LF，不要改它。

## 运行结果与大文件

- 实验和脚本的运行结果写到 `project/outputs/<实验名>/`，不提交。唯一的例外是 `project/scripts/` 生成、并被文档引用的图，放在 `project/docs/assets/`。
- 模型、向量和其他下载或生成的大文件放 `.cache/` 或 HuggingFace 的默认缓存，不提交。
- 提交前看 `git status`，确认没有运行结果、缓存、数据副本、大文件或密钥。

## 测试

- 提交前运行 `uv run pytest`。需要下载模型的测试标记为 `embed`，没装 embed 时会自动跳过。
- 核心包的改动要加或更新测试。`features` 和 `exposure` 的全语料结果用 SHA256 锁定；有意修改规则时更新哈希，并在提交说明里写清楚改了什么、影响哪些特征。

## 文档

- `project/docs/` 用中文；论文在 `project/docs/paper/`，用英文和 ACM sigconf 格式，篇幅精炼。
- 现行方案写在 `project/docs/` 的编号文档里，按主题组织。不要每做一步就新建一份编号文档；过程性的讨论写进已有文档、PR 说明或 `project/docs/research-log/`。
- `project/docs/README.md` 里的项目阶段、任务状态和组员决定，只在组员明确同意后修改。记录决定时写清楚是谁、在什么时候做的决定。与你对话的那位组员，不代表全组。
- 文档里的链接用相对路径；要引用已从仓库删除的文件，用指向具体 commit 的 GitHub 永久链接。

## Git 协作

- 在分支上工作，通过 PR 合并到 `main`。不要直接推送 `main`，不要对共享分支 force push。
- 不要提交密钥、token 或个人信息；`.env` 已被忽略。

## 对 AI 代理的额外要求

- 开始工作前读本文件和 `README.md`。不确定文件放哪里、改动是否越界时，先问组员。
- 汇报时说明实际运行了哪些命令、下载了什么、改了哪些文件；没有运行验证的部分要明确说出来。
- 运行会下载大模型或长时间占用 CPU 的任务之前，先告诉组员。
- 只改任务需要的部分，不要顺手重构或重排无关代码和文档。
- 组员提出新的项目级约定时，写进本文件。只对某位组员个人适用的偏好，可以留在你自己工具的个人记忆里。
