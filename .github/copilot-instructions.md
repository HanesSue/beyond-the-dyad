# Copilot instructions

本项目的全部约束写在仓库根目录的 `AGENTS.md`，回答和修改代码前先读它；与这里不一致时，以 `AGENTS.md` 为准。最容易出错的几条：

- 依赖只用 uv 管理（`uv add`、`uv sync`、`uv run`），不要 `pip install`，也不要另建虚拟环境。
- 读语料、历史、特征和风格向量都用核心包 `beyond_the_dyad`，不要另写一套。
- 实验脚本放 `project/experiments/`，不进核心包；运行结果写到被忽略的 `project/outputs/`，不提交。
- 读写文本一律 `encoding="utf-8"`；组员同时使用 Windows 和 macOS。
- 不要每做一步就新建一份编号文档；不要擅自改写 `project/docs/README.md` 里的项目阶段和组员决定。
