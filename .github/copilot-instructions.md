# Copilot instructions

本项目的全部约束写在仓库根目录的 `AGENTS.md` 和 `WRITING.md`（文档撰写与行文），回答和修改代码前先读它们；与这里不一致时，以这两个文件为准。最容易出错的几条：

- 依赖只用 uv 管理（`uv add`、`uv sync`、`uv run`），不要 `pip install`，也不要另建虚拟环境。
- 读语料、历史、特征、风格向量和认知模型都用核心包 `beyond_the_dyad`，不要另写一套。
- 计算放进核心包 `src/beyond_the_dyad/`；`scripts/` 只放命令行入口，运行结果写到被忽略的 `outputs/`，不提交。不放 notebook。
- 读写文本一律 `encoding="utf-8"`；组员同时使用 Windows 和 macOS。
- 文档只写现行方案，按 `WRITING.md` 规定的主题组织；不要每做一步就新建一份编号文档。
