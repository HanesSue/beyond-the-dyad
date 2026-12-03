"""核查实验输出与Notebook；执行副本只写到outputs，源Notebook保持无输出。

    uv run python project/scripts/verify_workspace.py
    uv run python project/scripts/verify_workspace.py --notebooks
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from _shared import OUTPUTS, ROOT, new_run_dir, sha256, verify_run_manifest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks", action="store_true")
    parser.add_argument("--check-current-code", action="store_true")
    args = parser.parse_args()
    verified = []
    for name in ("model_comparison", "model_recovery", "reorganization-audit"):
        for path in sorted((OUTPUTS / name).glob("**/manifest.json")):
            verify_run_manifest(path.parent, check_current_code=args.check_current_code)
            verified.append(path.relative_to(ROOT).as_posix())
    import nbformat
    sources = sorted((ROOT / "project/notebooks").glob("*.ipynb"))
    out = new_run_dir("workspace-verification")
    reports = []
    if args.notebooks:
        # 验证路径不应偷偷触发编码器下载；先确认当前两套完整缓存。
        from beyond_the_dyad import embeddings
        from beyond_the_dyad.diplomacy import Processor
        messages = Processor().load()
        for name in embeddings.ENCODERS:
            embeddings.cached_metadata(messages, name)
        from nbclient import NotebookClient
        from jupyter_client import KernelManager
        for variable, folder in (("IPYTHONDIR", "ipython"), ("MPLCONFIGDIR", "matplotlib"),
                                 ("JUPYTER_RUNTIME_DIR", "runtime")):
            path = ROOT / ".cache/workspace-verification" / folder
            path.mkdir(parents=True, exist_ok=True)
            os.environ[variable] = str(path)
    for path in sources:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        # 源文件按项目约定保持可提交状态。
        if any(c.get("outputs") or c.get("execution_count") is not None for c in notebook.cells if c.cell_type == "code"):
            raise ValueError(f"源Notebook有输出，请先清空后保存：{path.name}")
        source_hash = sha256(path)
        if args.notebooks:
            km = KernelManager(kernel_name="python3")
            km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
            def progress(cell, cell_index):
                if cell.cell_type == "code":
                    print(f"{path.name} cell {cell_index}", flush=True)
            try:
                NotebookClient(notebook, km=km, timeout=600, resources={"metadata": {"path": str(ROOT)}},
                               on_cell_start=progress).execute()
            finally:
                if km.has_kernel:
                    km.shutdown_kernel(now=True)
            nbformat.validate(notebook)
            nbformat.write(notebook, out / path.name)
            cells = [c for c in notebook.cells if c.cell_type == "code"]
            assert all(c.execution_count is not None for c in cells)
            assert not any(o.output_type == "error" for c in cells for o in c.outputs)
            assert sha256(path) == source_hash
        reports.append({"source": path.relative_to(ROOT).as_posix(), "source_sha256": source_hash,
                        "executed": args.notebooks, "code_cells": sum(c.cell_type == "code" for c in notebook.cells),
                        "executed_copy_sha256": sha256(out / path.name) if args.notebooks else None})
    write_json(out / "verification.json", {"verified_manifests": verified, "notebooks": reports,
                                          "scope": "Technical verification; does not establish scientific conclusions"})
    print(f"核查{len(verified)}份结果manifest、{len(reports)}个Notebook：{out}")


if __name__ == "__main__":
    main()
