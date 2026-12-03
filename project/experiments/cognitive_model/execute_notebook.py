"""Execute the main notebook in its actual registered Jupyter kernel."""

import os
from datetime import datetime,timezone
from pathlib import Path

from .data import ROOT,write_json,sha


def main():
    cache=ROOT/".cache/cognitive"
    for key,folder in (("IPYTHONDIR","ipython"),("MPLCONFIGDIR","matplotlib"),
                       ("JUPYTER_RUNTIME_DIR","jupyter-runtime"),("JUPYTER_CONFIG_DIR","jupyter-config")):
        path=cache/folder;path.mkdir(parents=True,exist_ok=True)
        os.environ[key]=str(path)
    import nbformat
    from nbclient import NotebookClient
    path=ROOT/"project/notebooks/02-cognitive-modeling-main.ipynb"
    notebook=nbformat.read(path,as_version=4)
    def progress(cell,cell_index):
        if cell.cell_type=="code": print(f"Executing notebook cell {cell_index}",flush=True)
    client=NotebookClient(notebook,timeout=600,kernel_name="beyond-dyad-cognitive",
        resources={"metadata":{"path":str(ROOT)}},on_cell_start=progress)
    client.execute()
    nbformat.validate(notebook)
    nbformat.write(notebook,path)
    errors=[output for cell in notebook.cells if cell.cell_type=="code" for output in cell.get("outputs",[]) if output.output_type=="error"]
    assert not errors
    report={"executed_at_utc":datetime.now(timezone.utc).isoformat(),"notebook":str(path.relative_to(ROOT)),
        "sha256":sha(path),"kernel":"beyond-dyad-cognitive","code_cells":sum(c.cell_type=="code" for c in notebook.cells),
        "all_cells_completed":True,"error_outputs":0,
        "scope":"Notebook execution check; consult its saved configuration, switch cells and run manifest for the actual experiment scope"}
    out=ROOT/"project/results/cognitive_model"
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"notebook_execution.json",report)
    print(report,flush=True)


if __name__=="__main__":main()
