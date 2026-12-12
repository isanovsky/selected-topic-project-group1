"""(Re)generate the four notebooks in notebooks/ from the specifications in this folder.

Usage (from the project root):
    python tools/build_notebooks.py          # all four notebooks
    python tools/build_notebooks.py 04       # only notebooks whose names start with 04

The notebooks are written without outputs; run tools/run_notebooks.py to execute them.
"""
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nb01_eda  # noqa: E402
import nb02_audit  # noqa: E402
import nb03_transitions  # noqa: E402
import nb04_diagnostics  # noqa: E402
from nbtools import notebook  # noqa: E402

NOTEBOOKS = {
    "01_EDA.ipynb": nb01_eda.CELLS,
    "02_Replication_Leakage_Audit.ipynb": nb02_audit.CELLS,
    "03_Transition_Detection.ipynb": nb03_transitions.CELLS,
    "04_Model_Diagnostics.ipynb": nb04_diagnostics.CELLS,
}


def main(prefixes):
    out = HERE.parent / "notebooks"
    out.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        if prefixes and not any(name.startswith(x) for x in prefixes):
            continue
        nb = notebook(cells)
        nbf.validate(nb)
        nbf.write(nb, out / name)
        print(f"wrote notebooks/{name} ({len(cells)} cells)")


if __name__ == "__main__":
    main(sys.argv[1:])
