"""(Re)generate the three notebooks in notebooks/ from the specifications in this folder.

Usage (from the project root):
    python tools/build_notebooks.py          # all three notebooks
    python tools/build_notebooks.py 03       # only notebooks whose names start with 03

The notebooks are written without outputs; run tools/run_notebooks.py to execute them.
"""
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nb01_eda  # noqa: E402
import nb02_improvements  # noqa: E402
import nb03_validation  # noqa: E402
from nbtools import notebook  # noqa: E402

NOTEBOOKS = {
    "01_EDA.ipynb": nb01_eda.CELLS,
    "02_Helmet_Improvements.ipynb": nb02_improvements.CELLS,
    "03_Validation.ipynb": nb03_validation.CELLS,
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
