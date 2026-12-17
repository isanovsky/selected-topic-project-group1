"""Execute the notebooks in order and save them with their outputs.

Usage (from the project root):
    python tools/run_notebooks.py            # all three notebooks
    python tools/run_notebooks.py 01 03      # only the notebooks whose names start with 01 or 03

Every notebook writes its figures to figures/ and its tables to results/. Total runtime is roughly
two minutes on a laptop CPU (no GPU needed). Notebook 02 reads results/01_carry.json and notebook 03
reads results/02_carry.json, so after a change run them in order.
"""
import sys
import time
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def main(prefixes):
    paths = sorted(NB_DIR.glob("*.ipynb"))
    if prefixes:
        paths = [p for p in paths if any(p.name.startswith(x) for x in prefixes)]
    if not paths:
        sys.exit("no notebooks found; run tools/build_notebooks.py first")
    total = time.time()
    for p in paths:
        t = time.time()
        print(f"running {p.name} ...", flush=True)
        nb = nbf.read(p, as_version=4)
        NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}}).execute()
        nbf.write(nb, p)
        print(f"  done in {time.time() - t:.0f} s", flush=True)
    print(f"all notebooks executed in {time.time() - total:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
