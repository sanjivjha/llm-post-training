"""Build notebooks/chNN.ipynb from code/chNN.py so the two never drift.

Sections in a chapter script are separated by a three-line banner:
    # ------...
    # N. Title
    # ------...
Each section becomes a markdown heading plus one code cell. The first cell sets
the path so the notebook runs from notebooks/ (or Colab after cloning the repo).
Usage: python code/make_notebook.py ch01 [--run]
"""
import re
import sys
from pathlib import Path

import nbformat

BOOK = Path(__file__).resolve().parents[1]
name = sys.argv[1]
src = (BOOK / "code" / f"{name}.py").read_text()

doc = re.match(r'"""(.*?)"""', src, re.S).group(1).strip()
body = src[src.index('"""', 3) + 3:]
banner = re.compile(r"^# -{10,}\n# (.+)\n# -{10,}\n", re.M)
parts = banner.split(body)

setup = ("import sys\nfrom pathlib import Path\n"
         "CODE = (Path.cwd().parent / 'code') if (Path.cwd().parent / 'code').exists() else Path('code')\n"
         "sys.path.insert(0, str(CODE.resolve()))\n")
head = parts[0].replace("sys.path.insert(0, str(Path(__file__).resolve().parent))\n", "")

cells = [nbformat.v4.new_markdown_cell(f"# {name}\n\n{doc}\n\nCPU only. Mirrors `code/{name}.py` "
                                       "cell by cell; the printed numbers are the ones the chapter cites.")]
cells.append(nbformat.v4.new_code_cell(setup + head.strip()))
for title, code in zip(parts[1::2], parts[2::2]):
    cells.append(nbformat.v4.new_markdown_cell(f"## {title.strip()}"))
    cells.append(nbformat.v4.new_code_cell(code.strip()))

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = BOOK / "notebooks" / f"{name}.ipynb"
if "--run" in sys.argv:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(BOOK / "notebooks")}}).execute()
nbformat.write(nb, out)
print("wrote", out)
