"""Build notebooks/ch05_grpo_colab.ipynb from code/ch05_grpo_colab.py (sections start with
'# ---...--- N. Title'). The install line becomes a live pip cell. Usage: python code/make_colab_notebook.py
"""
import re
from pathlib import Path

import nbformat

BOOK = Path(__file__).resolve().parents[1]
src = (BOOK / "code" / "ch05_grpo_colab.py").read_text()
body = src[src.index('"""', 3) + 3:]
parts = re.split(r"^# -{10,} (.+)\n", body, flags=re.M)

intro = """# GRPO on GSM8K with TRL (free Colab T4)

Companion notebook for Chapter 5 of *Rewarded to Reason*. It trains Qwen2.5-0.5B-Instruct with GRPO and LoRA on 1,000 GSM8K questions (8 answers per question, 250 steps of 4 questions), with a correctness reward and a small format reward, and plots reward, KL, entropy and answer length. It measures greedy accuracy on 200 test questions before and after.

**Status (18 Dec 2026):** written against trl 1.20.0, peft 0.22.0, transformers 5.27.1 and datasets 5.2.0; every argument name was checked against the installed TRL. The code path was run for 2 steps on a CPU with a tiny test model. **It has not been run on a T4**, so no timing or accuracy from it is quoted in the book yet. If a step fails on a newer TRL, pin the versions in the first cell.

Runtime → Change runtime type → T4 GPU, then run all cells."""
cells = [nbformat.v4.new_markdown_cell(intro)]
for title, code in zip(parts[1::2], parts[2::2]):
    code = code.strip()
    if title.startswith("0."):
        code = code.lstrip("# ").strip()
    cells.append(nbformat.v4.new_markdown_cell(f"## {title.strip()}"))
    cells.append(nbformat.v4.new_code_cell(code))
nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata.update({"kernelspec": {"name": "python3", "display_name": "Python 3"},
                    "accelerator": "GPU", "colab": {"gpuType": "T4"}})
out = BOOK / "notebooks" / "ch05_grpo_colab.ipynb"
nbformat.write(nb, out)
print("wrote", out)
