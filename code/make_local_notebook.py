"""Build notebooks/ch05_grpo_local.ipynb from code/ch05_grpo_local.py (sections start with
'# ---...--- N. Title'). Usage: python code/make_local_notebook.py
"""
import re
from pathlib import Path

import nbformat

BOOK = Path(__file__).resolve().parents[1]
src = (BOOK / "code" / "ch05_grpo_local.py").read_text()
body = src[src.index('"""', 3) + 3:]
parts = re.split(r"^# -{10,} (.+)\n", body, flags=re.M)

intro = """# A small GRPO run on a laptop CPU

Companion notebook for Chapter 5 of *LLM Post-Training: Rewarded to Reason*, section 5.8. It trains Qwen2.5-0.5B-Instruct with GRPO and LoRA on GSM8K questions of at most two calculations: 40 steps, each with 2 questions and 8 answers per question, and a correctness reward. It plots reward, the share of zero-variance groups, KL and answer length, and measures greedy accuracy on 50 test questions before and after, scored strictly (answer on a `#### <number>` line) and leniently (last number anywhere).

No GPU and no cloud account are needed. On 2 CPU cores the whole notebook took about two hours (127 minutes of training); a laptop with more cores is faster. It saves a checkpoint every 5 steps and resumes if stopped. Install once:

```
pip install "torch>=2.16" "transformers==5.27.1" "datasets==5.2.0" "trl==1.20.0" "peft==0.22.0" pandas matplotlib
```"""
cells = [nbformat.v4.new_markdown_cell(intro)]
for title, code in zip(parts[1::2], parts[2::2]):
    cells.append(nbformat.v4.new_markdown_cell(f"## {title.strip()}"))
    cells.append(nbformat.v4.new_code_cell(code.strip()))
nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata.update({"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = BOOK / "notebooks" / "ch05_grpo_local.ipynb"
nbformat.write(nb, out)
print("wrote", out)
