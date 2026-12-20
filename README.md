# LLM Post-Training: Rewarded to Reason (companion code)

Companion code for *LLM Post-Training: Rewarded to Reason* by Sanjiv Kumar Jha, a Step by Step book (2026). Every number and figure in the book is printed by a script here.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python code/ch01.py          # one script per chapter
```

The notebooks in `notebooks/` mirror the scripts. Everything runs on a laptop CPU; no GPU or cloud account is needed.

**Training run:** `notebooks/ch05_grpo_local.ipynb` (script `code/ch05_grpo_local.py`) trains Qwen2.5-0.5B-Instruct with GRPO and LoRA on GSM8K for 40 steps. It saves a checkpoint every 5 steps and resumes if stopped. The book's numbers from this run are in `code/out/ch05_grpo_local_numbers.json` and `code/out/ch05_grpo_local_log.csv`.

The model (Qwen2.5-0.5B-Instruct, Apache 2.0) and datasets (GSM8K, UltraFeedback binarized, both MIT) download from the Hugging Face Hub at pinned revisions on first run; they are not redistributed here.

## License

The code is released under the MIT License (see `LICENSE`). The model and datasets keep their own licenses, listed above.
