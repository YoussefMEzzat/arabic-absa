# Run instructions

How to install, check and run the Arabic ABSA Review Intelligence project. Commands are run from the
repository root. Sections 2 to 4 (app in `--no-llm` mode) were re-run during the review on 20 Dec 2026 (see
[TEST_REPORT.md](TEST_REPORT.md)). Sections 3 to 5 need the fine-tuned weights and, for live agents, a GPU.

## 1. Requirements

| Item | Needed for | Notes |
|---|---|---|
| Python 3.11 (tested by the team) | everything | The offline checks and tests also ran on Python 3.13 with the pinned packages. |
| `pip install -r requirements.txt` | everything | `torch` comes from the PyTorch index (see below). `bitsandbytes` is only used by the 4-bit LLM. |
| Fine-tuned weights `models/task_a`, `models/task_b`, `models/task_c` (~258 MB each) | app, notebook re-run | Not in Git. Download from the [project Drive folder](https://drive.google.com/drive/folders/1g1nQaLVkAwtZ1REOcwf8L75iGeGrF22p). |
| Internet access to Hugging Face, first run only | app, notebook | Downloads `intfloat/multilingual-e5-small` (retrieval) and `Qwen/Qwen3-4B-Instruct-2507` (agents). |
| NVIDIA GPU with ~6 GB VRAM | live agents | The LLM loads in 4-bit on `cuda:0`. Without a GPU, run the app with `--no-llm`. |

## 2. Offline setup and checks (no weights, no GPU, no downloads)

```bash
conda create -n absa python=3.11 -y && conda activate absa
pip install torch --index-url https://download.pytorch.org/whl/cu126   # or .../whl/cpu for CPU only
pip install -r requirements.txt
pip install pytest

python tools/check_submission.py   # notebook/.py/app agreement, SQLite integrity, 90 saved agent runs, predictions
python tools/check_hassan.py       # CPU replay of notebook sections 3, 4, 8.5, 8.7 (about 30 s)
python -m pytest tests -q          # 19 unit/integration tests added in this review (about 5 s)
```

Expected: `Offline checks passed.`, `Hassan section checks passed.`, `19 passed`.
`check_submission.py` prints `External model assets absent: 25` until the weights are restored; that is not an error.

## 3. Restore the weights

Download the `models` folder from Drive and merge it into the repository's `models/` folder:

```
models/
  bilstm_task_a.pt, bilstm_task_b.pt     already in Git
  task_a/  task_b/  task_c/              from Drive (config, tokenizer, model.safetensors, absa_meta.json)
  runs/                                  from Drive (ten train_log.json files)
```

Then verify: `python tools/check_submission.py --require-weights`.

## 4. Run the demo app (Gradio)

```bash
python app/app.py --no-llm     # tabs 1-2 live + saved agent runs; CPU is enough
python app/app.py              # adds live agents (Qwen3-4B, 4-bit, needs CUDA)
python app/app.py --share      # public link (Kaggle / Colab)
```

Open http://127.0.0.1:7860. Tabs:
1. **حلل ريفيو** — paste an Arabic review; the three fine-tuned models return aspects, polarity and highlighted target words.
2. **لوحة الفندق** — pick one of the 20 HARD hotels; shows % positive/negative per aspect, the priority ranking, top complaints and example quotes.
3. **اسأل الوكيل** — ask a manager question; Planner -> Analyst (tools) -> Verifier, with the trace. In `--no-llm` mode choose a saved run from the dropdown.

## 5. Re-run the notebook

```bash
# work on a copy: execution rewrites outputs/metrics.json and predictions
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 notebook/Arabic_ABSA_Review_Intelligence.ipynb
python tools/render_docs.py      # refresh README / docs numbers from metrics.json
```

* `LOAD_TRAINED=1` (default) reloads the final weights; `LOAD_TRAINED=0 FAST_DEV_RUN=1` runs a small training smoke test.
* The notebook source of truth is `notebook/Arabic_ABSA_Review_Intelligence.py` (jupytext). After editing a cell marked
  `# [export]`, run `python tools/export_runtime.py` to regenerate `app/runtime.py`.
* Kaggle: upload the folder as a private dataset, enable a T4 GPU and internet, run the notebook.

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `OSError: models/task_a does not appear to have a file named config.json` | Weights not restored (section 3). |
| Hang or error downloading `multilingual-e5-small` | No access to Hugging Face. Large files come from `*.xethub.hf.co` / `*.cdn.hf.co`, not only huggingface.co — allow those behind a firewall, or set `HF_HOME` to a cache that already has the model. |
| `bitsandbytes` / CUDA error when asking the agent | No GPU. Use `--no-llm`. |
| `Stale app/runtime.py` from `check_submission.py` | The notebook `.py` was edited without re-exporting: run `python tools/export_runtime.py`. |
| SSL errors behind a proxy (Windows) | See DECISIONS D02/D05 (`truststore`). |
