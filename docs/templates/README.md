# Arabic Aspect-Based Review Intelligence System (with an Agentic AI analyst)

NLP final project - AASTMT, College of Artificial Intelligence. Lecturer: Dr. Hany Hanafy, TA: Eng. Belal Sameh.
Team: Youssef Mohamed Ezzat (231007758), Hassan Gebril (231011262), Nour Eldin (231010254).

The system reads Arabic hotel reviews (MSA and dialect), detects **which aspects** are discussed (34 SemEval categories
-> 9 business aspects), the **sentiment of each aspect** and the **exact words** reviewed. It runs over 6,000 real
reviews into SQLite + a hybrid search index, and a **Planner -> Analyst (tools) -> Verifier** team of agents built on a
local open-source LLM answers a hotel manager's questions with verified numbers and cited evidence.

## Headline results (SemEval-2016 Arabic hotels, official test set)

| | metric | value |
|---|---|---|
| Task A aspect detection, {{transformers.winner.A}} | micro-F1 @34 / @9 aspects | {{final.taskA.34.micro_f1}} / {{final.taskA.9.micro_f1}} |
| Task A, mean ± std over {{transformers.seed_summary.A.n_seeds}} seeds | micro-F1 @34 | {{transformers.seed_summary.A.test_micro_f1_34.mean}} ± {{transformers.seed_summary.A.test_micro_f1_34.std}} |
| Task A, TF-IDF + SVM baseline | micro-F1 @34 | {{comparison.A.SVM.test_micro_f1_34}} |
| Task B aspect sentiment, {{transformers.winner.B}} (all 2,604 gold opinions) | accuracy / macro-F1 | {{final.taskB.accuracy}} / {{final.taskB.macro_f1}} |
| Task B, mean ± std over {{transformers.seed_summary.B.n_seeds}} seeds | macro-F1 | {{transformers.seed_summary.B.test_macro_f1.mean}} ± {{transformers.seed_summary.B.test_macro_f1.std}} |
| Task C target extraction, {{taskC.encoder}} | exact / partial span F1 | {{final.taskC.exact.f1}} / {{final.taskC.partial.f1}} |
| End-to-end (sentence, aspect, polarity) | F1 @34 / @9 | {{e2e.34.f1}} / {{e2e.9.f1}} |
| Agents, full system (30 tasks) | task success | {{pct:agent.eval.full.task_success}} |

All numbers are written by the notebook to `outputs/metrics.json`; this file is rendered from it by
`tools/render_docs.py`.

## Repository layout

```
notebook/Arabic_ABSA_Review_Intelligence.ipynb   executed notebook (outputs saved)  <- the submission
notebook/Arabic_ABSA_Review_Intelligence.py      jupytext source of the notebook
app/app.py, app/runtime.py                        Gradio demo; runtime.py is exported from the notebook
data/                                             SemEval XML + parsed CSV, hard_sample.parquet, agent_tasks.json, templates
models/task_a|task_b|task_c/                      final fine-tuned weights (fp16 safetensors) + tokenizer + thresholds/label maps
models/bilstm_task_a|b.pt                         BiLSTM checkpoints; models/runs/*/train_log.json = every training run
outputs/                                          metrics.json, figures, absa.sqlite, index, traces, reports, predictions
docs/DISCUSSION_PREP.md, docs/DEMO_SCRIPT.md      oral-exam preparation and video script
tools/                                            export_runtime.py, render_docs.py, kaggle_package.py, kaggle_cli.py
```

## How to run

```bash
conda create -n absa python=3.11 -y && conda activate absa
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

* **Demo app** (needs the weights in `models/` and `outputs/absa.sqlite`):
  `python app/app.py` (add `--share` on Kaggle/Colab, `--no-llm` to skip loading the LLM).
* **Notebook, loading the trained weights** (what the submitted notebook does): open it in Jupyter and run all, or
  `LOAD_TRAINED=1 jupyter nbconvert --to notebook --execute notebook/Arabic_ABSA_Review_Intelligence.ipynb`.
* **Retrain everything:** delete `models/` and `outputs/`, then run with `LOAD_TRAINED=0`. A smoke test on a tiny
  subset that finishes on a CPU: `FAST_DEV_RUN=1`. Weights that already exist are loaded, never retrained.
* **Kaggle:** upload the folder as a private dataset and run the notebook with a T4 GPU and internet enabled; the first
  cell copies the assets into `/kaggle/working`.

Hardware used: one NVIDIA RTX 3060 Laptop GPU (6 GB). The LLM (Qwen3-4B-Instruct-2507) runs locally in 4-bit.

## Weights

The transformer weights are too large for GitHub. Download them from Google Drive:
https://drive.google.com/drive/folders/1g1nQaLVkAwtZ1REOcwf8L75iGeGrF22p

The Drive folder holds one `models/` folder with:

* `models/task_a`, `models/task_b`, `models/task_c`: the final models (needed by the demo app and the notebook).
* `models/runs/`: the seed runs and the model comparison runs (needed to run the whole notebook with `LOAD_TRAINED=1`).

Put them in the `models/` folder at the root of this repository, next to the BiLSTM checkpoints that are already there:

```
models/
  bilstm_task_a.pt, bilstm_task_b.pt     already in this repository
  task_a/  task_b/  task_c/              from Drive
  runs/                                  from Drive
```

If Google Drive splits the download into several zip files, extract all of them into the same place. Check that
`models/task_a/model.safetensors` exists, then run with `LOAD_TRAINED=1` (the default): the saved weights are loaded
and nothing is retrained.

## Datasets and licences

* SemEval-2016 Task 5, Arabic Hotels (Al-Smadi et al.), from https://github.com/msmadi/ABSA-Hotels - MIT licence.
* HARD, Hotel Arabic-Reviews Dataset (Elnagar et al., 2018), from https://github.com/elnagara/HARD-Arabic-Dataset -
  research use as stated by the authors; we ship only a 6,000-review sample (`data/hard_sample.parquet`).
* Pre-trained models: AraBERTv0.2 (aubmindlab), MARBERTv2 (UBC-NLP), multilingual-e5-small (intfloat),
  Qwen3-4B-Instruct-2507 (Qwen, Apache-2.0). Downloaded from the Hugging Face Hub.

## Honesty notes

* Task A thresholds, epochs and every choice were tuned on a dev split (15% of train, grouped by review); the test set
  was used once per final model. Published numbers are cited for context only (different protocols).
* Things only humans can do are listed in `TODO_HUMANS.md` (team IDs, contributions table, Egyptian challenge set,
  retrieval relevance labels, re-checking the error-analysis labels, the video).
