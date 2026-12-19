# Arabic Aspect-Based Review Intelligence System (with an Agentic AI analyst)

NLP final project - AASTMT, College of Artificial Intelligence. Lecturer: Dr. Hany Hanafy, TA: Eng. Belal Sameh.
Team: Youssef Mohamed Ezzat (231007758), Hassan Gebril (231011262), Nour Eldin (231010254).

The system reads Arabic hotel reviews (MSA and dialect), detects **which aspects** are discussed (34 SemEval categories
-> 9 business aspects), the **sentiment of each aspect** and the **exact words** reviewed. It runs over 6,000 real
reviews into SQLite + a hybrid search index, and a **Planner -> Analyst (tools) -> Verifier** team of agents built on a
local open-source LLM answers a hotel manager's questions with verified numbers and cited evidence.

## Results

Tasks A–C and end-to-end scores use the official SemEval-2016 Arabic Hotels test set.
The separate agent evaluation uses 30 questions over the HARD sample. Its reference answers
come from the prediction database, so agent success measures agreement with that evidence.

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

The results table comes from [metrics.json](outputs/metrics.json). The agent answered 22 of 30 tasks
successfully, including 3 of 8 comparisons. It incorrectly refused 6 of 24 answerable questions.
See the [error analysis](errors.md) and [validation notes](docs/HASSAN_VALIDATION.md) for sampling
limitations and the status of human review.

## Inspect the saved results

Open the [executed notebook](notebook/Arabic_ABSA_Review_Intelligence.ipynb) without running it.
Section 12 shows Arabic examples, including failures, and saved agent traces. Use
`python tools/check_submission.py` to check notebook consistency, saved model outputs, database,
retrieval index, agent traces and the local model inventory. Run `python tools/check_hassan.py` for
the CPU replay of sections 3, 4, 8.5 and 8.7. Neither check downloads models.

The local submission ZIP includes `Arabic_ABSA_Replay.mp4`, a silent, Arabic-captioned walkthrough
of the saved examples and evaluation (4 min 16 s). To rebuild the ZIP, place that MP4 inside
`submission/`, restore the weights, then run `python tools/build_submission.py`. The video and ZIP
stay outside version control. E5 and Qwen are external base models and download separately for live use.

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

* **Demo app** — restore the final weights first, then run `python app/app.py --no-llm` for the
  analyser, dashboard and saved runs. This mode still loads the ABSA models and uses multilingual E5
  for live search. Run `python app/app.py` for live Qwen answers on compatible hardware.
* **Full notebook** — restore the models and run logs below. From the repository root, run
  `jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 notebook/Arabic_ABSA_Review_Intelligence.ipynb`.
  The default is `LOAD_TRAINED=1`. The first run needs access to Hugging Face unless dependencies are
  cached. Work on a copy because execution writes metrics and predictions. The notebook still runs
  a live Qwen injection test. After execution, run `python tools/render_docs.py` to convert empty
  cross-task metric cells to JSON null and refresh the generated documents.
* **Training experiments** — in a separate copy, use a fresh `models/` and `outputs/` directory
  and set `LOAD_TRAINED=0`. Existing checkpoints are reused. A small training run needs both
  `FAST_DEV_RUN=1` and `LOAD_TRAINED=0`. This still requires model downloads.
* **Kaggle:** upload the folder as a private dataset and run the notebook with a T4 GPU and internet enabled; the first
  cell copies the assets into `/kaggle/working`.

Hardware used: one NVIDIA RTX 3060 Laptop GPU (6 GB). The LLM (Qwen3-4B-Instruct-2507) runs locally in 4-bit.

## Weights

For a Git checkout, download the transformer files from Google Drive. A package built with
`python tools/build_submission.py` requires all three final checkpoints and ten run logs.
https://drive.google.com/drive/folders/1g1nQaLVkAwtZ1REOcwf8L75iGeGrF22p

The Drive folder holds one `models/` folder with:

* `models/task_a`, `models/task_b`, `models/task_c`: the final models (needed by the demo app and the notebook).
* `models/runs/`: retain each run's `train_log.json` alongside the corresponding files in
  `outputs/predictions/`. Section 8.6 uses the recorded timings when comparison weights are absent.

Put them in the `models/` folder at the root of this repository, next to the BiLSTM checkpoints that are already there:

```
models/
  bilstm_task_a.pt, bilstm_task_b.pt     already in this repository
  task_a/  task_b/  task_c/              from Drive
  runs/                                  from Drive
```

If Drive splits the download, extract the parts into the same place. Run
`python tools/check_submission.py --require-weights` to verify all three final checkpoints and the ten
training logs. Loading trained neural models still runs the small SVM fits.

## Datasets and licences

* SemEval-2016 Task 5, Arabic Hotels (Al-Smadi et al.), from https://github.com/msmadi/ABSA-Hotels - MIT licence.
* HARD, Hotel Arabic-Reviews Dataset (Elnagar et al., 2018), from https://github.com/elnagara/HARD-Arabic-Dataset -
  research use as stated by the authors; we ship only a 6,000-review sample (`data/hard_sample.parquet`).
* Pre-trained models: AraBERTv0.2 (aubmindlab), MARBERTv2 (UBC-NLP), multilingual-e5-small (intfloat),
  Qwen3-4B-Instruct-2507 (Qwen, Apache-2.0). Downloaded from the Hugging Face Hub.

## Honesty notes

* Task A thresholds were tuned on the development split, grouped by review. Four sentence texts also
  occur in training under other reviews. Section 8.5 repeats the development comparison without those
  four rows using saved predictions. The official test split is separate.
* The [team checklist](TODO_HUMANS.md) tracks pending human review. Retrieval precision uses predicted
  labels as a proxy until humans provide relevance judgments.
