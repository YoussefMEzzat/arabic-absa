# PROGRESS (resume file)

Python env: `C:/Users/dell/miniconda3/envs/absa/python.exe` (conda env `absa`, Python 3.11, CUDA torch).
Kaggle CLI: `python tools/kaggle_cli.py <args>` (uses OAuth + Windows cert store).
Notebook source: `notebook/Arabic_ABSA_Review_Intelligence.py` (jupytext percent). Run as script with env
`FAST_DEV_RUN=1|0 LOAD_TRAINED=0|1`. Training skips any model whose weights already exist.

## Phase 0 - Preflight: DONE
Local GPU RTX 3060 Laptop 6 GB is usable -> training runs locally (see DECISIONS). Kaggle CLI works via wrapper.
Disk: D 17 GB free, C 43 GB free. Datasets downloaded to data/raw (SemEval zip, HARD rar extracted with WinRAR UnRAR).

## Phase 1 - Data: DONE
SemEval parsed with all brief counts asserted in code (notebook 3.1-3.4); traps measured (18.7% non-boundary spans,
5 leaked sentences removed). HARD sample (20 hotels x 300) saved to data/hard_sample.parquet. EDA figures checked.

## Phase 2 - SVM baselines + evaluation code: DONE
Notebook section 5: metrics library (multi-label, sentiment, span F1, triples, bootstrap) + SVM A/B tuned on dev.

## Phase 3 - Notebook skeleton with FAST_DEV_RUN: DONE (sections 1-9)
FAST_DEV_RUN=1 runs sections 1-9 end to end (log outputs/logs/fastdev_run1.log). Sections 10-15 added next.

## Phase 4 - BiLSTM: DONE
Task A micro-F1 0.498 (below SVM 0.586, discussed); Task B acc 0.784. Checkpoints models/bilstm_task_a|b.pt.

## Phase 5 - Transformers A/B/C: DONE
AraBERT wins A and B on dev; 3 seeds; Task C AraBERT. Final weights models/task_a|b|c with absa_meta.json.

## Phase 6 - Evaluation + corpus + RAG: DONE
E2E, bootstrap, ablation, error analysis (90 mistakes, preliminary labels, team check pending), DB (no-complaint placeholders skipped, D17),
Spearman, hybrid retriever, judging sheet. Log: outputs/logs/full_train.log.

## Phase 7 - Agents: DONE
Qwen3-4B 4-bit; 30 tasks x 3 modes evaluated (outputs/agent_eval_results.json, traces in outputs/traces); injection test.

## Phase 8 - App: DONE
All 3 tabs exercised through gradio_client (analyse, dashboard, live agent) + saved runs dropdown.

## Phase 9 - Docs: DONE
README, DISCUSSION_PREP, DEMO_SCRIPT, SUBMISSION_CHECKLIST rendered from outputs/metrics.json by tools/render_docs.py.

## Phase 10 - Final run: DONE
Private Kaggle kernel yousefmohamedezzat/arabic-absa-final-notebook (T4) ran cleanly; submitted .ipynb executed locally
with nbconvert because the CLI cannot fetch the executed copy (D22). 63/63 code cells, 0 errors.

## Phase 11 - Package: DONE
submission.zip built by tools/build_submission.py.
