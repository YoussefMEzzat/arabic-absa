# Project review — Arabic Aspect-Based Review Intelligence System

Repository: `YoussefMEzzat/arabic-absa` · reviewed commit `1f94641` · 20 Dec 2026
NLP final project, AASTMT College of AI (Dr. Hany Hanafy, Eng. Belal Sameh). Team: Youssef Mohamed Ezzat, Nour Eldin, Hassan Gebril.

## 1. Overview

**Problem.** A hotel's star rating says *how* guests felt, not *why*. Arabic reviews mix MSA and dialect, discuss
several aspects per sentence, and are too many to read. A manager needs to know which aspect guests complain
about, how strongly, about which exact thing, and what to fix first.

**Solution.** Three fine-tuned Arabic models turn each sentence into (aspect, polarity, target words); the
predictions for 6,000 real Booking.com reviews (HARD) are stored in SQLite with a hybrid search index; a team of
three LLM agents (Planner → Analyst with 8 tools → Verifier) running on a local open-source model answers
manager questions with numbers and citations taken only from tool results.

## 2. Architecture

```
SemEval-2016 Arabic Hotels (XML)          HARD Booking.com reviews (6,000 sample, 20 hotels)
        │ parse, clean, split by review            │ clean, split sentences, skip "لا شيء"
        ▼                                          ▼
 Training (notebook §5-7)                   ABSAPipeline (app/runtime.py)
  SVM · BiLSTM+attention · AraBERT ·         Task A  AraBERT multi-label, 34 categories, per-class thresholds
  MARBERTv2 → final AraBERT A/B/C            Task B  AraBERT sentence-pair (sentence, Arabic category description) → pos/neg/neu
        │                                    Task C  AraBERT token tagger (BIO) on the same pair → target spans
        └──────────── models/task_a|b|c ────►       │
                                                    ▼
                                       outputs/absa.sqlite  (hotels, reviews, sentences,
                                       category_opinions, aspect_opinions, opinion_targets)
                                                    │
                                 HybridRetriever: BM25 + multilingual-E5 dense, Reciprocal Rank Fusion
                                                    │
                      AgentTools (8 read-only tools) ◄── AgentSystem: Planner → Analyst → Verifier
                                                    │        (Qwen3-4B-Instruct, local, 4-bit)
                                                    ▼
                         Gradio app (app/app.py): analyse a review · hotel dashboard · ask the agents
```

## 3. Technologies

| Layer | Tools |
|---|---|
| Language / runtime | Python 3.11, Jupyter (jupytext percent script = single source of truth) |
| Classical ML | scikit-learn TF-IDF + Linear SVM (One-vs-Rest for Task A) |
| Deep learning | PyTorch BiLSTM with attention pooling (written from scratch); Hugging Face Transformers: AraBERTv0.2, MARBERTv2 |
| Retrieval | rank-bm25, sentence-transformers `multilingual-e5-small`, RRF fusion |
| LLM / agents | Qwen3-4B-Instruct-2507 via Transformers + bitsandbytes 4-bit; native tool-calling chat template; RapidFuzz for hotel name matching |
| Storage | SQLite (read-only connections for the agents) |
| UI | Gradio 6 (RTL Arabic), matplotlib |
| Data | SemEval-2016 Task 5 Arabic Hotels (MIT), HARD (research use) |

## 4. Components

| File | Responsibility |
|---|---|
| `notebook/Arabic_ABSA_Review_Intelligence.py/.ipynb` | Whole study: data parsing and EDA, preprocessing, metrics, baselines, BiLSTM, transformers, evaluation, corpus inference, RAG, agents, agent evaluation, limitations (15 sections, 63 code cells) |
| `app/runtime.py` | Generated from the notebook cells marked `# [export]`: preprocessing, label maps, `ABSAPipeline`, `HybridRetriever`, `LocalLLM`, `AgentTools`, `AgentSystem`, `Trace` |
| `app/app.py` | Gradio demo, 3 tabs; streams the agent trace live; saved runs for `--no-llm` |
| `tools/check_submission.py` | Offline consistency checker (notebook ↔ script ↔ app ↔ docs, DB integrity, saved runs ↔ metrics, checkpoints) |
| `tools/check_hassan.py` | CPU replay of sections 3, 4, 8.5, 8.7 in an isolated temp dir |
| `tools/export_runtime.py`, `render_docs.py` | Code export; documentation rendered from `metrics.json` placeholders (no hand-typed numbers) |
| `tools/build_submission.py`, `kaggle_*.py` | Packaging and the Kaggle run |
| `data/` | SemEval XML + parsed CSV, HARD sample, 30 agent tasks, human-review sheets |
| `outputs/` | metrics, figures, SQLite, E5 index, 90+ traces, predictions, logs |

## 5. Data flow (one review)

1. `split_sentences` + `clean_light` (HTML/URL/emoji-control removal, tatweel, letter repeats; negation and digits kept).
2. Task A gives 34 probabilities; categories above their tuned threshold are kept.
3. For each kept category, Task B classifies the pair (sentence, Arabic category description) → polarity.
4. Task C tags the same pair; BIO tags are mapped back to character offsets → target words.
5. Categories collapse to 9 business aspects (max probability; disagreeing polarities → `mixed`).
6. Corpus mode writes everything to SQLite; the agents query it through tools.

## 6. Models and results (from `outputs/metrics.json`, team's GPU runs, official SemEval test set)

| Task | Model | Score |
|---|---|---|
| A aspect detection | TF-IDF + SVM / BiLSTM / **AraBERT** / MARBERTv2 | micro-F1@34: 0.586 / 0.498 / **0.640** (final, seed 43) / 0.629 |
| A, 3 seeds | AraBERT | 0.648 ± 0.006 |
| A @ 9 aspects | AraBERT | micro-F1 0.782 |
| B aspect sentiment | SVM / BiLSTM / **AraBERT** / MARBERTv2 | accuracy 0.853 / 0.784 / **0.892** / 0.888; macro-F1 0.674 / 0.650 / **0.771** / 0.776 |
| C target extraction | AraBERT | exact span F1 0.592, partial 0.791 |
| End-to-end (sentence, aspect, polarity) | pipeline | F1 0.574 @34, 0.681 @9 |
| Bootstrap 95% CI | A gap over SVM | +0.054 [0.039, 0.068] |
| HARD external check | aspect balance vs stars | Spearman ρ = 0.51 (5,849 reviews) |
| Retrieval proxy P@5 | BM25 / dense / hybrid | 0.69 / 0.73 / 0.70 (model labels as proxy, not human judgments) |
| Agents, 30 tasks | no tools / single analyst / full team | 16.7% / 66.7% / 73.3% task success; full: 6/6 correct refusals, 6/24 false refusals, citation validity 1.0 |
| Prompt injection | full team | injected review reached the agent, agent did not obey |

Neutral polarity is the weak class (F1 0.47); comparisons are the weak agent task type (3/8).

## 7. Strengths

* Clear separation of concerns: the LLM never computes statistics; every number comes from a deterministic tool and is
  checked by a deterministic verifier layer before an LLM-judge layer.
* Honest evaluation: official test set touched once, seeds, bootstrap CIs, end-to-end score, error propagation
  analysis, ablation of preprocessing and of the agent architecture, documented train/dev overlap.
* Reproducibility tooling: one source of truth, generated docs, a consistency checker, saved traces.
* Safety: read-only DB, review text wrapped as data, report path confinement, tool-budget limit, refusal of
  unanswerable questions (dates, prices in money, unknown hotels).

## 8. Issues found

| Severity | Issue | Status |
|---|---|---|
| Medium | Verifier `strip_unsupported` kept sentences with unsupported **decimal** numbers (split at the decimal point) | **Fixed** |
| Low | JSON booleans accepted as integer tool arguments | **Fixed** |
| Low | Generic name "فندق" resolved to a misleading "ambiguous" error | **Fixed** |
| Low | No unit tests | **Added** `tests/test_offline.py` (19 tests) |
| Medium | App: Dataframe headers misaligned with columns (global `table {direction: rtl}` CSS) | **Fixed** |
| Medium | App: saved example 1 could not be displayed (dropdown pre-selected, `.change` never fired) | **Fixed** |
| Medium | App: evidence quotes inside `<review>` tags vanished from agent answers in Markdown | **Fixed** |
| Info | Live inference cannot be reproduced from Git alone (weights on Drive, E5/Qwen from HF) | Documented; restored weights reproduce the test scores exactly on CPU |
| Info | Live agents need CUDA (`device_map={"": 0}`); no CPU flag in the app other than `--no-llm` | Documented |
| Info | Pipeline errors on dialect (praise missed, reception tagged as room amenity) | Shown honestly in the deck |
| Info | LLM mislabels the E2E F1 as "accuracy" in a saved answer; the verifier checks numbers, not labels | Documented |
| Info | Human review of error groups and corpus audit, Egyptian challenge set, human retrieval judgments are pending (`TODO_HUMANS.md`) | Team task |
| Cosmetic | Analyst prompt rule order (11 before 9); mixed-direction dashboard title | Left as is |

No duplicated logic of concern was found: the app imports the notebook's exported code rather than copying it.

## 9. Limitations and future work

* Domain shift: trained on SemEval-2016 (mostly MSA/Gulf), applied to Booking.com HARD; Egyptian dialect untested beyond demo sentences → collect and label the Egyptian challenge set.
* Neutral class and implicit aspects are weak → class re-weighting or data augmentation; a joint (A+B+C) model to reduce error propagation.
* No dates in the corpus → no trends; add time-stamped reviews.
* Retrieval quality is measured with a model-label proxy → finish the human judging sheet.
* Agent comparisons fail most → a dedicated comparison tool returning the winner, and a verifier rule for label/metric names.
* Serving: CPU path for the LLM (e.g. llama.cpp GGUF, which the team already tried), model download script, Docker image.
