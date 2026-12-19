# Submission checklist (R1 to R11)

Deadline: Saturday 19/12/2026, 11:59 PM Cairo time. Model results are rendered from `outputs/metrics.json`.

| # | Requirement | Evidence | Status |
|---|---|---|---|
| R1 | Real-world problem, unique and advanced idea | Notebook section 1: a hotel manager learns *which aspect* guests complain about, *how much*, and *what to fix first*, from Arabic reviews (MSA + dialect) | done |
| R2 | Advanced techniques | BiLSTM with attention (section 6), AraBERT and MARBERTv2 for A/B and {{taskC.encoder}} for C (section 7), hybrid RAG with BM25, multilingual E5 and rank fusion (section 9), local LLM agents (section 10) | done |
| R3 | Preprocessing and representation | Section 4 preserves negation and raw target offsets. Section 8.5 compares light and aggressive cleaning for TF-IDF and AraBERT. At seed 42 the AraBERT Task A test micro-F1 delta is {{f4:ablation_preprocessing.3.delta}} and the logged dev macro-F1 delta is +{{f4:ablation_preprocessing.5.delta}}. The sensitivity check scores {{preprocessing_sensitivity.n_filtered}} of {{preprocessing_sensitivity.n_full}} dev rows. | done |
| R4 | Appropriate evaluation metrics | Micro/macro-F1 @34 and @9, accuracy + macro-F1 + per-class F1, exact/partial span F1, end-to-end triple F1 ({{e2e.34.f1}} @34), bootstrap CIs, {{transformers.seed_summary.A.n_seeds}} seeds, error analysis of {{error_analysis.n_labelled}} mistakes, Spearman vs star ratings ({{f2:corpus.hard_rating_check.spearman_rho}}), 30-task agent evaluation with ablation | done |
| R5 | Not a basic chatbot, not only an LLM API | Our own fine-tuned models do all the NLP; the LLM ({{agent.llm}}) is local, open-source and only plans/explains via read-only tools; no paid API anywhere | done |
| R6 | All members contribute | Notebook section 14 table and `docs/DISCUSSION_PREP.md` | done |
| R7 | BONUS Agentic AI | Planner -> Analyst (8 tools, multi-step) -> Verifier; task success full / single / no-tools = {{pct:agent.eval.full.task_success}} / {{pct:agent.eval.single.task_success}} / {{pct:agent.eval.no_tools.task_success}}; prompt-injection test | done |
| R8 | One complete `.ipynb` with Markdown | `notebook/Arabic_ABSA_Review_Intelligence.ipynb`, sections 1-15 | done |
| R9 | Execution outputs saved in the notebook | 63 code cells have recorded executions. The original nbconvert run is documented in D22. Sections 3, 4, 8.5 and 8.7 were refreshed separately using the [CPU replay](docs/HASSAN_VALIDATION.md). | done |
| R10 | Extra files incl. fine-tuned weights | [Weights and restore instructions](README.md#weights), SQLite corpus, E5 index, application, predictions and run logs. The local ZIP includes the final weights. | done |
| R11 | Demo video | `Arabic_ABSA_Replay.mp4` in the local ZIP. Captioned 1080p replay of saved outputs, 4 min 16 s. [Script for a team recording](docs/DEMO_SCRIPT.md). | replay prepared |

## Before uploading

- [x] IDs of Hassan Gebril and Nour Eldin filled (notebook section 14, README, DISCUSSION_PREP).
- [x] Contributions table filled by the team.
- [x] AI audit completed for the [46 flagged errors](errors.md) and [20 HARD sentences](docs/HASSAN_VALIDATION.md#hard-corpus-audit).
- [ ] Hassan has independently checked the [error groups](data/error_analysis_review.csv). The working labels remain provisional.
- [ ] A team member has checked the [20 corpus judgments](data/hand_check_20_audit.csv), including the three disagreements.
- [ ] Optional: Egyptian challenge set (`data/egyptian_challenge_TEMPLATE.csv`) and retrieval judgments
      (`outputs/retrieval_judging_sheet.csv`) filled by humans, then the notebook re-run with `LOAD_TRAINED=1`.
- [x] Weights linked in the README. The replay is packaged locally and is excluded from Git.
