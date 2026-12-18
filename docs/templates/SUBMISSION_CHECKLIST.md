# Submission checklist (R1 to R11)

Deadline: Saturday 19/12/2026, 11:59 PM Cairo time. Every number below is rendered from `outputs/metrics.json`.

| # | Requirement | Evidence | Status |
|---|---|---|---|
| R1 | Real-world problem, unique and advanced idea | Notebook section 1: a hotel manager learns *which aspect* guests complain about, *how much*, and *what to fix first*, from Arabic reviews (MSA + dialect) | done |
| R2 | Advanced techniques | BiLSTM + aspect attention (section 6); fine-tuned AraBERTv0.2 / MARBERTv2 for Tasks A, B, C (section 7); hybrid RAG with BM25 + multilingual-e5 + RRF (section 9); local LLM agents (section 10) | done |
| R3 | Preprocessing and representation | Section 4 preserves negation and raw target offsets. Section 8.5 compares light and aggressive cleaning for TF-IDF and AraBERT. At seed 42 the AraBERT Task A test micro-F1 delta is {{f4:ablation_preprocessing.3.delta}} and the logged dev macro-F1 delta is +{{f4:ablation_preprocessing.5.delta}}. The sensitivity check scores {{preprocessing_sensitivity.n_filtered}} of {{preprocessing_sensitivity.n_full}} dev rows. | done |
| R4 | Appropriate evaluation metrics | Micro/macro-F1 @34 and @9, accuracy + macro-F1 + per-class F1, exact/partial span F1, end-to-end triple F1 ({{e2e.34.f1}} @34), bootstrap CIs, {{transformers.seed_summary.A.n_seeds}} seeds, error analysis of {{error_analysis.n_labelled}} mistakes, Spearman vs star ratings ({{f2:corpus.hard_rating_check.spearman_rho}}), 30-task agent evaluation with ablation | done |
| R5 | Not a basic chatbot, not only an LLM API | Our own fine-tuned models do all the NLP; the LLM ({{agent.llm}}) is local, open-source and only plans/explains via read-only tools; no paid API anywhere | done |
| R6 | All members contribute | Notebook section 14 table and `docs/DISCUSSION_PREP.md` | done |
| R7 | BONUS Agentic AI | Planner -> Analyst (8 tools, multi-step) -> Verifier; task success full / single / no-tools = {{pct:agent.eval.full.task_success}} / {{pct:agent.eval.single.task_success}} / {{pct:agent.eval.no_tools.task_success}}; prompt-injection test | done |
| R8 | One complete `.ipynb` with Markdown | `notebook/Arabic_ABSA_Review_Intelligence.ipynb`, sections 1-15 | done |
| R9 | Execution outputs saved in the notebook | The submitted notebook is the executed copy: clean run on a private Kaggle T4 kernel, submitted copy executed with nbconvert (`DECISIONS.md` D22) | done |
| R10 | Extra files incl. fine-tuned weights | `models/task_a`, `models/task_b`, `models/task_c`, `models/bilstm_task_*.pt`, `outputs/absa.sqlite`, `app/` | done; **TODO team**: add a download link for the weights to README |
| R11 | Demo video | Script: `docs/DEMO_SCRIPT.md` | **TODO team**: record |

## Before uploading

- [x] IDs of Hassan Gebril and Nour Eldin filled (notebook section 14, README, DISCUSSION_PREP).
- [x] Contributions table filled by the team.
- [ ] Hassan has checked the [error review sheet](data/error_analysis_review.csv), including proposed changes. Original groups remain preliminary until sign-off.
- [ ] Hand check of 20 corpus predictions (`data/hand_check_20.csv`, preliminary) checked by a team member.
- [ ] Optional: Egyptian challenge set (`data/egyptian_challenge_TEMPLATE.csv`) and retrieval judgments
      (`outputs/retrieval_judging_sheet.csv`) filled by humans, then the notebook re-run with `LOAD_TRAINED=1`.
- [ ] Weights link added to README; video recorded and linked.
