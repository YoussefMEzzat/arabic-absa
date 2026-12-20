# Test report

Review date: 20 Dec 2026. Commit under test: `1f94641` (plus the fixes listed in section 4, not committed).
Environment: Linux, 2 CPU cores, no GPU, Python 3.13, pinned versions from `requirements.txt`
(`torch 2.16` CPU, `transformers 4.57.6`, `gradio 6.17.3`, `sentence-transformers 5.7.0`).

## 1. Summary

| Area | Tested? | Result |
|---|---|---|
| Dependency install (pinned requirements) | yes | All installed. `bitsandbytes`, `kaggle`, `truststore` skipped (GPU / Windows / Kaggle only). |
| Notebook ↔ jupytext ↔ `app/runtime.py` ↔ generated docs agreement | yes | pass (63 executed cells, no error outputs) |
| SQLite corpus integrity and foreign keys | yes | pass (6,000 reviews, 10,668 sentences, 15,546 aspect opinions, 18,105 targets) |
| E5 retrieval index shape and normalisation | yes | pass (10,668 × 384, unit norm) |
| 90 saved agent runs vs `agent_eval_results.json` and `metrics.json` | yes | pass (successes: no_tools 5, single 20, full 22 of 30) |
| CPU replay of notebook sections 3, 4, 8.5, 8.7 (data parsing, preprocessing, ablation, error analysis) | yes | pass, ~30 s |
| Agent tools on the real database (8 tools, validation, injection wrapping, path safety) | yes | pass after fixes (new tests) |
| Planner → Analyst → Verifier control flow | yes, with a scripted LLM | pass after fixes (new tests) |
| Prediction archives (14 `.npz`) and BiLSTM checkpoints | yes | pass (zip integrity) |
| Live inference with the fine-tuned AraBERT models (CPU, fp32) | yes | Weights restored from Google Drive; `check_submission.py --require-weights` passes. Test-set scores reproduced (section 2b). |
| Live hybrid retrieval with E5 | yes | Live E5 embeddings of 4 corpus sentences have cosine 1.0000 with the saved index; `search_reviews` returns filtered results in 0.09 s. |
| Live Gradio app (`--no-llm`) | yes | Started on CPU; all three tabs driven with a headless browser and screenshotted. Three UI bugs found and fixed (section 4b). Analyse: 2.4 s; dashboard: 2.9 s. |
| Live LLM agents (Qwen3-4B, 4-bit) | **no** | Needs a CUDA GPU and the model download. |
| Re-training | **no** | Needs a GPU; out of scope for a review. |

Everything marked **no** was not run in this review; the saved outputs from the team's own runs
(`outputs/logs/*.log`, executed notebook, traces) are the only evidence for those parts and were checked for internal consistency only.

## 2. Existing project checks

```
$ python tools/check_submission.py
Notebook: 63 executed cells. Python, app export and generated docs agree.
HARD audit: 20 cases matched, three AI disagreements kept separate from section 9.1.
SQLite: 6000 reviews, 10668 indexed sentences. Saved examples agree.
Saved agent runs: 90. Successes per 30 tasks: {'no_tools': 5, 'single': 20, 'full': 22}
External model assets absent: 25. See README.md, Weights.
Offline checks passed. Live inference and human sign-off are separate.

$ python tools/check_hassan.py
Running 3 / Running 4 / Running 8.5 / Running 8.7
Sensitivity {'n_full': 691, 'n_filtered': 687, ... 'delta': {'full': 0.008555, 'filtered': 0.008348}}
Review 90 cases, 46 initially flagged, 23 revised
Hassan section checks passed.
```

Both were run before and after the fixes; both pass in both cases.

## 2b. Live re-evaluation of the restored weights (CPU, 2 cores, fp32)

Script: inputs built exactly like the notebook (official SemEval test set); compared with `outputs/predictions/*.npz` (team's GPU, fp16) and `metrics.json`.

| Check | Live (this review) | Saved by team | Notes |
|---|---|---|---|
| Task A probabilities vs saved | max abs diff 0.0015 | — | 99.995% of the 41,718 threshold decisions identical (fp32 vs fp16) |
| Task A micro-F1 @34 | **0.6397** | 0.6397 | identical |
| Task A micro-F1 @9 | 0.7816 | 0.7821 | my @9 collapse uses "any member category predicted"; the notebook's rule differs slightly |
| Task B accuracy / macro-F1 (2,604 gold opinions) | **0.8917 / 0.7712** | 0.8917 / 0.7712 | argmax identical on 100% of opinions |
| Task C exact / partial span F1 (2,268 pairs) | **0.592 / 0.791** | 0.592 / 0.791 | 2,429 vs 2,430 predicted spans |
| Section 12 demo sentences | identical aspects, polarities, confidences and targets | executed notebook | |
| Runtime on CPU | load 2.4 s · Task A 77 s · Task B 144 s · Task C 133 s | — | |

## 3. New tests (`tests/test_offline.py`, 19 tests)

The repository had consistency checkers but no unit tests. Added tests run against the shipped SQLite
database; neural parts are replaced by a stub retriever or a scripted LLM, so no download is needed.

| Group | What is checked |
|---|---|
| Preprocessing | light cleaning removes HTML/URLs but keeps negation and digits; aggressive normalisation of alef/yaa/taa marbuta/diacritics; sentence splitting; "no complaint" placeholder detection (`لا شيء`, `لا يوجد` …) without catching `لا يوجد ماء ساخن` |
| Label design | 34 categories → 9 aspects; PRICES → PRICE, CLEANLINESS → CLEANLINESS; max-probability collapse; mixed polarity |
| LLM output parsing | `<tool_call>` extraction incl. malformed JSON; first-JSON extraction; number extraction ignoring citations, list markers, Arabic-Indic digits |
| Tools on the real DB | `priority_score` reproduces the saved demo ranking; per-aspect counts add up; traveller filter; `compare_hotels`; all validation errors; JSON `true` rejected as integer; generic name "فندق"; citations registered; `save_report` cannot escape `outputs/reports/`; review-tag injection neutralised |
| Verifier | invented number and unknown `[R:id]` flagged; unsupported sentence removed; priority-consistency rule |
| Agent loop | full run Planner → Analyst (real `priority_score` call) → Verifier PASS; Planner refusal short-circuits with 0 tool calls |

Result before fixes: **4 failed, 15 passed** (one failure was a badly written test, three were real bugs).
Result after fixes: **19 passed** in ~5 s.

## 4. Failures found and fixes

| # | Bug | Evidence | Fix |
|---|---|---|---|
| 1 | **Verifier safety net missed decimal numbers.** `strip_unsupported` split the draft at every `.`, including the decimal point in `70.5`. A sentence with an unsupported `99.9%` became the pieces `…99.` and `9%.`, neither contained `99.9`, so the sentence was **kept**. Percentages in this project are almost always decimals. | `strip_unsupported("جملة سليمة 70.5%. جملة فيها 99.9%.", [99.9], [])` returned the text unchanged. | Split regex `(?<=[.!؟?\n])` → `(?<=[.!؟?\n])(?!\d)`. The only saved run that used stripping (`T16_full`) removed a bad citation, not a decimal, so saved evaluation results are unaffected. |
| 2 | **Boolean accepted as an integer tool argument.** `isinstance(True, int)` is `True` in Python, so an LLM writing `"k": true` passed validation and was used as `k=1`. | `tools.call("search_reviews", {"query": "x", "k": True})` reached the retriever. | Reject `bool` explicitly for integer arguments. |
| 3 | **Generic hotel name reported as "ambiguous".** `aspect_summary(hotel="فندق")` answered `'فندق' is ambiguous: ['برايد للشقق الفندقية', 'رست نايت للشقق الفندقية']`, pointing the agent at two unrelated serviced-apartment hotels. | see left | Names made only of generic words now return `'فندق' is not a specific hotel name. Use find_hotel …`. |

The fixes were made in the notebook source (`.py`), mirrored in the `.ipynb` cell sources, and `app/runtime.py`
was regenerated with `tools/export_runtime.py` (line endings preserved). The notebook's saved outputs were not
re-executed; the three edits do not change any saved output (see note on bug 1). `check_submission.py` confirms
that notebook, script and app agree after the change.

## 4b. App bugs found by running it (fixed in `app/app.py`)

| # | Bug | Evidence | Fix |
|---|---|---|---|
| 4 | **Table headers misaligned with their columns** in "حلل ريفيو" and "لوحة الفندق": the sentence text appeared under the "الكلمات" header, ranks under "عينة صغيرة". | Screenshot of the running app. The global CSS rule `table {direction: rtl}` reversed the header row of Gradio's Dataframe but not its cells. | Removed the global table rule (Arabic text still renders right-to-left). |
| 5 | **Saved example 1 could not be shown.** Gradio 6 pre-selects the first dropdown option, so choosing it never fired `.change`; the main demo question displayed nothing. | Browser test: option 1 was already ticked; picking it left the answer empty; options 2-3 worked. | `gr.Dropdown(..., value=None)`. |
| 6 | **Evidence quotes disappeared from agent answers.** Answers keep quotes inside `<review>…</review>`; Gradio Markdown treats them as unknown HTML and drops the text, so only `[R:id]` was visible. | Screenshot of saved run 1. | `show_quotes()` renders them as «…» in both live and saved answers (the dashboard tab already did this). |

All three re-tested in the running app after the fix (screenshots in the presentation).

## 5. Observations not fixed (documented instead)

* **Saved model behaviour (from the executed notebook, section 12).** On `الأوضة كانت نضيفة بس التكييف مكانش شغال …`
  the pipeline labels ROOMS as negative (the praise for cleanliness is missed) and puts `والريسبشن` under room
  amenities instead of service. The team already discusses this in `docs/DEMO_SCRIPT.md`.
* **LLM wording of the model note.** Saved demo 1 calls the end-to-end F1 (0.6808) "دقة التقييم" (accuracy).
  The deterministic verifier checks numbers, not their labels; the team documents this in `docs/DEMO_SCRIPT.md`.
* **Analyst prompt numbering** lists rule 11 before rules 9 and 10. Cosmetic; left unchanged because the 30-task
  evaluation was run with this exact prompt.
* **Dashboard chart title** mixes Arabic and English in one matplotlib title, so the order looks reversed
  ("reviews 300 - فندق دار النعيم"). Cosmetic.
* `check_submission.py` hard-codes 63 executed cells; any new notebook cell will make it fail by design.

## 6. Results quoted in the presentation

All model and agent numbers in `Project_Presentation.pptx` come from `outputs/metrics.json`, the executed
notebook and the saved traces, which `check_submission.py` verified as mutually consistent. They are the
team's measurements on their GPU; this review did not re-measure them.
