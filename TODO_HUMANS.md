# TODO for the team (only humans can do these)

Nothing here blocks the submission; the notebook runs without them and says which parts are pending.

- [x] Fill team IDs: Hassan Gebril (231011262), Nour Eldin (231010254) in notebook section 14, README, docs/DISCUSSION_PREP.md.
- [x] Fill the team contributions table (notebook section 14).
- [ ] Record the demo video following docs/DEMO_SCRIPT.md (about 5 minutes) and add its link.
- [ ] Upload the weights (`models/task_a|b|c`, `models/bilstm_task_*.pt`) to Google Drive or a private Kaggle dataset and put the link in README ("Weights" section).
- [ ] Hassan reviews all 90 [error cases](data/error_analysis_review.csv), starting with `needs_Hassan`. The sheet contains AI-assisted suggestions. Cross-check the Arabic excerpt, target and offsets against the original opinion. Record decisions before revising the [preliminary groups](data/error_analysis_labels.csv). See the [validation notes](docs/HASSAN_VALIDATION.md).
- [ ] Check the hand check of 20 corpus predictions in `data/hand_check_20.csv` (preliminary verdicts).
- [ ] Optional: Egyptian challenge set: write 50 Egyptian-dialect hotel sentences with labels in `data/egyptian_challenge_TEMPLATE.csv`, save as `data/egyptian_challenge.csv` (see `data/egyptian_challenge_README.md`).
- [ ] Optional: retrieval relevance: fill the `relevant` column (1/0) of `outputs/retrieval_judging_sheet.csv` and save as `data/retrieval_judgments.csv`.
- After any of the optional files: re-run the notebook with `LOAD_TRAINED=1` (nothing is retrained), then `python tools/render_docs.py`.
