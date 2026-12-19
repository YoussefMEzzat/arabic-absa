# TODO for the team (only humans can do these)

The two manual checks below remain preliminary. The optional datasets are separate from those checks.

- [x] Fill team IDs: Hassan Gebril (231011262), Nour Eldin (231010254) in notebook section 14, README, docs/DISCUSSION_PREP.md.
- [x] Fill the team contributions table (notebook section 14).
- [x] Include the captioned replay of saved examples in the local ZIP. If a live team recording is required, use the [recording script](docs/DEMO_SCRIPT.md).
- [x] Link the [model assets](README.md#weights) and include the three final checkpoints and ten training logs in the local ZIP.
- [ ] Hassan reviews all 90 [error cases](data/error_analysis_review.csv), starting with `needs_Hassan`. The sheet contains AI-assisted suggestions. Cross-check the Arabic excerpt, target and offsets against the original opinion. Record decisions before revising the [preliminary groups](data/error_analysis_labels.csv). See the [validation notes](docs/HASSAN_VALIDATION.md).
- [ ] Check the hand check of 20 corpus predictions in `data/hand_check_20.csv` (preliminary verdicts).
- [ ] Optional: Egyptian challenge set: write 50 Egyptian-dialect hotel sentences with labels in `data/egyptian_challenge_TEMPLATE.csv`, save as `data/egyptian_challenge.csv` (see `data/egyptian_challenge_README.md`).
- [ ] Optional: retrieval relevance: fill the `relevant` column (1/0) of `outputs/retrieval_judging_sheet.csv` and save as `data/retrieval_judgments.csv`.
- After adding either optional file, re-run the notebook on a copy with `LOAD_TRAINED=1`, then run `python tools/render_docs.py`. This reuses the trained neural models and fits the SVM baselines.
