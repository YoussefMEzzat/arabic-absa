# Hassan’s data and evaluation checks

Sections 3, 4, 8.5 and 8.7 of the [submission notebook](../notebook/Arabic_ABSA_Review_Intelligence.ipynb) can be checked on a CPU. The original SemEval annotations, sample membership, model inputs and split assignments are preserved. Human review of the error groups is pending.

## Reproduce the checks

From the repository root, run the following command in an environment with NumPy, pandas, PyArrow, SciPy, scikit-learn and Matplotlib. The project [requirements](../requirements.txt) include these packages. Matplotlib versions before 3.11 also require arabic-reshaper and python-bidi for Arabic plots.

```bash
python tools/check_hassan.py
```

The [runner](../tools/check_hassan.py) executes the four sections in a temporary folder and checks the results against the committed data and [metrics](../outputs/metrics.json). It uses the packaged XML, HARD Parquet, SVM predictions, AraBERT predictions and training log. The two aggressive SVM fits in section 8.5 run locally because the repository only stores light SVM predictions. No GPU, network, transformer weights, app or agent services are required.

For a deliberate refresh after editing these sections in the paired Python source, run `python tools/check_hassan.py --refresh`. After checking the results it updates the corresponding notebook cells, four plots, sampled errors and related metrics. It refuses to overwrite unrelated source changes. The updated cells carry replay metadata. The remaining cells retain the team's previous execution. A full notebook or app run still requires the separate model assets described in the [README](../README.md).

## Data and preprocessing

| Check | Verified result |
|---|---|
| Original train / test | 4,802 / 1,227 sentences and 10,509 / 2,604 opinions |
| Explicit spans | All 9,620 training and 2,372 test spans match the raw text |
| Filtering | Five training sentences repeated in test and ten out-of-scope training sentences removed |
| Train / development / test | 4,096 / 691 / 1,227 sentences, disjoint review IDs |
| Text overlap with test | Zero exact matches after trimming, light cleaning or aggressive normalization |
| Multi-label training sentences before filtering | 2,655 of 4,802 (55.29%) |
| HARD sample | 20 hotels with 300 reviews each, 6,000 unique review IDs |
| Repetition within hotels | 21 additional identical bodies after title separation, zero repeated title–body pairs |
| Light cleaning | 604 of 4,096 training sentences and 843 of 6,000 HARD bodies changed |

The raw HARD archive is absent from the checkout. These checks cover the packaged sample and the title-splitting logic. They do not independently reproduce hotel selection from the full archive.

## Interpreting section 8.5

The seed-42 AraBERT comparison uses the same training recipe for both variants. Aggressive normalization increased the logged development macro-F1 by **0.0086**. Test micro-F1 fell by **0.0063** and test macro-F1 fell by **0.0204**. The [ablation plot](../outputs/figures/preprocessing_ablation.png) separates the training selection metric from test scores. The final Task A checkpoint in section 8.2 uses seed 43.

Four distinct sentence texts from five training rows reappear in four development rows under different review IDs. The affected sentence IDs are `1606:2`, `1080:0`, `395:1` and `426:3`. The sensitivity check uses stored probabilities. For each variant, the training-time threshold search rule selects a global threshold on the full development set. It stays fixed when measuring both subsets.

| Development macro-F1 | All 691 rows | Remaining 687 rows |
|---|---:|---:|
| Light, threshold 0.65 | 0.423754 | 0.423704 |
| Aggressive, threshold 0.70 | 0.432309 | 0.432052 |
| Aggressive minus light | +0.008555 | +0.008348 |

The direction stays the same. This check measures the contribution of the repeated rows to scoring. Model selection still used the original development set. Training-log scores and saved-probability scores are separate measurements.

## Review of the 90 sampled errors

Section 8.7 uses the [revised working labels](../data/error_analysis_labels.csv). The [case report](../errors.md) explains all 46 flagged decisions with the Arabic text and gold targets. An AI review changed 8 Task A groups and 15 Task B groups. The other 23 flagged cases and 44 unflagged cases retained their original groups. These descriptions remain provisional pending human sign-off.

The [audit trail](../data/error_analysis_review.csv) links each case by `case_id`. Import `sid` and `raw_offsets` as text. `initially_flagged` records the original review selection. `original_group` preserves the earlier label and `proposed_group` records the AI decision applied to the working labels. Confidence describes the explanation. `NULL` means an implicit gold target. `(absent)` means the predicted category has no gold opinion in that sentence.

Hassan can record independent judgments in `hassan_group` and `hassan_note`. These fields are reserved for human input. They do not automatically change the published results. Any later revisions must be reconciled by case ID before refreshing the notebook.

The sample contains 60 of 282 Task B errors and 30 of 1,739 Task A errors. The latter include 10 missed and 20 spurious categories. The sample covers 85 sentences. Two service opinions in sentence `373:0` share a legacy identifier but have different targets and positions, `op1324` and `op1325`. Task B case IDs use the one-based opinion position in test XML order, excluding the CSV header.

Nine of the 24 preliminary annotation-noise cases have another plausible explanation. For example, the neutral room service mention in sentence `1642:0` describes daily service, while a different mention praises service generally. Review both before concluding the annotation is wrong. These descriptions characterize the sample and should not be extrapolated to the whole test set.

## HARD corpus audit

The [20 original judgments](../data/hand_check_20.csv) in section 9.1 remain preliminary. The [separate AI audit](../data/hand_check_20_audit.csv) checks those same predictions against the Arabic sentences. Full credit requires coverage of the main expressed concerns and support for the predicted polarities. Partial credit indicates at least one supported judgment with an omission or an unsupported addition. A wrong prediction has no supported judgment. Context can clarify an elliptical list. The excerpt and confidence accompany each verdict.

| Sentence | Arabic evidence | Reason for partial credit |
|---|---|---|
| 277479_0 | النظافه -الهدوء-الامان | Cleanliness and quiet are covered. Safety may warrant separate treatment. |
| 191611_0 | القيمه مقابل المال , انترنت سريع | A fast connection says nothing about its price. The model added positive facilities pricing. |
| 374731_2 | وتم الزامنا بجناح اخر صغير | The model captured suite size but missed the complaint about a forced substitution. |

The original split was 10 correct and 10 partial. The AI audit found 7 correct and 13 partial, with no wholly wrong predictions. These counts describe just the 20 examples. Section 9.1 retains the team's original counts. A team member can fill `human_verdict` and `human_note` independently. No human verdicts have been inferred.
