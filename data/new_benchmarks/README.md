# Frozen information-view benchmarks

This directory contains two retrospective public-data preparations for source-contribution comparisons. The sources are disjoint groups of recorded fields within each archive. They are not independent organizations, data vendors, or physical sensors. No removal experiment, economic valuation, retention intervention, or organizational field study is implemented here.

## Data provenance

| Archive | Recorded units | Positive outcomes | DOI | License |
|---|---:|---:|---|---|
| Online Shoppers Purchasing Intention | 12,330 sessions | 1,908 purchases | [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q) | CC BY 4.0 |
| Iranian Churn | 3,150 customer records | 495 churn labels | [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z) | CC BY 4.0 |

Original UCI sources, inspected 27 December 2026:

* [Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset).
* [Iranian Churn](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset).
* [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).

Attribution: Sakar, C. and Kastro, Y. (2018), *Online Shoppers Purchasing Intention Dataset*, UCI Machine Learning Repository. *Iranian Churn* (2020), UCI Machine Learning Repository. The UCI citation for Iranian Churn lists no named creator; no author has been inferred.

Each dataset directory includes the unchanged official ZIP and its CSV bytes in `raw`. `provenance.json` records source URLs, DOI, license, checksums and the archive member. The Iranian CSV's repeated spaces in column names are normalized only in the working table; raw bytes remain unchanged. No raw records are deleted or altered.

## Source definitions and exclusions

| Dataset | View | Included fields |
|---|---|---|
| Shoppers | Product browsing | ProductRelated, ProductRelated_Duration |
| Shoppers | Support navigation | Administrative, Administrative_Duration, Informational, Informational_Duration |
| Shoppers | Page exit metrics | BounceRates, ExitRates |
| Shoppers | Session context | SpecialDay, Month, OperatingSystems, Browser, Region, TrafficType, VisitorType, Weekend |
| Churn | Usage activity | Seconds of Use, Frequency of use, Frequency of SMS, Distinct Called Numbers |
| Churn | Service issues | Call Failure, Complains |
| Churn | Account context | Subscription Length, Charge Amount, Age, Tariff Plan |

Shoppers excludes `PageValues`, a transaction-derived valuation metric whose construction timing cannot be verified from the released table. `Revenue` is the outcome. The remaining fields describe archived sessions; the absence of within-session event times prevents interpreting this benchmark as prospective real-time purchase intervention. Construction windows for the supplied aggregate page metrics also cannot be independently checked.

Churn excludes `Customer Value`, whose calculation is insufficiently documented; `Status`, an active/non-active state close to the outcome; and `Age Group`, redundant with the retained age variable. These exclusions are conservative design choices, not findings that UCI's input timing is false. UCI states that inputs summarize months 1–9 and the outcome is measured at month 12. `Churn` is the outcome. No customer economic value is modeled.

The outcome and the generated original-row, group and fold identifiers never enter a predictor. All views are disjoint. Their memberships were fixed before any model was fitted.

## Partitions and duplicate handling

Seeds are 27101, 27102, 27103, 27104 and 27105. Identical complete retained predictor profiles form a group, using predictor values only. StratifiedGroupKFold produces ten shuffled folds per seed: folds 0–4 form training, 5–6 validation and 7–9 evaluation. This targets 50%/20%/30% while keeping groups intact. It retains records with identical features and conflicting labels in the same role.

Shoppers has 12,205 retained-profile groups, including 76 groups containing 201 rows. Churn has 2,826 groups, including 168 groups containing 492 rows; 22 groups have discordant labels. Grouping does not assert that equal profiles represent the same person. Every prepared split has zero retained-profile overlap between roles.

| Dataset | Seed | Train | Validation | Evaluation |
|---|---:|---:|---:|---:|
| Shoppers | 27101–27105, each | 6,165 | 2,466 | 3,699 |
| Churn | 27101 | 1,579 | 626 | 945 |
| Churn | 27102 | 1,571 | 636 | 943 |
| Churn | 27103 | 1,569 | 628 | 953 |
| Churn | 27104 | 1,575 | 626 | 949 |
| Churn | 27105 | 1,583 | 628 | 939 |

`split_summary.csv` gives exact class counts and proportions. These are five repeated partitions of each archive, not five independent populations. Original row positions are retained for joining results; they are not person identifiers. Individual timestamps and stable customer identifiers are absent, so chronological validation and customer-identity checks cannot be reconstructed.

## Models and frozen fusion

Each view has its own HistGradientBoostingClassifier, fitted only on its training rows. Numeric median imputation and category encoding are fitted on those same rows. All models use learning rate 0.05, 100 iterations, 15 leaves, minimum leaf size 30, L2 regularization 1 and no early stopping. Hyperparameters are fixed; no evaluation score is used for model selection. No model is refitted after fusion selection.

Fusion weights minimize binary scalar Brier loss on validation rows over the simplex. The stored weights are `0.8 * fitted_weights + 0.2 * uniform_weights`, so all sources have positive weight. The scalar loss `(p-y)^2` equals half of the two-class vector Brier loss. Solver metadata includes a convex optimality-gap bound; its largest value across the ten fits is below 5.5e-9.

The preparation stores 35 fitted models. It does not compute evaluation-performance summaries or choose a source-removal policy.

## Files and array interface

For each dataset and seed, `processed/split_<seed>/evaluation.npz` contains:

* `predictions`: shape `(n_evaluation, m, 2)`; source count `m=4` for shoppers and `m=3` for churn.
* `y`: binary integer outcomes; class 1 is purchase or churn.
* `original_row_id`: one-based data-row position in the unchanged original CSV.
* `predictor_group_id`: group of identical retained predictor values.
* `weights`: frozen validation-derived source weights.
* `source_names`, `class_values=[0,1]`, and `seed`.

`validation.npz` uses the same structure. `predictions.npz` contains all original rows, plus `roles` (0 training, 1 validation, 2 evaluation), `fold_id`, zero-based role indices and raw simplex weights. `split_roles.csv` provides an explicit join table. `metadata.json` records model files, imputation values, fitted categories, seeds, class counts, fusion fitting and duplicate checks. The model files are compressed joblib objects.

`processed/analysis_table.csv` contains the retained original fields, outcome and generated identifiers. The source definitions, exclusions, protocol date, software versions and source-code checksum are in `protocol.json`.

## Reproduction and verification

From the project directory:

```bash
LOKY_MAX_CPU_COUNT=1 python research/prepare_information_views.py
```

Existing official raw archives are reused after checksum verification. If absent, the program retrieves the documented public UCI URL. The script's default output location is this directory.

The completed verification checked all ten tensors, role assignments, class order, positive simplex weights, raw-source and program checksums, and equality of the evaluation extract with the matching full-array rows. It reloaded one stored source model from each dataset and obtained exactly matching probabilities on the inspected rows. `verification.json` records these checks. These are preparation checks, not statistical guarantees about unseen customers or future sessions.
