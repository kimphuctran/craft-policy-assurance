# Data provenance and preparation

The study uses two public tabular archives. Original ZIP and CSV bytes remain under `data/new_benchmarks/<dataset>/raw/`. Source URLs, DOI, license, checksums and archive members are recorded in each `provenance.json`.

| Archive | Original records | Outcome | Source |
|---|---:|---|---|
| Online Shoppers Purchasing Intention | 12,330 | Purchase (`Revenue`), 1,908 positives | [UCI](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) · [DOI](https://doi.org/10.24432/C5F88Q) |
| Iranian Churn | 3,150 | Churn, 495 positives | [UCI](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) · [DOI](https://doi.org/10.24432/C5JW3Z) |

Both archives carry CC BY 4.0. Attribution and the scope of those licenses are given in [LICENSES.md](../LICENSES.md). The full retained-field definitions and per-split counts are in the [benchmark README](../data/new_benchmarks/README.md).

## Source views

Shoppers supplies four disjoint views: product browsing, support navigation, page exit metrics and session context. Churn supplies three: usage activity, service issues and account context. A view is a predictor trained on one declared group of columns from the same archive. It is not an independently observed organization, supplier or physical sensor.

`PageValues` is excluded because its transaction-derived construction timing cannot be verified from the release. Churn excludes `Customer Value`, `Status` and `Age Group` because of insufficiently documented construction, possible outcome proximity or redundancy. Outcomes and generated identifiers never enter a predictor. These are conservative preparation choices, not findings that the original UCI description is false.

The retained analysis table normalizes repeated spaces in Iranian Churn column names, selects the declared inputs, and adds original-row and predictor-profile group identifiers. The raw archives are untouched. Records with identical retained predictors and conflicting outcomes remain present and are assigned to the same role.

## Grouped roles and fitting

Seeds 27101–27105 define five repeated grouped splits. Ten stratified group folds allocate folds 0–4 to training, 5–6 to validation and 7–9 to evaluation. Predictor profiles are grouped using predictors alone. Labels are used for stratification, not for constructing profile groups. This checks profile overlap rather than person-identity deduplication.

Preprocessing and each source learner are fitted on training records only. Incumbent fusion weights minimize validation loss on the simplex, then combine `0.8 × optimum + 0.2 × uniform` so that every source retains positive weight. No evaluation outcome chooses a model, feature grouping or incumbent fusion weight. Models and weights are frozen before policy auditing.

The primary models use histogram gradient boosting. Supplemental model sensitivity uses heterogeneous learners and separate shopper month blocks. Exact learner configurations, roles, convergence messages and fitted model objects remain in the corresponding recorded outputs.

## Array interface

Each primary `processed/split_<seed>/evaluation.npz` includes:

| Key | Meaning |
|---|---|
| `predictions` | Array `(n, M, 2)` of source probabilities |
| `y` | Binary outcomes used separately for retrospective evaluation |
| `weights` | Frozen incumbent fusion weights |
| `source_names` | Declared view names |
| `original_row_id` | Original data-row positions |
| `predictor_group_id` | Groups of identical retained predictors |
| `class_values`, `seed` | Class order and split identity |

Validation and full-prediction arrays retain the corresponding roles and metadata. The 35 primary fitted models are joblib objects that should be used with the documented scikit-learn environment.

## Selective verification

Independent Bernoulli verification probabilities are known by construction and depend on frozen source disagreement, not on outcomes. The auditor receives verified outcomes and masked hidden rows. Full labels in the archive are used in a separate assessment path for census contrasts, coverage and realized risk. The numerical checks confirm invariance to changes in the hidden payload.

These released datasets lack the stable individual identifiers and fine-grained dates needed to reconstruct a prospective organizational intervention. Seasonal month blocks are sensitivity analyses on the released records. The inclusion-probability guarantee does not automatically cover a naturally occurring selective-label process or misspecified propensities.
