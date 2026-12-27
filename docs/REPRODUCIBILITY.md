# Reproducing the CRAFT computational study

This package contains the computational study, frozen benchmark preparations, recorded outputs and an offline supplementary explorer. It examines whether a source-contribution statement remains valid when the weight of a removed source can be redistributed across an explicitly stated policy family. The outcome audit and the redistribution policy are separate sources of uncertainty.

The study is an analytical and retrospective computational evaluation. The recorded sources are disjoint feature-view prediction models within a public archive. They are not independent organizations, data vendors or physical sensors. The package contains no manager interviews, user study, deployment trial, causal intervention or economic valuation. `research/protocol.json` is the local analysis specification; it is not an external preregistration. The repository records the complete computational study.

## 1. Package layout and study units

| Location | Contents |
|---|---|
| `research/` | Preparation, analysis, verification, reporting, scaling and explorer scripts; protocol and environment requirements |
| `data/new_benchmarks/` | Original public archives, provenance, retained-field tables, split assignments, fitted models and frozen predictions |
| `results/recorded_runs/` | One JSON record per recorded-data verification mask, including all sources in that audit |
| `results/simulation_runs/` | One JSON record per regenerated simulation cohort and its verification mask |
| `results/` | Collected source-level CSVs, cohort-level summaries, census ranges, numerical verification and build diagnostics |
| `figures/` | Reproduced PDF and PNG research figures |
| `results/extensions/` | Supplemental analysis protocols, full outputs and diagnostic cases |
| `explorer/CRAFT_Policy_Explorer.html` | Self-contained viewer of saved recorded-data results and the exact analytic example |

The denominators are distinct:

| Evaluation component | Experimental unit | Saved count |
|---|---|---:|
| Complete recorded outcomes | Dataset–partition–removed-source case | 35 |
| Census policy breadth | The same 35 cases at five breadths | 175 rows |
| Partial recorded verification | Dataset–partition–expected-fraction–mask | 200 audits |
| Source-level recorded output | All three or four source statements within each audit | 700 rows |
| Primary simulation | Independently regenerated cohort and audit | 300 cohorts |
| Source-level simulation output | Four source statements within each cohort | 1,200 rows |
| Computational scaling | One timed workload per cohort-size/source-count pair | 12 workloads |

Recorded data use two archives, five repeated partitions, four expected verification fractions and five masks per fraction: `2 × 5 × 4 × 5 = 200` audits. The source counts differ by archive, giving `5 × 4 × 5 × (4 + 3) = 700` source-level outputs. These source rows share their audit event. The partitions overlap; their masks do not create independent populations.

The simulation has three regimes, two expected fractions and 50 independently regenerated cohorts per cell: `3 × 2 × 50 = 300`. The four source outputs within each cohort are dependent and are treated as one family for error events. Cell-specific binomial intervals use 50 independent cohorts. Pooled summaries across heterogeneous cells are descriptive; they are not intervals based on 1,200 independent observations.

## 2. Environment

The observed environment is recorded in `research/environment.json`: CPython 3.12.16 on Linux x86_64, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3, threadpoolctl 3.6.0, Clarabel 0.11.1 and Matplotlib 3.10.8. HiGHS is used through SciPy; a separate `highspy` installation is not required. The robust replacement program uses the direct Clarabel API.

From the package root, create a fresh environment:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r research/requirements.txt
```

The `.venv` directory is not distributed. The recorded execution environment inherited system site packages; the complete direct-dependency requirements above make those dependencies explicit for a fresh environment. A fresh installation on another operating system has not been tested. Package pins document the observed direct dependencies, rather than a platform-independent lock of every transitive wheel.

The categorical study does not require CVXPY. An unused soft-reference SOCP branch remains in the shared support module; that branch is outside this evaluation and has additional dependencies. The smaller `requirements_information_views.txt` concerns preparation only and is insufficient for the complete study because it omits Clarabel, reporting and thread-control dependencies.

The HTML opens directly in a modern browser without a server or external assets. Optional executable UI checks use Node.js and built-in modules only; Node 24.24.0 was used for the supplied check. Node is not required for Python analyses or for opening the HTML.

## 3. Reproduce the analysis

All commands below are run from the package root. Paths are resolved relative to the source files, so the package can be moved without reproducing the original machine path.

### Inspect the supplied results

```bash
.venv/bin/python research/report_policy_study.py --check-only
```

This validates the protocol-prescribed grids and consistency of the three primary CSVs without writing report outputs. The expected counts are 175 census rows, 700 recorded source rows and 1,200 simulation source rows. It exits with status 2 when required inputs are absent, incomplete or inconsistent.

### Regenerate the frozen feature-view models

```bash
.venv/bin/python research/prepare_information_views.py --datasets online_shoppers iranian_churn --seeds 27101 27102 27103 27104 27105 --output data/new_benchmarks
```

The preparation reads each included `raw/uci_original.zip`. If the archive is absent, it downloads the corresponding official UCI archive. It checks both archive and CSV hashes before preparing data. A changed upstream file causes an error rather than silent substitution. With the supplied raw archives, this stage needs no network. It regenerates model files, predictions and per-split metadata; it does not select removal policies or report evaluation performance.

### Compute census and partial-verification results

```bash
.venv/bin/python research/run_policy_study.py census
.venv/bin/python research/run_policy_study.py recorded --workers 2
.venv/bin/python research/run_policy_study.py simulation --workers 2
.venv/bin/python research/run_policy_study.py collect
```

`census` evaluates five saved policy breadths, including the complete survivor simplex. `recorded` runs the 200 verification masks. `simulation` regenerates the 300 specified cohorts. `collect` rebuilds the two aggregate CSVs from the per-run JSON files. The recorded and simulation commands also collect their respective rows when their task batch finishes.

The per-run stages resume by filename: an existing JSON file is skipped. They do not compare a cached run with subsequently edited code or protocol. To obtain a genuinely new computation, use a separate package copy containing `research/` and the raw data, but no existing `results/recorded_runs/` or `results/simulation_runs/`. Preserve the supplied result copy for comparison. Do not mix outputs from changed protocols in one results directory.

The actual supported command-line options are `--workers` and `--limit`. `--limit N` processes only the first N prescribed tasks; it is useful for a smoke run but does not produce a complete study. Reporting refuses to publish an incomplete prescribed grid. `--workers 1` is available for sequential execution. Worker count can affect wall-clock time; it does not change task seeds.

### Verify the certificate implementation and produce reports

```bash
.venv/bin/python research/verify_policy_audit.py
.venv/bin/python research/report_policy_study.py
```

The verification program runs the 16 supplied checks and writes `results/verification.json`. It includes direct-loss calculations, independent small-problem enumeration, hidden-outcome non-access, unit-permutation invariance, refinement properties and an optimizer early-stop case. The reporter creates the aggregate CSVs, LaTeX tables and PDF/PNG figures. Its inputs are read only, and the complete protocol grid is checked before publication outputs are written.

The reporting command also supports `--root PATH`; the default is the package root. The study runner, verifier and scaling script use their containing package root and do not accept a `--root` option.

### Run the separate computational scaling panel

```bash
.venv/bin/python research/run_policy_scaling.py
```

Run the numerical verifier before this stage: scaling checks the core hash against `results/verification.json`. The panel uses cohort sizes 160, 640 and 2,560 and source counts 3, 5, 8 and 16, removing source zero in each of the 12 fixed workloads. It is explicitly a post-primary computational panel, with one timing observation per workload and one thread for the numerical libraries and solvers. It writes `results/scaling.csv` and `results/scaling_summary.json`; it is not included in the 300-cohort statistical denominator.

### Rebuild and check the offline explorer

```bash
.venv/bin/python research/build_policy_explorer.py
node research/verify_policy_explorer.cjs
```

The builder needs the completed census CSV, recorded CSV, 200 recorded JSON files, frozen evaluation NPZs, preparation metadata and numerical verification JSON. It reconstructs saved contrasts against the frozen predictions, then writes `explorer/CRAFT_Policy_Explorer.html` and `results/policy_explorer_build.json`. It does not rerun an audit. The builder supports `--root PATH` and `--output PATH`; the default output remains inside the package.

The optional Node command executes the selectors, rendered fields, analytic slider and selected-result export with a minimal DOM surface. Its 700-case and 7,000-threshold checks are functional verification, not a browser-layout inspection. The HTML separates complete-recorded-outcome calculations from partial-audit evidence and exports a chosen case with full-precision weights.

## 4. Public data, attribution and preparation

| Archive | Records / positive outcomes | Original source and DOI | License |
|---|---:|---|---|
| Online Shoppers Purchasing Intention | 12,330 / 1,908 | [UCI record 468](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset); [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q) | CC BY 4.0 |
| Iranian Churn | 3,150 / 495 | [UCI record 563](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset); [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z) | CC BY 4.0 |

Attribution: Sakar, C. and Kastro, Y. (2018), *Online Shoppers Purchasing Intention Dataset*, UCI Machine Learning Repository. *Iranian Churn* (2020), UCI Machine Learning Repository. The latter UCI citation does not supply a named creator, so none is inferred. The dataset licenses are [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). They concern the original datasets; they do not assign a license to the study software or manuscript.

Each `provenance.json` records original source URLs, DOI, license, checksums and archive member. The raw ZIP and extracted CSV bytes are preserved. Repeated spaces in Iranian Churn column names are normalized only in the working table. The prepared tables add row and group identifiers and retain selected fields; they are derived representations, not original UCI files.

| Dataset | Disjoint feature-view sources | Excluded fields |
|---|---|---|
| Shoppers | Product browsing; support navigation; page exit metrics; session context | PageValues; Revenue as outcome |
| Churn | Usage activity; service issues; account context | Customer Value; Status; Age Group; Churn as outcome |

`PageValues` is excluded because its transaction-derived construction timing is not verifiable from the release. Churn excludes the insufficiently documented calculated customer-value field, the active/non-active state as a conservative outcome-proxy precaution, and redundant age grouping. These choices do not establish that the UCI data description is incorrect. Outcome, row, group and fold identifiers never enter a predictor. Exact feature memberships are recorded in each dataset's `protocol.json`.

Identical retained predictor profiles are grouped using predictors alone. `StratifiedGroupKFold` makes ten shuffled folds for each of seeds 27101–27105; folds 0–4 are training, 5–6 validation and 7–9 evaluation. Every row is retained, and discordant labels for an identical profile remain in one role. Outcome labels are used for stratification, but not for creating profile groups. This blocks retained-profile overlap without claiming person-identity deduplication.

Each view has a train-only histogram gradient-boosting model with train-only preprocessing and fixed hyperparameters. Mixture weights are selected by validation Brier minimization over the simplex, then mixed as `0.8 × optimum + 0.2 × uniform`. No evaluation outcome selects a model, fusion weight or feature group. The resulting models, predictions and weights are frozen before policy auditing.

`processed/split_<seed>/evaluation.npz` supplies `predictions` with shape `(n, M, 2)`, binary `y`, current `weights`, `source_names`, `original_row_id`, `predictor_group_id`, class values and seed. The other NPZs, split-role CSVs and model metadata retain the preparation interface. The supplied 35 joblib models need the corresponding scikit-learn environment to replay.

Shoppers lacks full dates, within-session timestamps and independently checkable user identifiers. Churn's documentation assigns input aggregates to months 1–9 and the outcome to month 12, but the release lacks individual dates and stable identifiers. Neither archive supports the claimed reconstruction of a chronological deployment or intervention effect.

## 5. Evidence controls, numerical limits and interpretation

Risk is the uniform cohort mean of one-half multiclass Brier loss, equal to `(p−y)^2` for the binary scalar probability. Contrast is removal risk minus incumbent risk. The policy removes only the chosen source's mass, retains every survivor's existing weight and allocates the removed mass across the survivor simplex. No source model is retrained after removal.

Known verification probabilities depend on source disagreement, not on outcomes, and are capped at 0.98. Each verification indicator is drawn independently at its recorded probability. The partial-audit input contains observed outcomes at verified positions and NaN elsewhere. Although full labels are shipped for retrospective evaluation, they are not passed as hidden outcomes to the auditor. They are used separately for coverage diagnostics, census policy ranges and the realized risk of a reported operation. The verification suite checks that changing hidden payload values, including NaNs and permuted labels, does not alter certificates.

A positive all-policy lower certificate establishes higher risk for every allowed redistribution and admissible reference moment. A negative upper certificate for one reported feasible policy establishes a usable non-increasing-risk operation. Neither a negative lower bound nor failure to find a replacement proves that a replacement is safe. Unresolved cases remain unresolved. The nominal 95% reference event is conditional on the frozen cohort and verification design; it is not a familywise 95% guarantee across all repeated masks and partitions in the package.

The reported categorical support calculations use LPs; the replacement program uses a convex quadratic formulation and independently evaluates the returned policy. A positive solver objective alone is not treated as a certificate. The sign tolerance is `1e-8`, and the default refinement gap target is `1e-6`. Primary recorded and simulated necessity calculations use at most 16 and 8 splits, respectively, and may stop early on a certified sign. Scaling uses 16 splits without sign-based early stopping. A split budget can be reached before the target gap; the saved gap and status must be retained. The largest saved scaling lower-bound gap is approximately `2.95e-4`, so completion does not assert convergence to `1e-6` in every workload.

All implementation checks use floating-point arithmetic and explicit numerical guards. They are not interval-arithmetic proofs. Different BLAS libraries, compilers or solver builds may change small residuals, near-threshold decisions and runtime. Exact bitwise reproduction of timings is neither expected nor claimed. Scaling memory reports only cached sparse support matrices, excluding solver factorization, other arrays and peak process memory. The post-primary timing observations do not estimate timing uncertainty or predictive benefit.


## 6. Supplemental analyses and tolerance-aware reporting

All extension protocols were specified after the primary evaluation and before their respective computations. They are local protocols, not public preregistrations. The original source predictions and primary analysis CSVs remain fixed. The following independent components are retained:

| Directory | Units and content |
|---|---|
| `results/extensions/portfolio` | 65 baseline rows, 35 source comparisons, 120 coalition values, 700 output permutations, ten tolerance settings, eight exact diagnostic cases, and 90 A-cohort transfer audits / 315 source candidates |
| `results/extensions/audit` | Four variants × 200 audits = 800 new audits / 2,800 source outputs, plus 23 deeper refinements |
| `results/extensions/ambiguity` | 415 feasible-reference lower certificates for V, every explicit reference witness, and five focused correctness checks |
| `results/extensions/stress` | 54 replicated multiclass workloads and small hard-label/convex-moment diagnostics |
| `results/extensions/models` | Ten mixed-learner grouped systems and two seasonal systems; 43 census cases and 258 source-audit cases |
| `results/extensions/reporting` | Actual worked certificate JSON and compact summaries |

Additional analysis commands, from the package root. The reporting programs write generated LaTeX table/fragments into a local `manuscript/` directory, which is ignored by Git and contains no distributed article source. Create the output directories first:

```bash
python -c "from pathlib import Path; Path('manuscript/tables').mkdir(parents=True, exist_ok=True)"
.venv/bin/python research/extension_portfolio_analysis.py static
.venv/bin/python research/extension_portfolio_analysis.py transfer --workers 2
.venv/bin/python research/extension_portfolio_analysis.py report
.venv/bin/python research/extension_audit_ablation.py protocol
.venv/bin/python research/extension_audit_ablation.py pilot --workers 2
.venv/bin/python research/extension_audit_ablation.py run --workers 2
.venv/bin/python research/extension_audit_ablation.py refine --workers 2
.venv/bin/python research/extension_audit_ablation.py collect
.venv/bin/python results/extensions/audit/derive_saved_checks.py
.venv/bin/python research/verify_ambiguity_certificate.py
.venv/bin/python research/extension_ambiguity_certificate.py --workers 2
.venv/bin/python research/extension_refinement_stress.py --prepare
.venv/bin/python research/extension_refinement_stress.py --run
.venv/bin/python research/extension_refinement_stress.py --diagnostics
.venv/bin/python research/extension_refinement_stress.py --summarize
.venv/bin/python research/extension_model_sensitivity.py
.venv/bin/python research/extension_reporting.py
.venv/bin/python research/build_policy_explorer.py
node research/verify_policy_explorer.cjs
```

Some scripts resume cached cases by filename. For a fresh scientific computation, use a separate copy with the supplied raw inputs and the relevant extension result directory absent. Preserve the supplied complete outputs; do not combine cases from changed code or protocols. The portfolio/audit protocols additionally fingerprint their required primary inputs. Rerunning reports or verification does not require refitting the models.

The 415 unresolved primary cases all have L upper < 0 < V lower within the declared convex evidence region. This rules out both zero-tolerance criteria in that region, rather than identifying a true hard-label state or an additive source of uncertainty. The worked certificate excludes full-reference outcomes from its displayed decision record. The explorer separately labels retrospective census data and partial-audit evidence.

A declared tolerance τ compares the retained all-policy lower certificate and candidate upper bound with that threshold, using an outward 1e-8 margin. Positive τ permits an increase in loss. Negative τ requires an improvement: excluding every removal at that threshold does not mean that retaining the unchanged service achieves the improvement. The public JSON distinguishes this case from retention necessity. All 7,000 case–tolerance renderings and strict-boundary checks pass; no browser-layout inspection is claimed.

The 32 policies certified on A include four whose unchanged use increases loss on B. The 54 stress workloads include eighteen that exhaust 64 splits, with gaps up to 0.00911270. One supplemental neural predictor reaches its fixed fitting-iteration limit and remains in the results. These observations are retained as limits of the method and study. The common-curvature extension to log loss is theoretical; the reported experiments use half-Brier loss.
