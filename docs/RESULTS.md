# Results and experimental units

## Primary evaluation

The recorded study uses two archives, five repeated grouped partitions, four expected verification fractions and five masks per fraction. This gives 200 audit events. Shoppers has four feature-view sources and Churn has three, producing 700 source-level outputs. Source rows within an audit share their event; partitions and repeated masks are not independent populations.

| File | Meaning |
|---|---|
| [`census_source_cases.csv`](../results/census_source_cases.csv) | The 35 full-simplex source–partition cases |
| [`census_policy_ranges.csv`](../results/census_policy_ranges.csv) | Those 35 cases at five declared policy breadths: 175 rows |
| [`recorded_results.csv`](../results/recorded_results.csv) | The 700 source outputs from the 200 partial audits |
| [`recorded_by_dataset_fraction.csv`](../results/recorded_by_dataset_fraction.csv) | Counts grouped by archive and verification fraction |
| [`recorded_cohorts.csv`](../results/recorded_cohorts.csv) | Audit-event coverage and family-level assessment |
| [`simulation_results.csv`](../results/simulation_results.csv) | Four source outputs per independently regenerated simulation cohort: 1,200 rows |
| [`simulation_cohorts.csv`](../results/simulation_cohorts.csv) | The 300 simulation cohort/audit units |
| [`simulation_family_summary.csv`](../results/simulation_family_summary.csv) | Family-event summaries, with cell-specific binomial intervals |

At zero tolerance, the 700 recorded outputs contain 222 necessity certificates, 63 replacement certificates and 415 unresolved cases. The observed reference-event coverage is 199/200. The 300 simulation cohorts contain 99 necessity, 150 replacement and 951 unresolved source outputs; reference coverage is 299/300. No false certificate is observed in either primary assessment.

The 300 simulation cohorts comprise three regimes × two expected verification fractions × 50 independent cohorts. Clopper–Pearson intervals are computed within the homogeneous 50-cohort cells. A separate product/AM–GM argument bounds the average family error probability for the declared independent heterogeneous mixture when zero family errors are observed; it is not a binomial interval based on 1,200 independent rows.

## Supplemental analyses

### Portfolio, attribution and tolerance

[`results/extensions/portfolio/`](../results/extensions/portfolio/) retains 65 baseline rows, 35 frozen source-weight rows, the complete 120-coalition enumeration, 700 output permutations, ten threshold settings, eight exact diagnostic cases and all held-out transfer records.

Start with [`baseline_metrics.csv`](../results/extensions/portfolio/baseline_metrics.csv), [`fusion_weights.csv`](../results/extensions/portfolio/fusion_weights.csv), [`attribution_comparisons.csv`](../results/extensions/portfolio/attribution_comparisons.csv), [`case_diagnostics.csv`](../results/extensions/portfolio/case_diagnostics.csv) and [`tau_partial_overall.csv`](../results/extensions/portfolio/tau_partial_overall.csv). Every Shapley and mean permutation contrast among the 35 source cases is positive; 12 of these cases permit an improving constrained removal. These comparisons concern different operational estimands.

At `tau = 0.001`, the reused bounds give 123 universal-exceedance statements, 211 replacements within tolerance and 366 unresolved cases. At `tau = -0.001`, they give 390 exclusions of every removal, two acceptable replacements and 308 unresolved cases. For the negative threshold, exclusion does not certify that retaining the unchanged service achieves the requested improvement.

For transfer, predictor-profile groups are assigned to A or B without using outcomes. Ninety A-cohort audits produce 315 source candidates and 32 A replacement certificates. Of those policies, 28 reduce B loss and four increase it; the maximum B increase is approximately 0.001267. See [`transfer_source_results.csv`](../results/extensions/portfolio/transfer_source_results.csv) and [`transfer_summary.csv`](../results/extensions/portfolio/transfer_summary.csv). Repeated masks and overlapping partitions make these descriptive outcomes rather than independent population replications.

### Audit ablations

Each of four variants repeats the prescribed 200-audit, 700-source grid, adding 800 audits and 2,800 source outputs.

| Audit construction | Necessity | Replacement | Unresolved |
|---|---:|---:|---:|
| Primary endpoint-MGF region | 222 | 63 | 415 |
| Remove the statistical loss anchor, same slope allocation | 219 | 61 | 420 |
| Remove the anchor and reallocate its error budget to slopes | 224 | 63 | 413 |
| Ordinary Bernstein region | 211 | 52 | 437 |
| Paired uniform verification | 168 | 28 | 504 |

The loss anchor has an allocation trade-off, rather than a universal empirical advantage. The uniform comparison matches expected verification effort; realized sample sizes can differ. The high expected fraction is close to census verification: at 0.95, approximately 79.2% of records are capped at probability 0.98. See [`summary.json`](../results/extensions/audit/summary.json), [`primary_probability_summary.csv`](../results/extensions/audit/primary_probability_summary.csv) and [`verification_design_paired_counts.csv`](../results/extensions/audit/verification_design_paired_counts.csv).

### Ambiguity diagnosis

All 415 primary unresolved cases have a feasible reference witness giving a positive lower bound for the robust value, alongside a negative upper bracket for the joint minimum. Every saved reference passes its feasibility checks. The largest robust bracket width is approximately `1.66e-8`. See [`summary.json`](../results/extensions/ambiguity/summary.json), the full case records and their reference NPZ files in that directory.

The result rules out both zero-tolerance criteria over the same convex evidence region. It does not identify a unique hard-label outcome assignment or an additive allocation of uncertainty among statistical bounds, relaxation and numerical search.

### Models and seasonal separation

Ten mixed-learner grouped systems use logistic regression, random forests and a one-hidden-layer network in the first three views, with the original gradient booster retained for a fourth view. Two further shopper systems separate training, validation and evaluation by month blocks. These 12 systems yield 43 full-reference cases and 258 source-audit cases, with 79 necessity, 38 replacement and 141 unresolved results. No target-cohort certificate error is observed. One neural fit reaches its fixed iteration limit and is retained.

See [`baseline_results.csv`](../results/extensions/models/baseline_results.csv), [`summary.csv`](../results/extensions/models/summary.csv) and the per-system `runs/` records. The month blocks test seasonal separation in the released records, not prospective deployment. Model families and feature views vary together, so this is not an isolated causal comparison of learner families.

### Multiclass stress

The 54 workloads combine source counts 4, 8 and 16, class counts 3, 5 and 10, two regimes and three fixed seeds, with 160 units and verification probability 0.5. Thirty-six close the `1e-6` target gap; eighteen exhaust 64 splits, with gaps up to approximately `0.009113`. Peak process RSS is measured separately from cached support-matrix size.

[`stress_summary.csv`](../results/extensions/stress/stress_summary.csv) and [`analysis_summary.json`](../results/extensions/stress/analysis_summary.json) retain the nonclosing cases. The same-cover range-based Lipschitz comparison is not a claim against the best possible Lipschitz algorithm. Multi-start local search is a candidate-search comparator, not a global certificate. Artificial tight hard-label slices illustrate a possible relaxation gap without assigning a relaxation share to the 415 primary unresolved cases.

## Verification records

The 16 primary implementation checks are recorded in [`results/verification.json`](../results/verification.json). Five additional checks of the feasible-reference robust-value bound are in [`results/extensions/ambiguity/verification.json`](../results/extensions/ambiguity/verification.json). The explorer's 700-selection and 7,000-threshold checks are in [`results/policy_explorer_ui_verification.json`](../results/policy_explorer_ui_verification.json).

The evidence records keep numerical precision separate from display rounding. The JSON source files retain the executable policy weights, audit design and bounds needed to interpret each statement.
