# CRAFT: policy-aware risk assurance

CRAFT—Compatibility-aware Risk Auditing for Fusion and Transparency—studies when evidence supports retaining or removing one source from a fixed prediction mixture. Removing a source leaves a choice about redistributing its weight. Outcomes may also be available only for selectively verified records. CRAFT treats the allowed redistribution policies and the available outcome evidence explicitly.

The repository contains the algorithms, frozen benchmark preparations, full numerical outputs, figures and an interactive result explorer for *Source-removal decisions under selective verification: Policy-aware risk assurance*.

[Explore the saved audit results](https://kimphuctran.github.io/craft-policy-assurance/) · [Reproduction guide](docs/REPRODUCIBILITY.md) · [Method and interpretation](docs/METHOD.md) · [Research source PDF](docs/CRAFT_Source_Code.pdf)

## The decision being certified

The incumbent prediction models and fusion weights are fixed. A removal policy sets the selected source's weight to zero, retains every survivor's existing weight, and redistributes only the removed mass. Risk is mean half-vector-Brier loss on a declared cohort. A contrast is the removed-system risk minus the incumbent risk.

For a declared loss tolerance `tau`, the report distinguishes:

| Statement | Required evidence | Meaning |
|---|---|---|
| Every admissible removal exceeds the tolerance | A global lower certificate above `tau` | Retention is necessary within the declared policy family when the unchanged incumbent itself meets the tolerance |
| One executable replacement meets the tolerance | A feasible replacement and an independently evaluated upper contrast bound at or below `tau` | The reported replacement works for every reference state allowed by the audit region |
| Unresolved | Neither criterion is certified | A contribution score or a failed search does not supply the missing evidence |

A positive tolerance permits a stated loss increase. A negative tolerance requires an improvement. At a negative tolerance, excluding every removal does not mean that retaining the unchanged system achieves that improvement. The explorer and its JSON exports preserve this distinction.

An additional feasible-reference lower bound on the robust value diagnoses ambiguity that further policy search cannot remove within the same evidence region. This is different from stopping because a numerical budget has been exhausted.

![Worked certificate from the Iranian Churn account-context audit](figures/fig_worked_certificate.png)

The example is an actual saved audit record. It contains executable replacement weights, its declared cohort, the audit count, the loss tolerance and the interval supporting the decision. The [full-precision record](results/extensions/reporting/worked_certificate.json) excludes hidden full-reference outcomes from its displayed decision evidence.

## Recorded results

These are the supplied study outputs, not estimates of performance in a new organization. Repeated partitions and masks overlap; source rows within an audit share one audit event.

| Evaluation | Unit and recorded outcome |
|---|---|
| Complete recorded outcomes | 35 source–partition cases: 23 positive over the whole policy family, 4 negative throughout, and 8 with both signs |
| Primary partial verification | 200 audits / 700 source evaluations: 222 retention-necessity certificates at zero tolerance, 63 replacement certificates and 415 unresolved cases |
| Primary simulation | 300 independent cohorts / 1,200 source outputs: 99 necessity, 150 replacement and 951 unresolved results |
| Ambiguity diagnosis | All 415 primary unresolved cases have a negative upper bracket for the joint minimum and a positive lower bound for the robust value within the same convex evidence region |
| Source attribution comparisons | 120 coalition values and 700 source-output permutations; all 35 Shapley values and all 35 mean permutation contrasts are positive, while 12 cases admit an improving removal |
| Audit ablations | Four variants × 200 audits = 800 additional audits / 2,800 source outputs, plus deeper refinement of 23 primary cases |
| Transfer to a group-disjoint holdout | 32 replacements certified on cohort A: 28 reduce loss on B and 4 increase it |
| Model and seasonal sensitivity | 12 systems / 43 complete-reference cases / 258 source-audit cases: 79 necessity, 38 replacement and 141 unresolved results |
| Multiclass stress study | 54 workloads with 3, 5 or 10 classes and 4, 8 or 16 sources: 36 close the target gap and 18 exhaust 64 splits |

No false certificate was observed in the primary recorded or simulated evaluations. That finite observation does not establish zero future error. The nominal reference-event guarantee is conditional on the fixed cohort, known positive verification probabilities and independent Bernoulli verification. It is not a simultaneous guarantee across every repeated partition and mask in this repository.

The [results guide](docs/RESULTS.md) identifies the files behind these summaries and their denominators. Attribution comparisons concern different estimands; a positive Shapley allocation or permutation contrast is not described as an incorrect attribution merely because a different removal policy improves risk.

## Quick start

Use Python 3.12. The complete direct-dependency pins are in [research/requirements.txt](research/requirements.txt). Node.js 24 is needed only for the optional explorer checks; the saved HTML opens without a server or external assets.

```bash
git clone https://github.com/kimphuctran/craft-policy-assurance.git
cd craft-policy-assurance
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/manifest.py --check
python research/report_policy_study.py --check-only
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. The direct commands use `python` from the activated environment.

Run the focused checks without altering the shipped outputs:

```bash
python tools/check_reproduction.py
```

This command uses a temporary copy, validates the complete primary grids, runs the 16 certificate checks and five robust-value checks, and checks all 700 source-audit selections and 7,000 case–tolerance renderings in the saved explorer. It does not refit models or recompute the full audit, transfer or stress studies. The numerical and UI checks have been run in the recorded local environment; the GitHub Actions workflow runs the same command after a fresh dependency installation.

Open `explorer/CRAFT_Policy_Explorer.html` locally, or use the project site linked above. The explorer displays saved results and evaluates a small analytical example; it is not a service for uploading new organizational data.

## Reproduce or extend the study

The [reproduction guide](docs/REPRODUCIBILITY.md) gives the complete commands for preparing data, fitting the feature-view models, running the primary census/audits/simulation, reproducing every supplemental analysis, regenerating figures and rebuilding the explorer. It also documents software versions and numerical tolerances.

Several experiment runners resume by filename. For a fresh computation or a modified protocol, work in a separate copy with the relevant cached run directory removed. Keep the supplied results as a comparison record. The original source predictions and primary analysis CSVs are frozen; supplemental protocols were specified after the primary evaluation and before their respective computations. They are local protocols, not public preregistrations.

## Repository map

| Path | Purpose |
|---|---|
| `research/` | Algorithms, data preparation, experiment runners, reporting, verification, protocols and pinned requirements |
| `data/new_benchmarks/` | UCI originals, attribution, retained-field tables, grouped partitions, fitted models and frozen predictions |
| `results/recorded_runs/` | 200 primary recorded-audit JSON records |
| `results/simulation_runs/` | 300 primary independently regenerated cohort records |
| `results/extensions/` | Portfolio comparisons, ablations, ambiguity witnesses, stress runs, heterogeneous models and reporting records |
| `figures/` | Numerical figures as PDF and PNG |
| `explorer/` | Self-contained saved-result explorer |
| `docs/` | Method, data/result interpretation, reproduction instructions and the 152-page listing of the research programs |
| `tools/` | Public inventory and focused reproduction checks |
| `.github/workflows/` | Automated verification workflow |
| `PUBLIC_MANIFEST.json` | File sizes and SHA-256 digests for the published snapshot |

## Scope and limits

The source views are groups of fields within two public tables; they are not independent suppliers, sensors or organizations. The mixed-learner and month-block analyses broaden the computational assessment but do not constitute a prospective deployment study. No interviews, human-participant evaluation, causal business effects or source-acquisition costs are measured here.

A certificate concerns the cohort and policy family in its record. Four of the 32 A-certified replacements increase loss when transferred unchanged to B. Statistical assumptions do not automatically hold for naturally occurring or misspecified verification propensities. At expected verification fraction 0.95, about 79.2% of records hit the 0.98 probability cap, so this setting is close to census verification.

The reference domain is a convex relaxation of categorical outcome completions. A feasible relaxed witness need not be a realizable hard-label assignment. Floating-point guards and independent small-problem checks support the numerical implementation but are not interval-arithmetic proofs. Eighteen multiclass stress workloads retain nonzero gaps at their split budget; the largest is approximately 0.009113. The source-attribution counterexamples can involve small absolute loss changes. Economic materiality must be supplied through a justified tolerance or utility specification.

## Project history

My research on decision support in 2016–2023 shaped my interest in how much a prediction depends on each source of evidence. In 2026–2027, I prepared and shared the CRAFT code and results explorer so readers can test how redistributing a source’s weight affects the decision to remove it. — Kim Phuc Tran

## Data, rights and citation

The original datasets are [Online Shoppers Purchasing Intention](https://doi.org/10.24432/C5F88Q) and [Iranian Churn](https://doi.org/10.24432/C5JW3Z), released through the UCI Machine Learning Repository under CC BY 4.0. Their original bytes, provenance and licenses are retained. The [data guide](docs/DATA.md) explains the transformations and exclusions.

Original CRAFT software and documentation retain their copyright. No additional software reuse license is granted in this repository; see [LICENSES.md](LICENSES.md) for the distinction between the software and the third-party datasets.

Please cite the software and the original datasets when reporting work based on these computations. [CITATION.cff](CITATION.cff) supplies the software citation. Record the Git commit used in an analysis.

Kim Phuc Tran · [ORCID](https://orcid.org/0000-0002-6005-1497) · [Academic website](https://sites.google.com/view/kim-phuc-tran)
