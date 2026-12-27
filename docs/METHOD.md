# Method and interpretation

## Intervention

Let the frozen mixture use weights `w`. Removing source `m` allocates its mass `w[m]` among the survivors through a simplex vector `r`. Each surviving weight becomes `w[k] + w[m] * r[k]`; the removed weight becomes zero. This preserves survivor weights from below and changes no trained source model.

The empirical contrast is the risk of that removed mixture minus the incumbent risk on a declared cohort. The implementation uses one-half vector Brier loss, equal to `(probability - binary_label)^2` in the binary studies. Positive contrasts mean worse loss after removal.

## Reference evidence

Only verified outcomes enter the partial-audit input. Unverified outcome rows are masked. Verification indicators are independent Bernoulli draws with recorded positive probabilities determined without using outcomes. Design-based tail bounds produce a simultaneous region for shared outcome moments; categorical compatibility constraints restrict that region further.

The shared event covers the source statements within the given audit. Repeating masks and data partitions does not extend that guarantee to a familywise statement across the complete repository. Full outcomes supplied for retrospective assessment are used separately to calculate reference coverage and realized contrasts.

## Two different quantifiers

Write `B(r, theta)` for the risk contrast under an allowed removal policy and an audit-compatible reference state. The joint minimum is

```text
L = min_r min_theta B(r, theta).
```

A lower certificate for `L` above `tau` establishes that every removal exceeds the tolerance for every reference state. When `tau >= 0`, retaining the unchanged mixture satisfies the contrast tolerance because its contrast is zero. At negative `tau`, the requirement is an improvement and the unchanged mixture does not satisfy it.

The robust replacement value is

```text
V = min_r max_theta B(r, theta).
```

A feasible reported policy with an independently evaluated upper contrast at or below `tau` supports replacement. A low joint minimum alone does not provide this certificate: the favorable policy/reference pair may fail for other compatible reference states.

The implementation applies an outward numerical margin of `1e-8`. The explorer compares retained valid bounds with a declared grid of absolute tolerances. It does not choose a threshold using hidden incumbent risk, and it does not refine the optimizer separately for each threshold.

## Certificates and ambiguity

The common quadratic curvature of the half-Brier contrast supports a simplicial lower-bound construction. Refinement preserves inherited lower bounds. A convex support-dual program generates a feasible replacement, after which the candidate's worst-case contrast is evaluated independently.

For an explicitly feasible reference state, a lower bound on its policy minimum is also a lower bound on `V`. Together with an upper bracket on `L`, this can establish

```text
L_upper < tau < V_lower.
```

Neither of the two decision criteria holds over that unchanged reference region. Additional search over the same policy family cannot remove this ambiguity. The result concerns the declared convex moment region; it does not identify a unique hard-label completion or partition the uncertainty into additive statistical and numerical components.

All 415 unresolved primary cases satisfy the zero-tolerance diagnostic. Their reference witnesses and validation details are retained under `results/extensions/ambiguity/`. The deepest primary follow-up also shows that 23 initially open lower brackets close to the numerical target without changing a verdict.

## What the attribution comparisons measure

The source-coalition calculation enumerates every nonempty coalition and normalizes its incumbent weights within that coalition. Its empty coalition is the training-prior predictor. Shapley values allocate the risk reduction relative to that baseline. Output permutation contrasts randomize the output of one fixed source while preserving the original fusion weights.

Those are defined attribution estimands. CRAFT asks a different operational question about all allowable reallocations of the removed mass and the audit-compatible references. A positive attribution can therefore coexist with an improving removal without making the attribution calculation incorrect.

## Computational and statistical boundaries

The implementation uses floating-point arithmetic, explicit numerical guards and independent small-case checks. Solver convergence alone is not treated as a certificate, and the checks are not interval-arithmetic proofs. An unclosed numerical bracket retains its measured gap and budget status.

The confidence argument requires known positive inclusion probabilities and independent verification under the fixed design. It does not automatically cover estimated propensities, unrecorded outcome-dependent verification or adaptive acquisition. The policy guarantee concerns the supplied cohort and frozen service. Transfer to another cohort needs new evidence or a separate transport argument.

The present executable study is half-Brier throughout. The common-curvature argument suggests extensions to smooth losses under additional domain conditions, but the code and saved results do not claim log-loss certification.
