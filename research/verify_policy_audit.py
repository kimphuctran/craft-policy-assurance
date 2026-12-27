"""Focused numerical verification of source-removal policy certificates.

Reference calculations use direct losses, active-face enumeration of small
quadratic programs, enumeration of a tiny hidden-outcome polytope, and an
independent binary LP. These checks do not replace the mathematical proofs or
constitute interval-arithmetic validation of the floating-point implementation.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import platform
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import clarabel
import numpy as np
import scipy
from scipy.optimize import linprog

import policy_audit as core


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "verification.json"
VALUE_TOL = 3e-7
checks = []


def record(name, passed, **details):
    checks.append({"name": name, "passed": bool(passed), "details": details})


def embed_scalar(x):
    return np.stack((x, 1 - np.asarray(x)), axis=-1)


def direct_removed_weights(w, m, r):
    """Independent construction, without the implementation's helper."""
    answer = np.zeros_like(w, dtype=float)
    survivors = [k for k in range(len(w)) if k != m]
    for k, fraction in zip(survivors, r):
        answer[k] = w[k] + w[m] * fraction
    return answer


def direct_contrast(p, y, w, m, r, omega):
    old = np.einsum("nmc,m->nc", p, w)
    new = np.einsum("nmc,m->nc", p, direct_removed_weights(w, m, r))
    return float(omega @ (.5 * np.sum((new-y)**2 - (old-y)**2, axis=1)))


def direct_moments(p, y, w, targets):
    anchor = np.einsum("nmc,m->nc", p, w)
    residual = anchor-y
    diff = p[:, 1:, :] - p[:, :1, :]
    slopes = np.einsum("nmc,nc->nm", diff, residual)
    loss = .5 * np.sum(residual**2, axis=1)
    return targets @ np.column_stack((slopes, loss))


def face_qp(A, b, c):
    """Small independent QP reference by enumerating every nonempty face."""
    n = len(b)
    candidates = []
    for size in range(1, n+1):
        for face in itertools.combinations(range(n), size):
            face = np.asarray(face, int)
            Af = A[np.ix_(face, face)]
            system = np.block([[2*Af, np.ones((size, 1))],
                               [np.ones((1, size)), np.zeros((1, 1))]])
            rhs = np.r_[-b[face], 1.]
            solution = np.linalg.lstsq(system, rhs, rcond=None)[0]
            if np.max(np.abs(system @ solution-rhs)) > 1e-8:
                continue
            if np.min(solution[:size]) < -1e-9:
                continue
            x = np.zeros(n)
            x[face] = np.maximum(solution[:size], 0)
            x /= x.sum()
            candidates.append((float(x @ A @ x+b @ x+c), x))
    if not candidates:
        raise RuntimeError("No feasible active-face QP candidate")
    return min(candidates, key=lambda x: x[0])


def loss_qp(p, y, w, m, vertices, omega):
    """Risk polynomial formed from the replacement predictions themselves."""
    predictions = np.asarray([
        np.einsum("nmc,m->nc", p, direct_removed_weights(w, m, r))
        for r in vertices])
    old = np.einsum("nmc,m->nc", p, w)
    A = .5*np.einsum("inc,jnc,n->ij", predictions, predictions, omega)
    b = -np.einsum("inc,nc,n->i", predictions, y, omega)
    c = .5*float(omega @ np.sum(y*y-(old-y)**2, axis=1))
    return A, b, c


def simplex_grid(vertices, resolution=120):
    count = len(vertices)
    if count == 1:
        return vertices.copy()
    if count == 2:
        t = np.linspace(0, 1, resolution+1)
        return (1-t[:, None])*vertices[0] + t[:, None]*vertices[1]
    if count == 3:
        bary = np.array([(i/resolution, j/resolution,
                          1-(i+j)/resolution)
                         for i in range(resolution+1)
                         for j in range(resolution-i+1)])
        return bary @ vertices
    raise ValueError("Verification grids are deliberately limited to dimension two")


def family_feasibility(r, w, m, breadth, tol=2e-8):
    r = np.asarray(r)
    remaining = np.delete(w, m)
    centre = remaining/remaining.sum() if remaining.sum() else np.full(len(r), 1/len(r))
    if abs(r.sum()-1) > tol or np.min(r) < -tol:
        return False
    if breadth == 0:
        return bool(np.max(np.abs(r-centre)) <= tol)
    bary = (r-(1-breadth)*centre)/breadth
    return bool(np.min(bary) >= -tol and abs(bary.sum()-1) <= tol)


class BinaryReference:
    """Independent LP/polytope model for a small categorical binary audit."""
    def __init__(self, p, w, observed, mask, targets, box):
        self.p, self.w = p, w
        self.mask, self.targets = mask, targets
        self.hidden = np.flatnonzero(~mask)
        self.base = observed.copy()
        self.base[~mask] = (0., 1.)
        theta0 = direct_moments(p, self.base, w, targets).ravel()
        columns = []
        for hidden in self.hidden:
            yy = self.base.copy()
            yy[hidden] = (1., 0.)
            columns.append(direct_moments(p, yy, w, targets).ravel()-theta0)
        matrix = np.column_stack(columns)
        self.C = np.vstack((matrix, -matrix))
        self.d = np.r_[box.upper.ravel()-theta0,
                       theta0-box.lower.ravel()]
        h = len(self.hidden)
        all_C = np.vstack((self.C, np.eye(h), -np.eye(h)))
        all_d = np.r_[self.d, np.ones(h), np.zeros(h)]
        vertices = {}
        for active in itertools.combinations(range(len(all_d)), h):
            active = list(active)
            C = all_C[active]
            if np.linalg.matrix_rank(C, tol=1e-11) != h:
                continue
            x = np.linalg.solve(C, all_d[active])
            if np.max(all_C @ x-all_d) <= 2e-9:
                vertices[tuple(np.round(x, 11))] = x
        if not vertices:
            raise RuntimeError("The independent hidden-state polytope is empty")
        self.vertices = np.asarray(list(vertices.values()))
        all_hard = np.asarray(list(itertools.product((0., 1.), repeat=h)))
        self.hard = all_hard[np.max(all_hard @ self.C.T-self.d, axis=1) <= 1e-10]
        self.all_hard_count = len(all_hard)

    def labels(self, hidden_values):
        yy = self.base.copy()
        yy[self.hidden] = embed_scalar(np.asarray(hidden_values))
        return yy

    def coefficients(self, m, r, target):
        omega = self.targets[target]
        base = direct_contrast(self.p, self.base, self.w, m, r, omega)
        coefficients = []
        for unit in self.hidden:
            yy = self.base.copy()
            yy[unit] = (1., 0.)
            coefficients.append(direct_contrast(self.p, yy, self.w, m, r, omega)-base)
        return base, np.asarray(coefficients)

    def values(self, m, r, target, states=None):
        base, coefficients = self.coefficients(m, r, target)
        states = self.vertices if states is None else states
        return base + states @ coefficients

    def lp(self, m, r, target):
        base, coefficients = self.coefficients(m, r, target)
        lo = linprog(coefficients, A_ub=self.C, b_ub=self.d,
                     bounds=[(0., 1.)]*len(coefficients), method="highs")
        hi = linprog(-coefficients, A_ub=self.C, b_ub=self.d,
                     bounds=[(0., 1.)]*len(coefficients), method="highs")
        if not lo.success or not hi.success:
            raise RuntimeError("Independent nested LP did not solve")
        return float(base+lo.fun), float(base-hi.fun)

    def extrema(self, m, target, vertices, states=None):
        """Complete one-dimensional envelope solution, with no core solver."""
        b0 = self.values(m, vertices[0], target, states)
        if len(vertices) == 1:
            return {"L": float(b0.min()), "V": float(b0.max()),
                    "rV": vertices[0], "curvature_spread": 0.}
        b1 = self.values(m, vertices[1], target, states)
        bh = self.values(m, vertices.mean(axis=0), target, states)
        curvature = 2*(b1+b0-2*bh)
        a = float(curvature.mean())
        slope = b1-b0-a
        candidates = [0., 1.]
        if a > 1e-14:
            candidates.extend(np.clip(-slope/(2*a), 0, 1))
        for i, j in itertools.combinations(range(len(b0)), 2):
            denominator = slope[i]-slope[j]
            if abs(denominator) > 1e-13:
                point = (b0[j]-b0[i])/denominator
                if 0 <= point <= 1:
                    candidates.append(float(point))
        tt = np.asarray(candidates)
        values = a*tt[:, None]**2 + tt[:, None]*slope + b0
        minima = b0.copy()
        if a > 1e-14:
            tmin = np.clip(-slope/(2*a), 0, 1)
            minima = a*tmin*tmin + slope*tmin + b0
        else:
            minima = np.minimum(b0, b1)
        idx = int(np.argmin(values.max(axis=1)))
        return {"L": float(minima.min()), "V": float(values[idx].max()),
                "rV": (1-tt[idx])*vertices[0]+tt[idx]*vertices[1],
                "curvature_spread": float(np.ptp(curvature)),
                "a": a, "slope": slope, "intercept": b0}


def make_tiny(mode="joint", payload=None, permutation=None):
    rng = np.random.default_rng(0)
    x = rng.uniform(.05, .95, (8, 3))
    p = embed_scalar(x)
    binary = rng.integers(0, 2, 8)
    binary[5:] = (1, 0, 1)  # One of the feasible hard-label completions.
    y = embed_scalar(binary).astype(float)
    mask = np.arange(8) < 5
    observed = y.copy()
    observed[~mask] = np.nan if payload is None else payload
    w = np.array([.5, .2, .3])
    targets = np.array([np.full(8, 1/8), [.2, .1, .15, .1, .05, .1, .1, .2]])
    probabilities = np.full(8, .95)
    if permutation is not None:
        p, y, observed, mask, probabilities = [a[permutation] for a in (p, y, observed, mask, probabilities)]
        targets = targets[:, permutation]
    audit = core.PolicyAudit(p, w, observed, mask, probabilities,
                             target_weights=targets, mode=mode)
    return audit, p, y, w, observed, mask, probabilities, targets


def verify_examples():
    p = embed_scalar(np.tile([.4, 0., 1.], (100, 1)))
    y = embed_scalar(np.r_[np.ones(52), np.zeros(48)])
    w = np.array([.5, .1, .4])
    result = core.census_extrema(p, y, w, 0)
    expected = {"minimum": -.0064, "maximum": .138,
                "uniform": .0105, "proportional": .072}
    errors = [abs(result["minimum"]-expected["minimum"]),
              abs(result["maximum"]-expected["maximum"])]
    errors += [abs(result["fixed"][k]-expected[k]) for k in ("uniform", "proportional")]
    record("exact_categorical_counterexample", max(errors) < 1e-10
           and np.max(np.abs(result["minimising_policy"]-[.76, .24])) < 2e-7
           and result["vertices_all_positive"] and result["fixed_both_positive"]
           and result["policy_dependent_sign"] and not result["all_policy_positive"],
           observed=result, maximum_error=max(errors), expected=expected)
    census = core.PolicyAudit(p, w, y, np.ones(100, bool), np.ones(100)).source(0)
    necessity = census.necessity(stop_on_sign=False)
    replacement = census.replacement()
    record("census_L_equals_V", necessity["lower"] <= -.0064 + 1e-10
           and necessity["upper"] >= -.0064 - 1e-10
           and abs(replacement["upper"]+.0064) < 1e-9,
           necessity=necessity, replacement=replacement)
    redundant = census.point(np.array([.6, .4]))
    record("prediction_reproduction_zero_contrast", redundant["lower"] <= 0 <= redundant["upper"]
           and max(abs(redundant["lower"]), abs(redundant["upper"])) < 1e-9,
           interval=redundant)

    p = embed_scalar(np.tile([.5, 0., .2], (100, 1)))
    y = embed_scalar(np.r_[np.ones(45), np.zeros(45), np.ones(5), np.zeros(5)])
    mask = np.arange(100) < 90
    observed = y.copy()
    observed[~mask] = np.nan
    probabilities = np.where(mask, 1., .1)
    w = np.array([.5, .25, .25])
    source = core.PolicyAudit(p, w, observed, mask, probabilities).source(0)
    necessity = source.necessity(max_splits=16, stop_on_sign=False)
    replacement = source.replacement()
    record("partial_audit_nonvacuity", necessity["lower"] > 0
           and abs(necessity["lower"]-.0675) < VALUE_TOL
           and abs(necessity["upper"]-.0675) < VALUE_TOL
           and abs(replacement["upper"]-.0975) < VALUE_TOL,
           expected_L=.0675, expected_V=.0975,
           necessity=necessity, replacement=replacement)


def verify_census_grid():
    rng = np.random.default_rng(2041)
    p = rng.dirichlet(np.array([1.2, 1.4, 1.1]), size=(9, 4))
    y = np.eye(3)[rng.integers(0, 3, 9)]
    w = np.array([.4, .25, .2, .15])
    omega = np.arange(1., 10.)
    omega /= omega.sum()
    details = []
    passed = True
    for m in (0, 2):
        for breadth in (0., .35, 1.):
            vertices = core.policy_vertices(w, m, breadth)
            result = core.census_extrema(p, y, w, m, omega, breadth)
            A, b, c = loss_qp(p, y, w, m, vertices, omega)
            reference, bary = face_qp(A, b, c)
            grid = simplex_grid(vertices)
            grid_values = np.array([direct_contrast(p, y, w, m, r, omega) for r in grid])
            actual_at_candidate = direct_contrast(p, y, w, m, result["minimising_policy"], omega)
            ok = (abs(result["minimum"]-reference) < VALUE_TOL
                  and result["minimum_lower"] <= reference + 1e-9
                  and abs(result["maximum"]-grid_values.max()) < 1e-10
                  and grid_values.min() >= reference - 1e-10
                  and abs(actual_at_candidate-result["minimum"]) < 1e-10
                  and family_feasibility(result["minimising_policy"], w, m, breadth))
            passed &= ok
            details.append({"removed": m, "breadth": breadth, "passed": ok,
                            "reference_minimum": reference, "reported_minimum": result["minimum"],
                            "reported_lower": result["minimum_lower"],
                            "grid_minimum": float(grid_values.min()),
                            "grid_maximum": float(grid_values.max()), "grid_size": len(grid),
                            "candidate_risk_contrast": actual_at_candidate})
    record("census_extrema_vs_independent_faces_and_dense_grid", passed, cases=details)


def verify_partial_audit():
    audit, p, y, w, observed, mask, probabilities, targets = make_tiny()
    reference = BinaryReference(p, w, observed, mask, targets, audit.box)
    true_moments = direct_moments(p, y, w, targets)
    record("tiny_audit_restricts_hidden_binary_labels",
           0 < len(reference.hard) < reference.all_hard_count
           and np.all(true_moments >= audit.box.lower-1e-10)
           and np.all(true_moments <= audit.box.upper+1e-10),
           hidden_count=len(reference.hidden), all_hard_completions=reference.all_hard_count,
           feasible_hard_completions=len(reference.hard),
           continuous_polytope_vertices=len(reference.vertices),
           hard_completions=reference.hard)

    nested_errors, enclosure_errors = [], []
    for target in (0, 1):
        source = audit.source(0, target)
        for t in np.linspace(0, 1, 17):
            r = np.array([1-t, t])
            lo, hi = reference.lp(0, r, target)
            values = reference.values(0, r, target)
            point = source.point(r)
            nested_errors.extend([abs(lo-values.min()), abs(hi-values.max())])
            enclosure_errors.append(max(point["lower"]-lo, hi-point["upper"],
                                        lo-point["minimum_upper"], 0.))
    record("independent_nested_LP_and_point_certificates",
           max(nested_errors) < 5e-8 and max(enclosure_errors) < 5e-8,
           maximum_LP_vertex_difference=max(nested_errors),
           maximum_enclosure_violation=max(enclosure_errors), points_checked=34)

    cases, histories, inclusion = [], [], []
    for target in (0, 1):
        for m in (0, 1, 2):
            previous = None
            for breadth in (0., .4, 1.):
                vertices = core.policy_vertices(w, m, breadth)
                exact = reference.extrema(m, target, vertices)
                hard = reference.extrema(m, target, vertices, reference.hard)
                source = audit.source(m, target)
                necessity = source.necessity(breadth, max_splits=64,
                                            gap_tolerance=1e-8, stop_on_sign=False)
                replacement = source.replacement(breadth)
                risk_at_replacement = reference.values(m, replacement["policy"], target).max()
                status_ok = replacement["optimizer_status"] in ("Solved", "AlmostSolved")
                ok = (necessity["lower"] <= exact["L"]+VALUE_TOL
                      and necessity["upper"] >= exact["L"]-VALUE_TOL
                      and necessity["lower"] <= hard["L"]+VALUE_TOL
                      and exact["L"] <= hard["L"]+VALUE_TOL
                      and replacement["upper"] >= risk_at_replacement-VALUE_TOL
                      and abs(replacement["upper"]-exact["V"]) < 2e-6
                      and status_ok
                      and abs(replacement["optimizer_objective"]-exact["V"]) < 2e-6
                      and family_feasibility(necessity["candidate_policy"], w, m, breadth)
                      and family_feasibility(replacement["policy"], w, m, breadth)
                      and exact["curvature_spread"] < 1e-10)
                cases.append({"target": target, "removed": m, "breadth": breadth,
                              "passed": ok, "L_continuous_reference": exact["L"],
                              "L_hard_label_reference": hard["L"],
                              "L_lower": necessity["lower"], "L_upper": necessity["upper"],
                              "L_gap": necessity["gap"], "splits": necessity["splits"],
                              "V_reference": exact["V"], "replacement_upper": replacement["upper"],
                              "replacement_reference_risk": float(risk_at_replacement),
                              "dual_QP_objective": replacement["optimizer_objective"],
                              "dual_QP_status": replacement["optimizer_status"],
                              "candidate_policy": necessity["candidate_policy"],
                              "replacement_policy": replacement["policy"]})
                history = necessity["history"]
                lowers = np.array([row["lower"] for row in history])
                uppers = np.array([row["upper"] for row in history])
                hist_ok = (np.min(np.diff(lowers), initial=0.) >= -1e-10
                           and np.max(np.diff(uppers), initial=0.) <= 1e-10
                           and np.max(lowers-exact["L"]) < VALUE_TOL
                           and np.max(exact["L"]-uppers) < VALUE_TOL
                           and np.max(lowers-uppers) < VALUE_TOL)
                histories.append({"target": target, "removed": m, "breadth": breadth,
                                  "passed": hist_ok, "history": history})
                if previous is not None:
                    nested = all(family_feasibility(v, w, m, breadth) for v in previous[0])
                    monotone = exact["L"] <= previous[1]["L"]+1e-9 and exact["V"] <= previous[1]["V"]+1e-9
                    inclusion.append(bool(nested and monotone))
                previous = vertices, exact
    record("partial_lower_enumeration_and_robust_dual_QP", all(row["passed"] for row in cases),
           cases=cases,
           interpretation="Hard-label enumeration and the convexified LP region are distinguished; negative L is not a guaranteed removal improvement.")
    record("policy_family_inclusion_and_feasibility", all(inclusion) and all(row["passed"] for row in cases),
           nested_family_pairs=len(inclusion))
    record("refinement_monotonicity_and_brackets", all(row["passed"] for row in histories)
           and any(len(row["history"]) > 1 for row in histories), cases=histories)

    dense = []
    for target, m in ((0, 0), (1, 2)):
        vertices = core.policy_vertices(w, m, 1.)
        exact = reference.extrema(m, target, vertices)
        tt = np.linspace(0, 1, 4001)
        values = exact["a"]*tt[:, None]**2 + tt[:, None]*exact["slope"] + exact["intercept"]
        grid_L, grid_V = float(values.min()), float(values.max(axis=1).min())
        lipschitz = max(np.abs(exact["slope"]).max(),
                        np.abs(2*exact["a"]+exact["slope"]).max())
        lower_error = abs(exact["a"])/(4*4000**2)+1e-9
        upper_error = lipschitz/(2*4000)+1e-9
        ok = (-1e-9 <= grid_L-exact["L"] <= lower_error
              and -1e-9 <= grid_V-exact["V"] <= upper_error)
        dense.append({"target": target, "removed": m, "passed": ok,
                      "dense_grid_size": len(tt), "grid_L": grid_L, "grid_V": grid_V,
                      "reference_L": exact["L"], "reference_V": exact["V"],
                      "grid_L_error_bound": lower_error, "grid_V_error_bound": upper_error})
    record("robust_and_joint_minima_vs_dense_policy_grid", all(row["passed"] for row in dense), cases=dense)

    targetwise, p, y, w, observed, mask, probabilities, targets = make_tiny(mode="targetwise")
    separate = BinaryReference(p, w, observed, mask, targets[1:2],
                               SimpleNamespace(lower=targetwise.box.lower[1:2], upper=targetwise.box.upper[1:2]))
    exact = separate.extrema(0, 0, core.policy_vertices(w, 0, .6))
    result = targetwise.source(0, 1).replacement(.6)
    record("nonzero_target_index_in_targetwise_dual",
           abs(result["upper"]-exact["V"]) < 2e-6
           and family_feasibility(result["policy"], w, 0, .6),
           reference_V=exact["V"], result=result)


def verify_nonaccess_and_permutation():
    original = make_tiny()[0]
    payloads = [np.array([[1e12, -1e12], [np.inf, -np.inf], [np.nan, np.nan]]),
                np.array([[0., 1.], [1., 0.], [1., 0.]])]
    base_source = original.source(0, 1)
    baseline = base_source.necessity(.6, max_splits=32, stop_on_sign=False)
    base_replacement = base_source.replacement(.6)
    differences = []
    for payload in payloads:
        altered = make_tiny(payload=payload)[0]
        source = altered.source(0, 1)
        result = source.necessity(.6, max_splits=32, stop_on_sign=False)
        replacement = source.replacement(.6)
        differences += [abs(result[key]-baseline[key]) for key in ("lower", "upper")]
        differences += [abs(replacement[key]-base_replacement[key]) for key in ("lower", "upper")]
        differences += [float(np.max(np.abs(altered.box.lower-original.box.lower))),
                        float(np.max(np.abs(altered.box.upper-original.box.upper)))]
    record("hidden_labels_are_not_accessed", max(differences) < 1e-12,
           maximum_change=max(differences),
           hidden_payloads="NaN versus arbitrary finite/invalid values and permuted binary labels")
    permutation = np.array([7, 0, 5, 2, 1, 6, 4, 3])
    permuted = make_tiny(permutation=permutation)[0]
    source = permuted.source(0, 1)
    result = source.necessity(.6, max_splits=32, stop_on_sign=False)
    replacement = source.replacement(.6)
    differences = [abs(result[key]-baseline[key]) for key in ("lower", "upper")]
    differences += [abs(replacement[key]-base_replacement[key]) for key in ("lower", "upper")]
    record("matched_unit_permutation_invariance", max(differences) < VALUE_TOL,
           maximum_change=max(differences), permutation=permutation)


def verify_optimizer_independent_qp_bound():
    A = np.array([[2., .2, 0.], [.2, 1.3, .1], [0., .1, .8]])
    b, c = np.array([-.4, .2, .6]), .15
    reference, _ = face_qp(A, b, c)
    original = core.minimize
    try:
        core.minimize = lambda fun, x0, **kwargs: SimpleNamespace(
            x=np.asarray(x0), success=False, message="verification: forced early stop")
        result = core.simplex_qp(A, b, c, start=np.array([.05, .05, .9]))
    finally:
        core.minimize = original
    record("QP_lower_bound_survives_optimizer_early_stop",
           not result["success"] and result["lower"] <= reference + 1e-10
           and result["value"] >= reference - 1e-10 and result["gap"] > 1e-3,
           independent_minimum=reference, result=result)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else str(float(value))
    return value


def main():
    started = time.perf_counter()
    implementation = Path(core.__file__)
    before = hashlib.sha256(implementation.read_bytes()).hexdigest()
    for name, function in [
        ("examples", verify_examples),
        ("census_grid", verify_census_grid),
        ("partial_audit", verify_partial_audit),
        ("nonaccess_and_permutation", verify_nonaccess_and_permutation),
        ("optimizer_bound", verify_optimizer_independent_qp_bound),
    ]:
        try:
            function()
        except Exception as exc:
            record(name+"_execution", False, error=repr(exc), traceback=traceback.format_exc())
    after = hashlib.sha256(implementation.read_bytes()).hexdigest()
    record("implementation_unchanged_during_verification", before == after,
           sha256_before=before, sha256_after=after)
    failures = [row["name"] for row in checks if not row["passed"]]
    result = {
        "verification_date": "2026-12-27",
        "implementation": str(implementation), "implementation_sha256": after,
        "scope": "Focused functional checks of the policy certificate and its scientific distinctions.",
        "limitations": "Floating-point verification on deliberately small cases; mathematical and interval-arithmetic claims are separate.",
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "clarabel": clarabel.__version__},
        "summary": {"passed": not failures, "checks": len(checks),
                    "passed_checks": len(checks)-len(failures), "failed_checks": failures,
                    "seconds": time.perf_counter()-started},
        "checks": checks,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False)+"\n")
    print(json.dumps(result["summary"], indent=2))
    print(str(OUTPUT))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
