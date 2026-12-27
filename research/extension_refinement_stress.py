"""Prespecified multiclass computational stress panel for policy refinement.

This extension reads the unchanged CRAFT solver. It writes only
results/extensions/stress and manuscript/extension_stress_results.tex.
Run --prepare, --pilot, then --run; --diagnostics and --summarize are separate.
The paired Lipschitz comparison uses the same queried policies and same cover
as curvature-guided refinement. It is not a second independently tuned search.
"""
from __future__ import annotations

import os
import sys
sys.dont_write_bytecode = True
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
             "RAYON_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
import hashlib
import heapq
import itertools
import json
import platform
import resource
import subprocess
import time
import traceback
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import clarabel
import numpy as np
import scipy
from scipy.optimize import OptimizeWarning, minimize
from scipy.special import softmax
from threadpoolctl import threadpool_info, threadpool_limits

import policy_audit as core
import solver_joint

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extensions/stress"
N = 160
SEEDS = (91431, 91432, 91433)
REGIMES = ("near_redundant_boundary", "heterogeneous")
M_VALUES = (4, 8, 16)
C_VALUES = (3, 5, 10)
ALPHA = .05
PI = .5
REMOVED_MASS = .35
PERTURBATION = .03
MAX_SPLITS = 64
GAP_TOL = 1e-6
CHECK_TOL = 2e-7
LOCAL_STARTS = 3
LOCAL_MAXITER = 50
WORKER_TIMEOUT = 300
WORKLOADS = [dict(index=i, n=N, m=m, c=c, regime=regime, seed=seed,
                  case_id=f"{regime}_m{m}_c{c}_s{seed}")
             for i, (regime, m, c, seed) in enumerate(itertools.product(
                 REGIMES, M_VALUES, C_VALUES, SEEDS))]
PILOT_INDICES = (0, 24, 51)
PRIMARY_FILES = ["research/protocol.json", "research/policy_audit.py",
                 "research/solver_joint.py", "research/run_policy_study.py",
                 "results/census_policy_ranges.csv", "results/recorded_results.csv",
                 "results/simulation_results.csv"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else str(float(x))
    return x


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(value), indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def memory():
    # Linux ru_maxrss is in KiB. VmRSS records current resident memory.
    current = None
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            current = int(line.split()[1]) * 1024
    return dict(current_rss_bytes=current,
                process_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))


def one_thread_solvers():
    lp_original = solver_joint.linprog
    settings_original = clarabel.DefaultSettings

    def lp(*args, **kwargs):
        options = dict(kwargs.get("options", {}))
        options["threads"] = 1
        kwargs["options"] = options
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning,
                                    message="Unrecognized options detected.*")
            return lp_original(*args, **kwargs)

    def settings():
        value = settings_original()
        value.max_threads = 1
        return value

    solver_joint.linprog = lp
    clarabel.DefaultSettings = settings


def protocol():
    return dict(
        study="Post-review multiclass refinement stress panel",
        role="Computational diagnostic; not confirmatory business-effect evidence",
        fixed_before_execution=True, no_outcome_based_seed_selection=True,
        workloads=WORKLOADS, pilot_indices=PILOT_INDICES,
        independent_bernoulli_audit_probability=PI, alpha=ALPHA,
        removed_source=0, removed_source_mass=REMOVED_MASS,
        survivor_weights="0.65 times normalized (1+0.25 sin(k)), k=1,...,M-1",
        latent_features=6, near_redundant_perturbation=PERTURBATION,
        near_boundary_outcome_probabilities="Incumbent mixture; sampled categorical outcomes, not soft observed labels",
        heterogeneous_outcome_probabilities="Base softmax regression; deterministic heterogeneous source perturbations",
        coefficient_specification="Exact deterministic trigonometric coefficients in generated_workload; independent SeedSequence child streams for features, labels and mask",
        policy_family="Complete survivor redistribution simplex",
        necessity=dict(stop_on_sign=False, max_splits=MAX_SPLITS, gap_tolerance=GAP_TOL),
        lipschitz_comparison="Same curvature-guided cover and same raw point-oracle values; global L2 range-gradient bound; all queried points used; inherited cell bounds retained",
        local_search=dict(subset="First prespecified seed in every regime/M/C cell (18 cases)",
                          starts=["uniform", "first survivor vertex", "last survivor vertex"],
                          optimizer="Nested-LP SLSQP, analytic active-envelope gradient, heuristic only",
                          maxiter=LOCAL_MAXITER, ftol=1e-10,
                          output="Projected feasible policy and independently evaluated upper bracket, never a global lower certificate"),
        per_worker_timeout_seconds=WORKER_TIMEOUT,
        memory="Separate fresh process per workload; imported-library baseline RSS, phase ru_maxrss and final process peak; cached support matrices reported separately",
        threads=dict(BLAS=1, OpenMP=1, HiGHS=1, Clarabel=1),
        hard_label_diagnostic=dict(n=10, m=[3, 4], c=3, seeds=[91601, 91602, 91603],
                                   regime="heterogeneous", pi=PI,
                                   boxes=["ordinary audit box", "controlled slice centered on a hard-label moment, halfwidth 0.03 of hidden coordinate range"],
                                   policies=["proportional", "uniform", "first vertex", "last vertex"],
                                   caveat="Controlled slice uses complete labels to construct a geometry example; it is not an operational audit or decomposition of recorded unresolved cases"),
        arithmetic="Ordinary float64 guards and numerical checks, not interval-arithmetic proofs")


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    p = jsonable(protocol())
    target = OUT / "protocol.json"
    if target.exists():
        if json.loads(target.read_text())["protocol"] != p:
            raise RuntimeError("The registered stress protocol cannot be silently changed")
        return
    write_json(target, dict(protocol=p, source_sha256_at_registration=sha(__file__),
                            primary_sha256={s: sha(ROOT/s) for s in PRIMARY_FILES},
                            registered_before_any_case_output=True))


def generated_workload(n, m, c, regime, seed):
    feature_seed, label_seed, mask_seed = np.random.SeedSequence(seed).spawn(3)
    x = np.random.default_rng(feature_seed).normal(size=(n, 6))
    d = np.arange(1., 7.)[:, None]
    j = np.arange(1., c + 1.)[None, :]
    beta = .55*np.sin(d*j/2) + .25*np.cos((d+1)*(j+1)/3)
    base = x @ beta / np.sqrt(6) + .2*np.cos(j)
    p = np.empty((n, m, c))
    for k in range(1, m):
        e = .75*np.sin((k+1)*d*(j+1)/5) + .35*np.cos((k+2)*(d+1)*j/7)
        perturbation = x @ e / np.sqrt(6) + .3*np.sin((k+1)*j)
        scale = .8 + .25*(k % 4)
        p[:, k, :] = softmax(base + scale*perturbation, axis=1)
    survivor = 1 + .25*np.sin(np.arange(1., m))
    survivor /= survivor.sum()
    weights = np.r_[REMOVED_MASS, (1-REMOVED_MASS)*survivor]
    e0 = .8*np.sin(2*d*(j+1)/5) - .4*np.cos(3*(d+1)*j/7)
    alternative = softmax(base + 1.1*(x @ e0 / np.sqrt(6)) - .25*np.cos(2*j), axis=1)
    centre_prediction = np.einsum("nmc,m->nc", p[:, 1:, :], survivor)
    if regime == "near_redundant_boundary":
        p[:, 0, :] = (1-PERTURBATION)*centre_prediction + PERTURBATION*alternative
        truth_probability = np.einsum("nmc,m->nc", p, weights)
    elif regime == "heterogeneous":
        p[:, 0, :] = alternative
        truth_probability = softmax(base, axis=1)
    else:
        raise ValueError(regime)
    cdf = np.cumsum(truth_probability, axis=1)
    cdf[:, -1] = 1.
    labels_index = (np.random.default_rng(label_seed).random(n)[:, None] > cdf).sum(axis=1)
    labels = np.eye(c)[labels_index]
    probabilities = np.full(n, PI)
    mask = np.random.default_rng(mask_seed).random(n) < probabilities
    observed = np.full_like(labels, np.nan)
    observed[mask] = labels[mask]
    description = dict(removed_prediction_mean_distance_from_survivor_centre=float(
        np.linalg.norm(p[:, 0, :]-centre_prediction, axis=1).mean()),
        predictions_sha256=hashlib.sha256(p.tobytes()).hexdigest(),
        labels_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),
        mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest())
    return p, labels, weights, observed, mask, probabilities, description


def lipschitz_constant(source):
    a = source.audit
    survivors = np.delete(np.arange(a.K), source.removed)
    # q and mu are simplex points. For a probability vector p_j,
    # |p_j' (q-mu)| <= max_c p_jc-min_c p_jc.
    ranges = np.ptp(a.predictions[:, survivors, :], axis=2)
    coordinates = a.incumbent[source.removed] * (a.target_weights[source.target] @ ranges)
    value = float(np.linalg.norm(coordinates))
    return np.nextafter(value*(1+128*np.finfo(float).eps) + 1e-14, np.inf), coordinates


def paired_refinement(source, max_splits=MAX_SPLITS):
    started = time.perf_counter()
    V = core.policy_vertices(source.audit.incumbent, source.removed, 1.)
    values = np.array([source.point(v)["lower"] for v in V])
    initial = source._cell(V, values)
    queue = [(initial.lower, 0, dict(cell=initial, lipschitz_lower=-np.inf))]
    serial = 0
    candidate = source.point(initial.candidate)
    best_upper, best_r = candidate["minimum_upper"], initial.candidate.copy()
    constant, coordinates = lipschitz_constant(source)
    lip_seconds = 0.
    history = []

    def record(step):
        nonlocal lip_seconds
        t0 = time.perf_counter()
        points = list(source.cache.values())
        policies = np.asarray([p["policy"] for p in points])
        bounds = np.asarray([p["lower"] for p in points])
        for _, _, item in queue:
            vertices = item["cell"].vertices
            distances = np.linalg.norm(policies[:, None, :] - vertices[None, :, :], axis=2).max(axis=1)
            allowance = 1e-12*(1+np.abs(bounds).max()+constant*distances.max())
            value = float(np.max(bounds-constant*distances)-allowance)
            item["lipschitz_lower"] = max(item["lipschitz_lower"], value)
        lip_lower = min(item["lipschitz_lower"] for _, _, item in queue)
        lip_seconds += time.perf_counter()-t0
        history.append(dict(splits=step, active_cells=len(queue),
                            point_queries=len(source.cache), curvature_lower=float(queue[0][0]),
                            lipschitz_lower=lip_lower, upper=float(best_upper),
                            curvature_gap=max(0., float(best_upper-queue[0][0])),
                            lipschitz_gap=max(0., float(best_upper-lip_lower))))

    record(0)
    reason = "budget"
    for step in range(max_splits+1):
        if source.invalid_evidence:
            reason = "inconsistent_evidence"
            break
        if best_upper-queue[0][0] <= GAP_TOL:
            reason = "gap_tolerance"
            break
        if step == max_splits or len(V) == 1:
            break
        _, _, parent = heapq.heappop(queue)
        cell = parent["cell"]
        distances = np.sum((cell.vertices[:, None, :]-cell.vertices[None, :, :])**2, axis=2)
        ia, ib = np.unravel_index(np.argmax(distances), distances.shape)
        if distances[ia, ib] <= 1e-26:
            heapq.heappush(queue, (cell.lower, serial, parent))
            reason = "policy_resolution"
            break
        midpoint = (cell.vertices[ia]+cell.vertices[ib])/2
        inherited = (cell.lower_values[ia]+cell.lower_values[ib])/2 + source.quadratic(midpoint)
        inherited -= (source.quadratic(cell.vertices[ia])+source.quadratic(cell.vertices[ib]))/2
        new_lower = max(source.point(midpoint)["lower"], inherited)
        for index in (ia, ib):
            child_v, child_l = cell.vertices.copy(), cell.lower_values.copy()
            child_v[index], child_l[index] = midpoint, new_lower
            child = source._cell(child_v, child_l, cell.depth+1, cell.lower)
            serial += 1
            heapq.heappush(queue, (child.lower, serial,
                                  dict(cell=child, lipschitz_lower=parent["lipschitz_lower"])))
            point = source.point(child.candidate)
            if point["minimum_upper"] < best_upper:
                best_upper, best_r = point["minimum_upper"], child.candidate.copy()
        record(step+1)
    result = dict(history[-1], status=reason, candidate_policy=best_r,
                  seconds=time.perf_counter()-started, lipschitz_comparison_seconds=lip_seconds,
                  lipschitz_constant=constant, gradient_coordinate_bounds=coordinates,
                  history=history, invalid_evidence=source.invalid_evidence)
    if source.invalid_evidence:
        result.update(curvature_lower=-np.inf, lipschitz_lower=-np.inf,
                      upper=np.inf, curvature_gap=np.inf, lipschitz_gap=np.inf)
    return result


def local_search(source):
    """Heuristic nested-LP local search; only final point bounds are certified."""
    started = time.perf_counter()
    parent = source.parent
    model = source.support._build_lp(source.target)
    observed = parent.box.observed_moments[source.target]
    m = source.audit.K-1
    starts = [np.full(m, 1/m), np.eye(m)[0], np.eye(m)[-1]]
    records = []
    lp_calls = 0

    def objective(r):
        nonlocal lp_calls
        d = source.T @ r + source.d0
        direction = np.r_[d, 0.]
        coefficients = np.asarray(model["A"].T @ direction).ravel()
        result = solver_joint.linprog(
            coefficients, A_ub=model["A_ub"], b_ub=model["b_ub"],
            A_eq=model["E"], b_eq=np.ones(source.support.H), bounds=(0, 1),
            method="highs", options={"time_limit": 60,
                "primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
        lp_calls += 1
        if not result.success:
            raise RuntimeError(f"Nested LP: {result.status}: {result.message}")
        theta = observed + model["A"] @ result.x
        value = source.quadratic(r) + direction @ theta
        gradient = 2*source.A @ r + source.b + source.T.T @ theta[:-1]
        return float(value), gradient

    for index, initial in enumerate(starts):
        row = dict(start=index)
        try:
            result = minimize(objective, initial, jac=True, method="SLSQP",
                              bounds=[(0., 1.)]*m,
                              constraints={"type": "eq", "fun": lambda r: r.sum()-1,
                                           "jac": lambda r: np.ones(m)},
                              options={"maxiter": LOCAL_MAXITER, "ftol": 1e-10})
            r = core.simplex_projection(result.x)
            row.update(success=bool(result.success), status=str(result.message),
                       iterations=int(result.nit), raw_objective=float(result.fun))
        except Exception as exc:
            r = initial.copy()
            row.update(success=False, status=f"{type(exc).__name__}: {exc}", iterations=None,
                       raw_objective=None)
        checked = source.point(r)
        row.update(policy=r, checked_minimum_upper=checked["minimum_upper"],
                   feasible_reference_bracket=checked["minimum_upper_from_feasible_bracket"],
                   policy_feasible=bool(r.min() >= 0 and abs(r.sum()-1) < 1e-10))
        records.append(row)
    best = min(records, key=lambda x: x["checked_minimum_upper"])
    return dict(runs=records, best_checked_upper=best["checked_minimum_upper"],
                best_policy=best["policy"], lp_calls=lp_calls,
                seconds=time.perf_counter()-started,
                interpretation="Heuristic candidate search and valid pointwise upper brackets only")


def validation(source, labels, refinement, replacement, query_points):
    audit = source.audit
    truth = audit.moments(labels)
    box = source.parent.box
    covered = bool(np.all(truth >= box.lower-1e-12) and np.all(truth <= box.upper+1e-12))
    census = core.census_extrema(audit.predictions, labels, audit.incumbent, source.removed)
    risk = float(audit.true_risks(audit.incumbent, labels)[0])
    point_excess = 0.
    for point in query_points:
        w = core.removal_weights(audit.incumbent, source.removed, point["policy"])
        value = float(audit.true_risks(w, labels)[0]-risk)
        point_excess = max(point_excess, point["lower"]-value, value-point["upper"])
    r = replacement["policy"]
    w = core.removal_weights(audit.incumbent, source.removed, r)
    replacement_value = float(audit.true_risks(w, labels)[0]-risk)
    necessity_excess = max(refinement["curvature_lower"], refinement["lipschitz_lower"])-census["minimum"]
    replacement_excess = replacement_value-replacement["upper"]
    checked = bool(point_excess <= CHECK_TOL and necessity_excess <= CHECK_TOL+census["minimum_gap"]
                   and replacement_excess <= CHECK_TOL)
    h = refinement["history"]
    monotone = all(np.min(np.diff([x[key] for x in h]), initial=0.) >= -1e-10
                   for key in ["curvature_lower", "lipschitz_lower"])
    monotone = monotone and np.max(np.diff([x["upper"] for x in h]), initial=0.) <= 1e-10
    bracket = bool(max(refinement["curvature_lower"], refinement["lipschitz_lower"])
                   <= refinement["upper"]+CHECK_TOL)
    policy_feasible = all(np.min(x) >= -1e-10 and abs(np.sum(x)-1) <= 1e-10
                          for x in [r, refinement["candidate_policy"]])
    return dict(audit_event_covered=covered, census_minimum=census["minimum"],
                census_minimum_lower=census["minimum_lower"], census_minimum_gap=census["minimum_gap"],
                baseline_risk=risk, replacement_truth_contrast=replacement_value,
                maximum_point_truth_excess=point_excess, necessity_lower_truth_excess=necessity_excess,
                replacement_upper_truth_excess=replacement_excess, observed_truth_checks_passed=checked,
                conditional_truth_check_passed=(checked if covered else None),
                history_monotone=bool(monotone), brackets_ordered=bracket,
                policies_feasible=bool(policy_feasible))


def worker(spec):
    started = time.perf_counter()
    baseline = memory()
    p, labels, w, observed, mask, probabilities, generator = generated_workload(
        spec["n"], spec["m"], spec["c"], spec["regime"], spec["seed"])
    t0 = time.perf_counter()
    parent = core.PolicyAudit(p, w, observed, mask, probabilities, alpha=ALPHA)
    source = parent.source(0)
    setup_seconds = time.perf_counter()-t0
    refinement = paired_refinement(source)
    refine_memory = memory()
    queries_at_refinement = list(source.cache.values())
    replacement = source.replacement()
    certification_seconds = time.perf_counter()-t0
    certificate_memory = memory()
    support_statistics = parent.support.statistics()
    local = local_search(source) if spec["seed"] == SEEDS[0] and not source.invalid_evidence else None
    local_memory = memory()
    t1 = time.perf_counter()
    checks = validation(source, labels, refinement, replacement, queries_at_refinement)
    validation_seconds = time.perf_counter()-t1
    final_memory = memory()
    failures = []
    if source.invalid_evidence:
        failures.append("invalid_evidence")
    if not checks["history_monotone"]:
        failures.append("nonmonotone_history")
    if not checks["brackets_ordered"]:
        failures.append("unordered_brackets")
    if not checks["policies_feasible"]:
        failures.append("infeasible_policy")
    if checks["audit_event_covered"] and not checks["observed_truth_checks_passed"]:
        failures.append("conditional_truth_check_failed")
    row = dict(**spec, n_verified=int(mask.sum()), n_hidden=int((~mask).sum()),
               policy_dimension=spec["m"]-2, source_mass=float(w[0]),
               setup_seconds=setup_seconds, refinement_seconds=refinement["seconds"],
               lipschitz_comparison_seconds=refinement["lipschitz_comparison_seconds"],
               replacement_seconds=replacement["seconds"], certification_seconds=certification_seconds,
               validation_seconds=validation_seconds, splits=refinement["splits"],
               status=refinement["status"], point_queries=refinement["point_queries"],
               curvature_lower=refinement["curvature_lower"], lipschitz_lower=refinement["lipschitz_lower"],
               L_upper=refinement["upper"], curvature_gap=refinement["curvature_gap"],
               lipschitz_gap=refinement["lipschitz_gap"],
               curvature_minus_lipschitz_lower=refinement["curvature_lower"]-refinement["lipschitz_lower"],
               lipschitz_constant=refinement["lipschitz_constant"],
               local_search_performed=local is not None,
               local_best_upper=None if local is None else local["best_checked_upper"],
               local_seconds=None if local is None else local["seconds"],
               local_lp_calls=None if local is None else local["lp_calls"],
               replacement_upper=replacement["upper"],
               replacement_solver_status=replacement["optimizer_status"],
               cached_support_matrix_bytes=support_statistics["sparse_matrix_bytes"],
               support_calls=support_statistics["support_calls"],
               support_fallback_calls=support_statistics["fallback_calls"],
               baseline_current_rss_bytes=baseline["current_rss_bytes"],
               baseline_peak_rss_bytes=baseline["process_peak_rss_bytes"],
               refinement_peak_rss_bytes=refine_memory["process_peak_rss_bytes"],
               certification_peak_rss_bytes=certificate_memory["process_peak_rss_bytes"],
               certification_peak_above_baseline_bytes=max(0, certificate_memory["process_peak_rss_bytes"]-baseline["current_rss_bytes"]),
               local_phase_peak_rss_bytes=local_memory["process_peak_rss_bytes"],
               process_peak_rss_bytes=final_memory["process_peak_rss_bytes"],
               validation_status="passed_observed_checks" if not failures else "review_required",
               failure_flags=";".join(failures), **checks,
               worker_seconds=time.perf_counter()-started)
    return dict(row=row, refinement=refinement, replacement=replacement, local_search=local,
                generator=generator, support_statistics=support_statistics,
                source_sha256=sha(__file__), core_sha256=sha(core.__file__),
                environment=dict(python=platform.python_version(), numpy=np.__version__,
                                 scipy=scipy.__version__, clarabel=clarabel.__version__,
                                 platform=platform.platform(), threadpools=threadpool_info()))


def run_worker(spec):
    path = OUT / "cases" / f"{spec['case_id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.perf_counter()
    try:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--case", str(spec["index"])],
                                cwd=ROOT, capture_output=True, text=True, timeout=WORKER_TIMEOUT,
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        if path.exists():
            return json.loads(path.read_text())
        failure = dict(spec=spec, status="worker_failure", returncode=result.returncode,
                       stderr=result.stderr[-12000:], stdout=result.stdout[-4000:])
    except subprocess.TimeoutExpired as exc:
        failure = dict(spec=spec, status="worker_timeout", timeout_seconds=WORKER_TIMEOUT,
                       stdout=str(exc.stdout)[-4000:], stderr=str(exc.stderr)[-4000:])
    failure["controller_seconds"] = time.perf_counter()-t0
    write_json(path, failure)
    return failure


def diagnostic():
    rows = []
    for m, seed in itertools.product((3, 4), (91601, 91602, 91603)):
        p, labels, w, observed, mask, pi, generator = generated_workload(10, m, 3, "heterogeneous", seed)
        original = core.PolicyAudit(p, w, observed, mask, pi, alpha=ALPHA)
        a = original.audit
        hidden = np.flatnonzero(~mask)
        assignments = np.asarray(list(itertools.product(range(3), repeat=len(hidden))), dtype=int)
        moments = np.broadcast_to(original.box.observed_moments[0], (len(assignments), m)).copy()
        for j, i in enumerate(hidden):
            moments += a.target_weights[0, i] * a.vertex_moments[i, assignments[:, j], :]
        truth = a.moments(labels)
        hidden_range = a.target_weights[0, hidden] @ (a.item_upper[hidden]-a.item_lower[hidden])
        lo = truth-.03*hidden_range
        hi = truth+.03*hidden_range
        controlled = replace(original.box, lower=np.nextafter(lo, -np.inf),
                             upper=np.nextafter(hi, np.inf), valid=True)
        for name, box in [("ordinary_audit", original.box), ("controlled_moment_slice", controlled)]:
            feasible = np.all(moments >= box.lower[0]-1e-12, axis=1) & np.all(moments <= box.upper[0]+1e-12, axis=1)
            support = solver_joint.JointSupport(a, box, mode="joint", verify_primal=True, time_limit=60)
            parent = SimpleNamespace(audit=a, box=box, support=support, alpha=ALPHA)
            source = core.SourcePolicyAudit(parent, 0, 0)
            policies = core.conventional_policies(w, 0)
            policies.update(first_vertex=np.eye(m-1)[0], last_vertex=np.eye(m-1)[-1])
            for policy_name, r in policies.items():
                checked = source.point(r)
                values = source.quadratic(r) + moments[feasible, :-1] @ (source.T @ r+source.d0)
                hard_min = float(values.min()) if len(values) else None
                hard_max = float(values.max()) if len(values) else None
                rows.append(dict(m=m, c=3, n=10, seed=seed, box=name,
                                 hidden_units=len(hidden), total_hard_completions=len(assignments),
                                 feasible_hard_completions=int(feasible.sum()), policy=policy_name,
                                 hard_minimum=hard_min, hard_maximum=hard_max,
                                 convex_minimum_lower=checked["lower"],
                                 convex_minimum_upper=checked["minimum_upper"],
                                 convex_maximum_upper=checked["upper"],
                                 relaxation_gap_lower=None if hard_min is None else hard_min-checked["minimum_upper"],
                                 relaxation_gap_upper=None if hard_min is None else hard_min-checked["lower"],
                                 validated_feasible_support_bracket=checked["minimum_upper_from_feasible_bracket"],
                                 true_hard_moment_in_box=bool(np.all(truth>=box.lower-1e-12) and np.all(truth<=box.upper+1e-12)),
                                 negative_status=checked["negative_status"], positive_status=checked["positive_status"]))
    write_csv(OUT/"hard_label_diagnostic.csv", rows)
    write_json(OUT/"hard_label_diagnostic.json", dict(rows=rows, protocol=protocol()["hard_label_diagnostic"],
                                                     source_sha256=sha(__file__)))
    print(json.dumps({"diagnostic_rows":len(rows),"positive_gap_rows":sum((r["relaxation_gap_lower"] or 0)>1e-8 for r in rows)}), flush=True)


def summarize():
    cases = [json.loads(p.read_text()) for p in sorted((OUT/"cases").glob("*.json"))]
    rows = [x["row"] for x in cases if "row" in x]
    write_csv(OUT/"stress_cases.csv", rows)
    groups = []
    for regime, m, c in itertools.product(REGIMES, M_VALUES, C_VALUES):
        values = [r for r in rows if (r["regime"],r["m"],r["c"])==(regime,m,c)]
        if not values:
            continue
        finite = [r for r in values if isinstance(r["curvature_gap"],(int,float))]
        group = dict(regime=regime, m=m, c=c, cases=len(values),
                     gap_closed=sum(r["status"]=="gap_tolerance" for r in values),
                     budget_exhausted=sum(r["status"]=="budget" for r in values),
                     failures=sum(r["validation_status"]!="passed_observed_checks" for r in values))
        for key in ["certification_seconds", "refinement_seconds", "lipschitz_comparison_seconds",
                    "curvature_gap", "lipschitz_gap", "curvature_minus_lipschitz_lower",
                    "process_peak_rss_bytes", "certification_peak_rss_bytes",
                    "certification_peak_above_baseline_bytes", "cached_support_matrix_bytes", "point_queries"]:
            vv=[r[key] for r in finite if isinstance(r[key],(int,float))]
            group[key+"_median"]=float(np.median(vv)) if vv else None
            group[key+"_max"]=float(np.max(vv)) if vv else None
        groups.append(group)
    write_csv(OUT/"stress_summary.csv", groups)
    registered=json.loads((OUT/"protocol.json").read_text())
    unchanged={s:sha(ROOT/s)==h for s,h in registered["primary_sha256"].items()}
    result=dict(planned_cases=len(WORKLOADS), completed_cases=len(rows), failed_workers=len(cases)-len(rows),
                complete=len(cases)==len(WORKLOADS), failures=[x for x in cases if "row" not in x],
                groups=groups, primary_files_unchanged=unchanged, source_sha256=sha(__file__),
                summed_worker_seconds=sum(r["worker_seconds"] for r in rows),
                rows_passing_observed_checks=sum(r["validation_status"]=="passed_observed_checks" for r in rows),
                gap_closed=sum(r["status"]=="gap_tolerance" for r in rows),
                budget_exhausted=sum(r["status"]=="budget" for r in rows),
                curvature_tighter=sum(r["curvature_minus_lipschitz_lower"]>1e-10 for r in rows
                                      if isinstance(r["curvature_minus_lipschitz_lower"],(int,float))),
                local_search_cases=sum(r["local_search_performed"] for r in rows))
    write_json(OUT/"summary.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ["groups","failures"]},indent=2),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--diagnostics",action="store_true")
    parser.add_argument("--summarize",action="store_true")
    parser.add_argument("--case",type=int)
    args=parser.parse_args()
    if args.case is not None:
        spec=WORKLOADS[args.case]
        path=OUT/"cases"/f"{spec['case_id']}.json"
        one_thread_solvers()
        try:
            with threadpool_limits(limits=1):
                result=worker(spec)
        except Exception as exc:
            result=dict(spec=spec,status="worker_exception",error=f"{type(exc).__name__}: {exc}",
                        traceback=traceback.format_exc(),memory=memory(),source_sha256=sha(__file__))
        write_json(path,result)
        return
    prepare()
    if args.pilot or args.run:
        selected=[WORKLOADS[i] for i in PILOT_INDICES] if args.pilot else WORKLOADS
        for spec in selected:
            result=run_worker(spec)
            row=result.get("row",{})
            print(json.dumps(dict(case=spec["case_id"],status=row.get("status",result.get("status")),
                                  seconds=row.get("worker_seconds"),splits=row.get("splits"),
                                  gap=row.get("curvature_gap"),validation=row.get("validation_status"))),flush=True)
        summarize()
    if args.diagnostics:
        one_thread_solvers()
        with threadpool_limits(limits=1):
            diagnostic()
    if args.summarize:
        summarize()


if __name__=="__main__":
    main()
