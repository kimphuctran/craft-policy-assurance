"""Post-primary computational scaling panel on 12 fixed synthetic workloads.

This panel measures computation and numerical status. It is not a confirmatory
effect evaluation or an additional collection of business-data samples.
"""
from __future__ import annotations

import os

# Set before loading numerical libraries; explicit solver settings below also
# limit HiGHS and Clarabel to one thread.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_variable] = "1"

import csv
import hashlib
import json
import platform
import time
import traceback
import warnings
from pathlib import Path

import clarabel
import numpy as np
import scipy
from scipy.optimize import OptimizeWarning
from scipy.special import expit
from threadpoolctl import threadpool_info, threadpool_limits

import policy_audit
import solver_joint
from policy_audit import PolicyAudit, census_extrema, removal_weights


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CSV_PATH = RESULTS / "scaling.csv"
SUMMARY_PATH = RESULTS / "scaling_summary.json"
N_VALUES = (160, 640, 2560)
M_VALUES = (3, 5, 8, 16)
BASE_SEED = 8261200
AUDIT_PROBABILITY = .8
ALPHA = .05
MAX_SPLITS = 16
GAP_TOLERANCE = 1e-6
VALIDATION_TOLERANCE = 1e-7
TRUTH_BETA = np.array([.8, -.6, .4, .3])
TRUTH_INTERCEPT = -.1
feature = np.arange(1., 5.)[:, None]
source = np.arange(1., 17.)[None, :]
MASTER_BETA = (TRUTH_BETA[:, None] + .65*np.sin(feature*source)
               + .25*np.cos((feature+1)*source))
MASTER_INTERCEPT = .2*np.sin(np.arange(1., 17.))
WORKLOADS = [{"n": n, "m": m, "seed": BASE_SEED+100*ni+mi}
             for ni, n in enumerate(N_VALUES)
             for mi, m in enumerate(M_VALUES)]


def install_single_thread_solvers():
    original_linprog = solver_joint.linprog
    original_settings = clarabel.DefaultSettings

    def linprog_one_thread(*args, **kwargs):
        options = dict(kwargs.get("options", {}))
        options["threads"] = 1
        kwargs["options"] = options
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning,
                                    message="Unrecognized options detected.*")
            return original_linprog(*args, **kwargs)

    def clarabel_one_thread():
        settings = original_settings()
        settings.max_threads = 1
        return settings

    solver_joint.linprog = linprog_one_thread
    clarabel.DefaultSettings = clarabel_one_thread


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


def write_json(path, value):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def write_csv(rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = CSV_PATH.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(CSV_PATH)


def generated_workload(n, m, seed):
    feature_seed, label_seed, audit_seed = np.random.SeedSequence(seed).spawn(3)
    x = np.random.default_rng(feature_seed).normal(size=(n, 4))
    true_probabilities = expit(TRUTH_INTERCEPT+x @ TRUTH_BETA)
    probabilities_one = expit(x @ MASTER_BETA[:, :m]+MASTER_INTERCEPT[:m])
    predictions = np.stack((1-probabilities_one, probabilities_one), axis=-1)
    outcomes = np.random.default_rng(label_seed).random(n) < true_probabilities
    labels = np.eye(2)[outcomes.astype(int)]
    audit_probabilities = np.full(n, AUDIT_PROBABILITY)
    mask = np.random.default_rng(audit_seed).random(n) < audit_probabilities
    observed = np.full_like(labels, np.nan)
    observed[mask] = labels[mask]
    current = np.full(m, 1/m)
    return predictions, labels, current, observed, mask, audit_probabilities


def workload(spec, verified_status):
    n, m, seed = spec["n"], spec["m"], spec["seed"]
    started = time.perf_counter()
    predictions, labels, current, observed, mask, probabilities = generated_workload(n, m, seed)
    setup_started = time.perf_counter()
    parent = PolicyAudit(predictions, current, observed, mask, probabilities, alpha=ALPHA)
    audit_source = parent.source(0)
    setup_seconds = time.perf_counter()-setup_started
    necessity = audit_source.necessity(max_splits=MAX_SPLITS,
                                      gap_tolerance=GAP_TOLERANCE, stop_on_sign=False)
    replacement = audit_source.replacement()
    certification_seconds = time.perf_counter()-setup_started
    statistics = parent.support.statistics()

    # Complete labels are used only after the timed certificate phase.
    validation_started = time.perf_counter()
    true_moments = parent.audit.moments(labels)
    event = bool(np.all(true_moments >= parent.box.lower-1e-12)
                 and np.all(true_moments <= parent.box.upper+1e-12))
    truth = census_extrema(predictions, labels, current, 0)
    baseline_risk = float(parent.audit.true_risks(current, labels)[0])
    changed_weights = removal_weights(current, 0, replacement["policy"])
    truth_replacement = float(parent.audit.true_risks(changed_weights, labels)[0]-baseline_risk)
    cached_point_excess = 0.
    for point in audit_source.cache.values():
        after = removal_weights(current, 0, point["policy"])
        actual = float(parent.audit.true_risks(after, labels)[0]-baseline_risk)
        cached_point_excess = max(cached_point_excess,
                                  point["lower"]-actual, actual-point["upper"])
    necessity_excess = float(necessity["lower"]-truth["minimum"])
    replacement_excess = float(truth_replacement-replacement["upper"])
    history = necessity["history"]
    lower_path = np.array([value["lower"] for value in history])
    upper_path = np.array([value["upper"] for value in history])
    monotone = bool(np.min(np.diff(lower_path), initial=0.) >= -1e-10
                    and np.max(np.diff(upper_path), initial=0.) <= 1e-10)
    feasible = bool(np.min(replacement["policy"]) >= -1e-10
                    and abs(replacement["policy"].sum()-1) <= 1e-10
                    and np.min(necessity["candidate_policy"]) >= -1e-10
                    and abs(necessity["candidate_policy"].sum()-1) <= 1e-10)
    finite = bool(np.isfinite(necessity["lower"]) and np.isfinite(necessity["upper"])
                  and np.isfinite(replacement["upper"]))
    truth_checks = bool(cached_point_excess <= VALIDATION_TOLERANCE
                        and necessity_excess <= VALIDATION_TOLERANCE+truth["minimum_gap"]
                        and replacement_excess <= VALIDATION_TOLERANCE)
    validation_status = ("passed_observed_checks" if finite and feasible and monotone and truth_checks
                         and event and not audit_source.invalid_evidence else "review_required")
    row = dict(n=n, m=m, policy_dimension=m-2, seed=seed, source_removed=0,
               source_weight=current[0], audit_probability=AUDIT_PROBABILITY,
               n_verified=int(mask.sum()), n_hidden=int((~mask).sum()),
               seconds_setup=setup_seconds, seconds_necessity=necessity["seconds"],
               seconds_replacement=replacement["seconds"],
               seconds_certification_total=certification_seconds,
               seconds_validation=time.perf_counter()-validation_started,
               point_queries=len(audit_source.cache), support_calls=statistics["support_calls"],
               support_fallback_calls=statistics["fallback_calls"],
               support_matrix_bytes=statistics["sparse_matrix_bytes"],
               support_build_seconds=statistics["build_seconds"],
               support_solver_seconds=statistics["total_support_seconds"],
               validated_support_brackets=statistics["validated_brackets"],
               maximum_validated_support_gap=statistics["max_validated_gap"],
               maximum_primal_residual=statistics["max_primal_residual"],
               L_lower=necessity["lower"], L_upper=necessity["upper"],
               L_gap=necessity["gap"], L_splits=necessity["splits"],
               L_status=necessity["status"], replacement_upper=replacement["upper"],
               replacement_solver_status=replacement["optimizer_status"],
               replacement_solver_residual=replacement["optimizer_primal_residual"],
               census_minimum=truth["minimum"], census_minimum_gap=truth["minimum_gap"],
               replacement_truth_contrast=truth_replacement,
               maximum_cached_point_truth_excess=cached_point_excess,
               necessity_lower_truth_excess=necessity_excess,
               replacement_upper_truth_excess=replacement_excess,
               audit_event_covered=event, truth_checks_passed=truth_checks,
               policies_feasible=feasible, refinement_monotone=monotone,
               invalid_evidence=audit_source.invalid_evidence,
               all_bounds_finite=finite, validation_status=validation_status,
               prior_independent_validation=verified_status,
               seconds_workload_total=time.perf_counter()-started)
    detail = dict(spec=spec, necessity=necessity, replacement=replacement,
                  support_statistics=statistics,
                  validation=dict(audit_event_covered=event, truth_checks_passed=truth_checks,
                                  census=truth, replacement_truth_contrast=truth_replacement,
                                  maximum_cached_point_truth_excess=cached_point_excess))
    return row, detail


def main():
    RESULTS.mkdir(exist_ok=True)
    implementation_hash = hashlib.sha256(Path(policy_audit.__file__).read_bytes()).hexdigest()
    verified = json.loads((RESULTS/"verification.json").read_text())
    matches_verified = verified["implementation_sha256"] == implementation_hash
    verified_status = ("passed_16_checks_same_core" if verified["summary"]["passed"] and matches_verified
                       else "verification_missing_or_core_changed")
    protocol = dict(panel="Post-primary computational scaling panel",
                    purpose="Runtime, numerical status and memory footprint of explicit support matrices",
                    configuration_order="Configured after the primary recorded-data and simulation runs",
                    confirmatory_effect_evaluation=False,
                    additional_independent_business_samples=False,
                    fixed_workloads=WORKLOADS, repetitions_per_cell=1,
                    outcome_dimensions=2, latent_normal_features=4,
                    generation="X_ij iid N(0,1); binary outcomes Bernoulli(sigmoid(-0.1+X beta)); source probabilities sigmoid(X B_m+b_m)",
                    truth_beta=TRUTH_BETA, truth_intercept=TRUTH_INTERCEPT,
                    master_source_beta=MASTER_BETA, master_source_intercept=MASTER_INTERCEPT,
                    source_coefficients="B_jm=beta_j+0.65 sin((j+1)(m+1))+0.25 cos((j+2)(m+1)), zero-based indices",
                    source_intercepts="b_m=0.2 sin(m+1), zero-based source index",
                    mixture_weights="Uniform, 1/M", removed_source=0,
                    policy_family="Complete survivor redistribution simplex", policy_breadth=1.,
                    audit="Independent Bernoulli indicators with known probability 0.8 for every unit",
                    audit_alpha=ALPHA, necessity_max_splits=MAX_SPLITS,
                    necessity_stop_on_sign=False, necessity_gap_tolerance=GAP_TOLERANCE,
                    truth_validation_tolerance=VALIDATION_TOLERANCE,
                    numerical_validation="Ordinary floating-point guards, not interval-arithmetic proofs",
                    memory_measure="Explicit cached A, A_ub and E sparse support matrices only; excludes factorization and process peak memory",
                    timing_measure="One sequential wall-clock observation per workload; no timing uncertainty estimates",
                    no_seed_search=True, complete_labels_used_only_after_timed_certification=True,
                    threads=dict(BLAS=1, OpenMP=1, HiGHS=1, Clarabel=1))
    summary = dict(status="running", configuration_date="2026-12-27", protocol=protocol,
                   implementation_sha256=implementation_hash,
                   independent_verification=verified_status,
                   environment=dict(python=platform.python_version(), numpy=np.__version__,
                                    scipy=scipy.__version__, clarabel=clarabel.__version__,
                                    machine=platform.machine()), rows=[], details=[])
    write_json(SUMMARY_PATH, summary)
    install_single_thread_solvers()
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        summary["environment"]["threadpools"] = threadpool_info()
        for spec in WORKLOADS:
            try:
                row, detail = workload(spec, verified_status)
            except Exception as exc:
                row = dict(**spec, validation_status="execution_error", error=repr(exc))
                detail = dict(spec=spec, error=repr(exc), traceback=traceback.format_exc())
            summary["rows"].append(row)
            summary["details"].append(detail)
            write_csv(summary["rows"])
            write_json(SUMMARY_PATH, summary)
            print(json.dumps({key: row.get(key) for key in
                              ("n", "m", "seed", "seconds_certification_total", "point_queries",
                               "L_gap", "L_status", "replacement_solver_status", "validation_status")}), flush=True)
    completed = [row for row in summary["rows"] if row["validation_status"] != "execution_error"]
    summary["status"] = "complete" if len(completed) == len(WORKLOADS) else "complete_with_errors"
    summary["seconds_panel_total"] = time.perf_counter()-started
    summary["aggregate"] = dict(workloads_requested=len(WORKLOADS), workloads_completed=len(completed),
        observed_validation_passes=sum(row["validation_status"] == "passed_observed_checks" for row in completed),
        audit_events_covered=sum(row["audit_event_covered"] for row in completed),
        truth_check_passes=sum(row["truth_checks_passed"] for row in completed),
        replacement_solver_statuses={status:sum(row["replacement_solver_status"] == status for row in completed)
                                     for status in sorted(set(row["replacement_solver_status"] for row in completed))},
        total_certification_seconds=sum(row["seconds_certification_total"] for row in completed),
        minimum_certification_seconds=min((row["seconds_certification_total"] for row in completed), default=None),
        maximum_certification_seconds=max((row["seconds_certification_total"] for row in completed), default=None),
        maximum_L_gap=max((row["L_gap"] for row in completed), default=None),
        maximum_support_matrix_bytes=max((row["support_matrix_bytes"] for row in completed), default=None),
        minimum_point_queries=min((row["point_queries"] for row in completed), default=None),
        maximum_point_queries=max((row["point_queries"] for row in completed), default=None))
    summary["implementation_unchanged_during_panel"] = (
        hashlib.sha256(Path(policy_audit.__file__).read_bytes()).hexdigest() == implementation_hash)
    write_json(SUMMARY_PATH, summary)
    print(json.dumps(json_safe(summary["aggregate"]), indent=2), flush=True)
    return int(len(completed) != len(WORKLOADS))


if __name__ == "__main__":
    raise SystemExit(main())
