"""Run the declared census, selective-verification and synthetic evaluations."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import expit

from policy_audit import (PolicyAudit, census_extrema, conventional_policies,
                          json_ready, removal_weights, SIGN_TOL)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((Path(__file__).with_name("protocol.json")).read_text())
RESULTS = ROOT / "results"


def load_cohort(dataset, seed):
    path = ROOT / "data/new_benchmarks" / dataset / "processed" / f"split_{seed}" / "evaluation.npz"
    z = np.load(path, allow_pickle=False)
    return z["predictions"], np.eye(2)[z["y"].astype(int)], z["weights"], z["source_names"].tolist()


def audit_probabilities(predictions, expected_fraction):
    mean = predictions.mean(axis=1)
    disagreement = np.mean(np.sum((predictions - mean[:, None, :]) ** 2, axis=-1), axis=1)
    order = np.argsort(disagreement, kind="stable")
    percentile = np.empty(len(order))
    percentile[order] = (np.arange(len(order)) + 0.5) / len(order)
    score = 0.5 + percentile
    lo, hi = 0.0, 100.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.minimum(0.98, mid * score).mean() < expected_fraction:
            lo = mid
        else:
            hi = mid
    return np.minimum(0.98, (lo + hi) * score / 2)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(json_ready(obj), indent=2, allow_nan=False))
    tmp.replace(path)


def run_census():
    rows = []
    for dataset in PROTOCOL["recorded_data"]["datasets"]:
        for seed in PROTOCOL["recorded_data"]["partition_seeds"]:
            p, y, w, names = load_cohort(dataset, seed)
            for m, source in enumerate(names):
                for breadth in PROTOCOL["restricted_policy_breadths"]:
                    result = census_extrema(p, y, w, m, breadth=breadth)
                    rows.append(dict(dataset=dataset, seed=seed, n=len(y), source=m,
                        source_name=source, source_weight=w[m], breadth=breadth,
                        minimum=result["minimum"], minimum_lower=result["minimum_lower"],
                        minimum_gap=result["minimum_gap"], maximum=result["maximum"],
                        proportional=result["fixed"]["proportional"], uniform=result["fixed"]["uniform"],
                        risk=result["risk"], all_policy_positive=result["all_policy_positive"],
                        policy_dependent_sign=result["policy_dependent_sign"],
                        fixed_both_positive=result["fixed_both_positive"],
                        vertices_all_positive=result["vertices_all_positive"],
                        minimising_policy=json.dumps(result["minimising_policy"].tolist()),
                        vertex_values=json.dumps(result["vertex_values"].tolist())))
    frame = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    frame.to_csv(RESULTS / "census_policy_ranges.csv", index=False)
    print(frame[frame.breadth == 1].groupby("dataset")[["all_policy_positive", "policy_dependent_sign", "fixed_both_positive", "vertices_all_positive"]].sum().to_string(), flush=True)
    return frame


def audit_trial(predictions, labels, weights, mask_seed, fraction, metadata, max_splits):
    started = time.perf_counter()
    rng = np.random.default_rng(mask_seed)
    probabilities = audit_probabilities(predictions, fraction)
    mask = rng.random(len(labels)) < probabilities
    observed = np.full_like(labels, np.nan)
    observed[mask] = labels[mask]
    a = PolicyAudit(predictions, weights, observed, mask, probabilities,
                    alpha=PROTOCOL["reference_event_alpha"])
    theta_true = a.audit.moments(labels)
    event = bool(np.all(theta_true >= a.box.lower - 1e-12) and np.all(theta_true <= a.box.upper + 1e-12))
    rows, detail = [], []
    for m in range(predictions.shape[1]):
        source = a.source(m)
        fixed = {name: source.point(r) for name, r in conventional_policies(weights, m).items()}
        vertices = [source.point(r) for r in np.eye(predictions.shape[1] - 1)]
        necessity = source.necessity(max_splits=max_splits, stop_on_sign=True)
        replacement = source.replacement()
        truth = census_extrema(predictions, labels, weights, m)
        after = removal_weights(weights, m, replacement["policy"])
        actual_change = float(a.audit.true_risks(after, labels)[0] - a.audit.true_risks(weights, labels)[0])
        fixed_coverage = all(x["lower"] - 1e-10 <= truth["fixed"][name] <= x["upper"] + 1e-10 for name, x in fixed.items())
        allpositive = bool(necessity["lower"] > SIGN_TOL and not source.invalid_evidence)
        removable = bool(replacement["upper"] < -SIGN_TOL and not source.invalid_evidence)
        any_fixed_positive = max(x["lower"] for x in fixed.values()) > SIGN_TOL
        rows.append(dict(**metadata, source=m, n=len(labels), fraction=fraction,
            mask_seed=mask_seed, n_verified=int(mask.sum()), event_covered=event,
            fixed_intervals_covered=bool(fixed_coverage),
            lower_all_policy=necessity["lower"], lower_global_upper_bracket=necessity["upper"],
            lower_gap=necessity["gap"], lower_status=necessity["status"],
            lower_splits=necessity["splits"],
            replacement_upper=replacement["upper"], replacement_actual=actual_change,
            replacement_solver=replacement["optimizer_status"],
            all_policy_positive=allpositive, robust_replacement=removable,
            certified_policy_dependence=bool(any_fixed_positive and removable),
            unresolved=bool(not allpositive and not removable),
            wrong_necessity=bool(allpositive and truth["minimum"] <= 0),
            wrong_replacement=bool(removable and actual_change > 0),
            census_minimum=truth["minimum"], census_maximum=truth["maximum"],
            census_all_policy_positive=truth["all_policy_positive"],
            census_policy_dependent=truth["policy_dependent_sign"],
            fixed_proportional_lower=fixed["proportional"]["lower"],
            fixed_proportional_upper=fixed["proportional"]["upper"],
            fixed_uniform_lower=fixed["uniform"]["lower"],
            fixed_uniform_upper=fixed["uniform"]["upper"],
            menu_positive=bool(min(x["lower"] for x in fixed.values()) > SIGN_TOL),
            vertex_positive=bool(min(x["lower"] for x in vertices) > SIGN_TOL),
            invalid_evidence=source.invalid_evidence,
            seconds_necessity=necessity["seconds"], seconds_replacement=replacement["seconds"],
            point_queries=len(source.cache)))
        detail.append(dict(source=m, fixed=fixed, necessity=necessity, replacement=replacement,
                           truth=truth, actual_change=actual_change))
    return dict(metadata=metadata, rows=rows, details=detail,
                audit=dict(mask=mask.astype(int), probabilities=probabilities,
                           lower=a.box.lower, upper=a.box.upper,
                           event_covered=event, mask_seed=mask_seed),
                support_statistics=a.support.statistics(),
                seconds=time.perf_counter() - started)


def recorded_task(task):
    dataset, seed, fraction, repetition = task
    dest = RESULTS / "recorded_runs" / f"{dataset}_{seed}_{int(fraction*100):02d}_{repetition:02d}.json"
    if dest.exists():
        return str(dest)
    p, y, w, _ = load_cohort(dataset, seed)
    dataset_index = PROTOCOL["recorded_data"]["datasets"].index(dataset)
    mask_seed = PROTOCOL["recorded_data"]["mask_seed_offset"] + dataset_index * 100000 + seed * 10 + int(fraction*100)*1000 + repetition
    result = audit_trial(p, y, w, mask_seed, fraction,
                         dict(dataset=dataset, seed=seed, repetition=repetition),
                         PROTOCOL["numerics"]["necessity_max_splits_recorded"])
    write_json(dest, result)
    return str(dest)


def synthetic_cohort(regime, seed):
    rng = np.random.default_rng(seed)
    n = PROTOCOL["simulation"]["cohort_size"]
    x = rng.normal(size=(n, 3))
    if regime == "complementary":
        truth = expit(x[:, 0] + x[:, 1] + x[:, 2])
        p = np.column_stack((expit(1.5*x[:, 0]), expit(1.5*x[:, 1]),
                             expit(1.5*x[:, 2]), expit(-x[:, 0] + .5*x[:, 2])))
    elif regime == "redundant":
        truth = expit(x[:, 0] + .5*x[:, 1])
        a, b = expit(x[:, 0]), expit(x[:, 1])
        p = np.column_stack((a, a, .5*(a+b), b))
    elif regime == "biased":
        truth = expit(x[:, 0] + x[:, 1])
        p = np.column_stack((expit(.9*x[:, 0]+.9*x[:, 1]),
                             expit(.9*x[:, 0]-.9*x[:, 1]+1),
                             expit(-.4*x[:, 0]+1.1*x[:, 1]-.5), np.full(n, .2)))
    else:
        raise ValueError(regime)
    labels = np.eye(2)[(rng.random(n) < truth).astype(int)]
    return np.stack((1-p, p), axis=-1), labels, np.array(PROTOCOL["simulation"]["incumbent_weights"])


def simulation_task(task):
    regime, fraction, repetition = task
    dest = RESULTS / "simulation_runs" / f"{regime}_{int(fraction*100):02d}_{repetition:03d}.json"
    if dest.exists():
        return str(dest)
    regime_index = PROTOCOL["simulation"]["regimes"].index(regime)
    seed = PROTOCOL["simulation"]["seed_offset"] + regime_index * 10000 + int(fraction*100)*100 + repetition
    p, y, w = synthetic_cohort(regime, seed)
    result = audit_trial(p, y, w, seed + 2000000, fraction,
                         dict(regime=regime, cohort_seed=seed, repetition=repetition),
                         PROTOCOL["numerics"]["necessity_max_splits_simulation"])
    write_json(dest, result)
    return str(dest)


def collect(folder, output):
    rows = []
    for path in sorted((RESULTS/folder).glob("*.json")):
        rows.extend(json.loads(path.read_text())["rows"])
    if rows:
        frame = pd.DataFrame(rows)
        frame.to_csv(RESULTS/output, index=False)
        return frame
    return pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["census", "recorded", "simulation", "collect"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.stage == "census":
        run_census()
        return
    if args.stage == "collect":
        for name in ["recorded", "simulation"]:
            f = collect(name+"_runs", name+"_results.csv")
            print(name, len(f), flush=True)
        return
    if args.stage == "recorded":
        spec = PROTOCOL["recorded_data"]
        tasks = [(d,s,f,r) for d in spec["datasets"] for s in spec["partition_seeds"]
                 for f in spec["audit_expected_fractions"] for r in range(spec["masks_per_partial_fraction"])]
        runner = recorded_task
    else:
        spec = PROTOCOL["simulation"]
        tasks = [(g,f,r) for g in spec["regimes"] for f in spec["audit_expected_fractions"]
                 for r in range(spec["independent_cohorts_per_cell"])]
        runner = simulation_task
    if args.limit:
        tasks = tasks[:args.limit]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(runner, t): t for t in tasks}
        for index, future in enumerate(as_completed(futures), 1):
            future.result()
            if index % 5 == 0 or index == len(tasks):
                print(f"{args.stage}: {index}/{len(tasks)} complete; {time.perf_counter()-started:.1f}s", flush=True)
    collect(args.stage+"_runs", args.stage+"_results.csv")


if __name__ == "__main__":
    main()
