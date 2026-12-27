"""Additional portfolio comparisons and held-out policy transfer.

Run from the revision package with its declared Python environment:
    python research/extension_portfolio_analysis.py static
    python research/extension_portfolio_analysis.py transfer --workers 2
    python research/extension_portfolio_analysis.py report

The protocol is fixed in results/extensions/portfolio/protocol.json. All primary
inputs and the shared certificate implementation are read only. New outputs
remain inside the portfolio extension directory, apart from its manuscript
fragment. The coalition game and output-permutation contrasts are deliberately
different estimands from all-policy necessity.
"""
from __future__ import annotations

import os
for _thread_variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                         "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import inspect
import itertools
import json
import math
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import roc_auc_score

from policy_audit import PolicyAudit, census_extrema, removal_weights, simplex_qp


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extensions/portfolio"
PROTOCOL_PATH = OUT / "protocol.json"
DATASET_NAMES = {"online_shoppers": "Online Shoppers", "iranian_churn": "Iranian Churn"}
VIEW_NAMES = {
    "product_browsing": "Product browsing", "support_navigation": "Support navigation",
    "page_exit_metrics": "Page exits", "session_context": "Session context",
    "usage_activity": "Usage activity", "service_issues": "Service issues",
    "account_context": "Account context", "frozen_fusion": "Frozen fusion",
    "unmixed_fusion": "Unmixed fusion", "training_prior": "Training prior",
}
TOL = 1e-8


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def vector(value):
    return json.dumps(clean(value), separators=(",", ":"))


def read_protocol():
    protocol = json.loads(PROTOCOL_PATH.read_text())
    for relative, expected in protocol["core_sha256"].items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError(f"Shared implementation changed: {relative}")
    return protocol


def read_csv(path):
    frame = pd.read_csv(path)
    for col in frame.columns:
        if frame[col].dtype == object:
            distinct = set(frame[col].dropna().astype(str).str.lower())
            if distinct and distinct <= {"true", "false"}:
                frame[col] = frame[col].astype(str).str.lower().map({"true": True, "false": False})
    return frame


def cohort_path(dataset, seed):
    return ROOT / "data/new_benchmarks" / dataset / "processed" / f"split_{seed}"


def load_cohort(dataset, seed):
    folder = cohort_path(dataset, seed)
    with np.load(folder / "evaluation.npz", allow_pickle=False) as archive:
        result = {k: archive[k].copy() for k in archive.files}
    metadata = json.loads((folder / "metadata.json").read_text())
    with np.load(folder / "predictions.npz", allow_pickle=False) as archive:
        train_prior = float(archive["y"][archive["train_indices"]].mean())
        raw_weights = archive["weights_raw"].copy()
    if not np.allclose(raw_weights, metadata["fusion"]["raw_simplex_weights"], atol=1e-14):
        raise RuntimeError("Stored raw fusion weights disagree with preparation metadata")
    if not np.allclose(result["weights"], metadata["fusion"]["frozen_weights"], atol=1e-14):
        raise RuntimeError("Stored frozen fusion weights disagree with preparation metadata")
    if abs(train_prior - metadata["role_positive_proportions"]["train"]) > 1e-14:
        raise RuntimeError("Training prior does not agree with the original training role")
    if not np.allclose(result["weights"], .8 * raw_weights + .2 / len(raw_weights), atol=1e-14):
        raise RuntimeError("Stored uniform-mixture construction is inconsistent")
    result.update(dataset=dataset, seed=int(seed), train_prior=train_prior,
                  raw_weights=raw_weights, metadata=metadata)
    return result


def input_inventory(protocol):
    paths = [PROTOCOL_PATH, ROOT / "results/recorded_results.csv",
             ROOT / "results/census_policy_ranges.csv"]
    paths += [ROOT / x for x in protocol["core_sha256"]]
    for dataset in protocol["datasets"]:
        for seed in protocol["partition_seeds"]:
            folder = cohort_path(dataset, seed)
            paths.extend(folder / name for name in ("metadata.json", "evaluation.npz", "predictions.npz"))
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def ensure_unchanged(inventory):
    for relative, expected in inventory.items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError(f"Input changed during extension computation: {relative}")


def risk(probability, outcome):
    return float(np.mean((np.asarray(probability) - np.asarray(outcome)) ** 2))


def metrics(probability, outcome):
    p, y = np.asarray(probability), np.asarray(outcome)
    score = risk(p, y)
    return {"half_brier": score, "vector_brier": 2 * score,
            "accuracy": float(np.mean(np.argmax(np.column_stack((1-p, p)), axis=1) == y)),
            "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan}


def exact_coalitions(p, y, w, prior):
    m = len(w)
    empty_risk = risk(np.full(len(y), prior), y)
    risks, values, rows = {}, {}, []
    for mask in range(1 << m):
        members = [j for j in range(m) if mask & (1 << j)]
        prediction = (p[:, members] @ (w[members] / w[members].sum())
                      if members else np.full(len(y), prior))
        risks[mask] = risk(prediction, y)
        values[mask] = empty_risk - risks[mask]
        rows.append({"coalition_mask": mask, "members": vector(members),
                     "coalition_size": len(members), "risk": risks[mask],
                     "value": values[mask], "empty_training_prior": prior})
    phi = np.zeros(m)
    for j in range(m):
        for mask in range(1 << m):
            if mask & (1 << j):
                continue
            size = mask.bit_count()
            factor = math.factorial(size) * math.factorial(m - size - 1) / math.factorial(m)
            phi[j] += factor * (values[mask | (1 << j)] - values[mask])
    if abs(phi.sum() - values[(1 << m) - 1]) > 1e-10:
        raise RuntimeError("Exact coalition Shapley efficiency identity failed")
    return rows, phi


def tau_aggregates(frame, keys):
    records = []
    for key, part in frame.groupby(keys, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key), source_evaluations=len(part))
        for state in ("necessity", "replacement", "unresolved"):
            row[state + "_n"] = int(part[state].sum())
            row[state + "_share"] = float(part[state].mean())
        records.append(row)
    return pd.DataFrame(records)


def static_analysis():
    protocol = read_protocol()
    inventory = input_inventory(protocol)
    baseline, weights, coalition, attribution, permutation, domains = [], [], [], [], [], []
    cached = {}
    primary_census = read_csv(ROOT / "results/census_policy_ranges.csv")
    full_census = primary_census[primary_census.breadth == 1]
    for dataset in protocol["datasets"]:
        for seed in protocol["partition_seeds"]:
            data = load_cohort(dataset, seed)
            cached[(dataset, seed)] = data
            p, y, w = data["predictions"][:, :, 1], data["y"], data["weights"]
            names, m = data["source_names"].tolist(), len(w)
            base = {"dataset": dataset, "seed": seed, "n": len(y)}
            candidates = {name: p[:, j] for j, name in enumerate(names)}
            candidates.update(frozen_fusion=p @ w, unmixed_fusion=p @ data["raw_weights"],
                              training_prior=np.full(len(y), data["train_prior"]))
            for name, prediction in candidates.items():
                baseline.append(dict(base, model=name, **metrics(prediction, y)))
            for j, name in enumerate(names):
                weights.append(dict(base, source=j, source_name=name,
                                    unmixed_weight=data["raw_weights"][j], frozen_weight=w[j],
                                    training_prior=data["train_prior"],
                                    validation_raw_risk=data["metadata"]["fusion"]["validation_brier_raw"],
                                    validation_frozen_risk=data["metadata"]["fusion"]["validation_brier_frozen"]))
            games, phi = exact_coalitions(p, y, w, data["train_prior"])
            coalition += [dict(base, **g) for g in games]
            r0 = risk(p @ w, y)
            for j, name in enumerate(names):
                observed = census_extrema(data["predictions"], y, w, j)
                original = full_census[(full_census.dataset == dataset) & (full_census.seed == seed)
                                       & (full_census.source == j)].iloc[0]
                if abs(observed["minimum"] - original.minimum) > 1e-8:
                    raise RuntimeError("Census replay disagrees with primary result")
                survivors = np.delete(np.arange(m), j)
                x = p[:, survivors]
                q = simplex_qp(x.T @ x / len(y), -2 * x.T @ y / len(y), float(np.mean(y.astype(float)**2)),
                               start=w[survivors] / w[survivors].sum())
                unrestricted = np.zeros(m)
                unrestricted[survivors] = q["weights"]
                unrestricted_risk = risk(p @ unrestricted, y)
                if abs(unrestricted_risk - q["value"]) > 1e-10:
                    raise RuntimeError("Unrestricted QP risk evaluation disagrees")
                if unrestricted_risk - r0 > observed["minimum"] + max(1e-8, q["gap"]):
                    raise RuntimeError("Enlarging the removal domain increased the optimum")
                restricted_weights = removal_weights(w, j, observed["minimising_policy"])
                domains.append(dict(base, source=j, source_name=name, incumbent_risk=r0,
                                    incumbent_weights=vector(w),
                                    restricted_minimum=observed["minimum"], restricted_lower=observed["minimum_lower"],
                                    restricted_maximum=observed["maximum"], restricted_gap=observed["minimum_gap"],
                                    restricted_policy=vector(observed["minimising_policy"]),
                                    restricted_weights=vector(restricted_weights),
                                    unrestricted_minimum=unrestricted_risk-r0,
                                    unrestricted_lower=q["lower"]-r0, unrestricted_gap=q["gap"],
                                    unrestricted_weights=vector(unrestricted),
                                    enlargement_improvement=observed["minimum"]-(unrestricted_risk-r0),
                                    new_improving_removal=bool(observed["minimum_lower"] > TOL and unrestricted_risk-r0 < -TOL)))
                changes = []
                for permutation_seed in protocol["permutation"]["seeds"]:
                    order = np.random.default_rng(permutation_seed).permutation(len(y))
                    altered = p @ w + w[j] * (p[order, j] - p[:, j])
                    contrast = risk(altered, y) - r0
                    changes.append(contrast)
                    permutation.append(dict(base, source=j, source_name=name,
                                            permutation_seed=permutation_seed, risk_contrast=contrast))
                pi_mean = float(np.mean(changes))
                attribution.append(dict(base, source=j, source_name=name, incumbent_risk=r0,
                                        coalition_shapley=phi[j], permutation_mean=pi_mean,
                                        permutation_sd=float(np.std(changes, ddof=1)),
                                        permutation_min=float(min(changes)), permutation_max=float(max(changes)),
                                        constrained_minimum=observed["minimum"],
                                        positive_shapley=bool(phi[j] > TOL),
                                        positive_permutation=bool(pi_mean > TOL),
                                        improving_removal=bool(observed["minimum"] < -TOL),
                                        positive_shapley_with_improving_removal=bool(phi[j] > TOL and observed["minimum"] < -TOL),
                                        positive_permutation_with_improving_removal=bool(pi_mean > TOL and observed["minimum"] < -TOL)))
    frames = {"baseline_metrics": pd.DataFrame(baseline), "fusion_weights": pd.DataFrame(weights),
              "coalition_values": pd.DataFrame(coalition), "attribution_comparisons": pd.DataFrame(attribution),
              "permutation_replicates": pd.DataFrame(permutation), "policy_domain_comparison": pd.DataFrame(domains)}
    domain_lookup = {(r["dataset"], r["seed"], r["source"]): r for r in domains}
    primary = read_csv(ROOT / "results/recorded_results.csv")
    special = primary[((primary.menu_positive | primary.vertex_positive) & (primary.census_minimum < -TOL))
                      | primary.certified_policy_dependence].copy()
    rows = []
    for _, row in special.sort_values(["dataset", "seed", "source", "fraction", "repetition"]).iterrows():
        dataset, seed, j = row.dataset, int(row.seed), int(row.source)
        data = cached[(dataset, seed)]
        filename = f"{dataset}_{seed}_{int(round(row.fraction * 100)):02d}_{int(row.repetition):02d}.json"
        path = ROOT / "results/recorded_runs" / filename
        inventory[str(path.relative_to(ROOT))] = sha(path)
        saved = json.loads(path.read_text())
        detail = saved["details"][j]
        mask = np.asarray(saved["audit"]["mask"], dtype=bool)
        probabilities = np.asarray(saved["audit"]["probabilities"], dtype=float)
        observed = np.full((len(mask), 2), np.nan)
        observed[mask] = np.eye(2)[data["y"][mask]]
        replay = PolicyAudit(data["predictions"], data["weights"], observed, mask, probabilities)
        if not (np.allclose(replay.box.lower, saved["audit"]["lower"], atol=1e-12, rtol=0)
                and np.allclose(replay.box.upper, saved["audit"]["upper"], atol=1e-12, rtol=0)):
            raise RuntimeError("Diagnostic audit replay changed its moment bounds")
        vertex_results = [replay.source(j).point(r) for r in np.eye(len(data["weights"])-1)]
        vertex_lowers = [r["lower"] for r in vertex_results]
        if bool(min(vertex_lowers) > TOL) != bool(row.vertex_positive):
            raise RuntimeError("Diagnostic vertex classification did not reproduce")
        domain = domain_lookup[(dataset, seed, j)]
        replacement_weights = removal_weights(data["weights"], j, detail["replacement"]["policy"])
        rows.append(dict(row.to_dict(), case_id=f"E{len(rows)+1}", source_name=data["source_names"][j],
                         incumbent_weights=vector(data["weights"]),
                         replacement_policy=vector(detail["replacement"]["policy"]),
                         replacement_weights=vector(replacement_weights),
                         vertex_lowers=vector(vertex_lowers),
                         vertex_uppers=vector([r["upper"] for r in vertex_results]),
                         minimum_vertex_lower=min(vertex_lowers),
                         fixed_proportional_policy=vector(detail["fixed"]["proportional"]["policy"]),
                         fixed_uniform_policy=vector(detail["fixed"]["uniform"]["policy"]),
                         census_minimising_policy=domain["restricted_policy"],
                         census_minimising_weights=domain["restricted_weights"],
                         incumbent_risk=domain["incumbent_risk"],
                         menu_positive_improving=bool(row.menu_positive and row.census_minimum < -TOL),
                         vertex_positive_improving=bool(row.vertex_positive and row.census_minimum < -TOL)))
    frames["case_diagnostics"] = pd.DataFrame(rows)
    partial_rows, census_rows = [], []
    for tau in protocol["tolerance_sensitivity"]["absolute_tau_grid"]:
        for _, row in primary.iterrows():
            valid = not bool(row.invalid_evidence)
            necessity = valid and row.lower_all_policy > tau + TOL
            replacement = valid and row.replacement_upper < tau - TOL
            if necessity and replacement:
                raise RuntimeError("Contradictory retained threshold certificates")
            r0 = domain_lookup[(row.dataset, int(row.seed), int(row.source))]["incumbent_risk"]
            partial_rows.append(dict(dataset=row.dataset, seed=int(row.seed), source=int(row.source),
                                     fraction=float(row.fraction), repetition=int(row.repetition), tau=tau,
                                     necessity=necessity, replacement=replacement,
                                     unresolved=not (necessity or replacement),
                                     retained_lower=row.lower_all_policy, retained_upper=row.replacement_upper,
                                     retrospective_tau_over_r0=tau/r0,
                                     primary_lower_stop=row.lower_status))
        for row in domains:
            necessity = row["restricted_lower"] > tau + TOL
            replacement = row["restricted_minimum"] < tau - TOL
            census_rows.append(dict(dataset=row["dataset"], seed=row["seed"], source=row["source"], tau=tau,
                                    necessity=necessity, replacement=replacement,
                                    unresolved=not (necessity or replacement),
                                    threshold_dependent=bool(replacement and row["restricted_maximum"] > tau+TOL),
                                    retrospective_tau_over_r0=tau/row["incumbent_risk"]))
    frames["tau_partial_rows"] = pd.DataFrame(partial_rows)
    frames["tau_census_rows"] = pd.DataFrame(census_rows)
    frames["tau_partial_by_dataset_fraction"] = tau_aggregates(frames["tau_partial_rows"], ["dataset", "fraction", "tau"])
    frames["tau_partial_by_fraction"] = tau_aggregates(frames["tau_partial_rows"], ["fraction", "tau"])
    frames["tau_partial_overall"] = tau_aggregates(frames["tau_partial_rows"], ["tau"])
    frames["tau_census_by_dataset"] = tau_aggregates(frames["tau_census_rows"], ["dataset", "tau"])
    frames["tau_census_overall"] = tau_aggregates(frames["tau_census_rows"], ["tau"])
    zero = frames["tau_partial_overall"].query("tau == 0").iloc[0]
    if [int(zero.necessity_n), int(zero.replacement_n), int(zero.unresolved_n)] != [222, 63, 415]:
        raise RuntimeError("Zero-threshold replay does not reproduce the primary classifications")
    ensure_unchanged(inventory)
    for name, frame in frames.items():
        frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.17g")
    write_json(OUT / "static_run.json", {"complete": True, "protocol_sha256": sha(PROTOCOL_PATH),
               "source_sha256": sha(__file__), "input_sha256": inventory,
               "rows": {k: len(v) for k, v in frames.items()},
               "software": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                            "pandas": pd.__version__, "scikit_learn": sklearn.__version__}})
    print(json.dumps({"static_complete": True, "rows": {k: len(v) for k, v in frames.items()}}), flush=True)


def audit_probabilities(predictions, fraction):
    center = predictions.mean(axis=1)
    disagreement = np.mean(np.sum((predictions-center[:, None, :])**2, axis=-1), axis=1)
    order = np.argsort(disagreement, kind="stable")
    percentile = np.empty(len(order))
    percentile[order] = (np.arange(len(order)) + .5) / len(order)
    scores = .5 + percentile
    low, high = 0., 100.
    for _ in range(80):
        middle = (low+high)/2
        if np.minimum(.98, middle*scores).mean() < fraction:
            low = middle
        else:
            high = middle
    return np.minimum(.98, (low+high)/2*scores)


def transfer_assignment(dataset, groups):
    assignment = {int(group): hashlib.sha256(
        f"CRAFT-portfolio-transfer-v1|{dataset}|{int(group)}".encode()).digest()[0] < 128
        for group in np.unique(groups)}
    return np.array([assignment[int(g)] for g in groups], dtype=bool)


def learn_on_a(predictions_a, weights, observed_a, mask_a, probabilities_a, alpha):
    """The learner has neither hidden A outcomes nor any B outcome argument."""
    audit = PolicyAudit(predictions_a, weights, observed_a, mask_a, probabilities_a, alpha=alpha)
    policies = []
    for j in range(len(weights)):
        source = audit.source(j)
        result = source.replacement()
        policies.append(dict(result, invalid_evidence=bool(source.invalid_evidence)))
    return policies, audit


def transfer_fingerprint(dataset, seed, protocol):
    source = "\n".join(inspect.getsource(f) for f in
                       (load_cohort, audit_probabilities, transfer_assignment, learn_on_a, transfer_task))
    return {"transfer_functions_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "protocol_sha256": sha(PROTOCOL_PATH), "core_sha256": protocol["core_sha256"],
            "evaluation_sha256": sha(cohort_path(dataset, seed)/"evaluation.npz")}


def transfer_task(task):
    dataset, seed, fraction, repetition = task
    protocol = read_protocol()
    fingerprint = transfer_fingerprint(dataset, seed, protocol)
    path = OUT / "transfer_runs" / f"{dataset}_{seed}_{round(fraction*100):02d}_{repetition:02d}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["fingerprint"] != fingerprint:
            raise RuntimeError(f"Cached transfer run has different inputs or computation: {path}")
        return saved
    started = time.perf_counter()
    data = load_cohort(dataset, seed)
    p, y, w, groups = data["predictions"], data["y"], data["weights"], data["predictor_group_id"]
    in_a = transfer_assignment(dataset, groups)
    if set(groups[in_a]) & set(groups[~in_a]):
        raise RuntimeError("Predictor group crosses A/B boundary")
    pa, pb, ya, yb = p[in_a], p[~in_a], y[in_a], y[~in_a]
    dataset_index = protocol["datasets"].index(dataset)
    mask_seed = 8600000 + dataset_index*100000 + (seed-27101)*1000 + round(100*fraction)*10 + repetition
    probabilities = audit_probabilities(pa, fraction)
    mask = np.random.default_rng(mask_seed).random(len(pa)) < probabilities
    observed = np.full((len(pa), 2), np.nan)
    observed[mask] = np.eye(2)[ya[mask]]
    policies, audit = learn_on_a(pa, w, observed, mask, probabilities, .05)
    # Complete A and B references are assessed only after every policy has been learned.
    theta = audit.audit.moments(np.eye(2)[ya])
    covered = bool(np.all(theta >= audit.box.lower-1e-12) and np.all(theta <= audit.box.upper+1e-12))
    r0a, r0b = risk(pa[:, :, 1] @ w, ya), risk(pb[:, :, 1] @ w, yb)
    rows = []
    for j, result in enumerate(policies):
        after = removal_weights(w, j, result["policy"])
        contrast_a = risk(pa[:, :, 1] @ after, ya)-r0a
        contrast_b = risk(pb[:, :, 1] @ after, yb)-r0b
        certified = bool(not result["invalid_evidence"] and result["upper"] < -TOL)
        rows.append(dict(dataset=dataset, seed=seed, fraction=fraction, repetition=repetition,
                         source=j, source_name=str(data["source_names"][j]), mask_seed=mask_seed,
                         n_a=len(pa), n_b=len(pb), groups_a=len(np.unique(groups[in_a])),
                         groups_b=len(np.unique(groups[~in_a])), n_verified_a=int(mask.sum()),
                         probability_min=float(probabilities.min()), probability_max=float(probabilities.max()),
                         probability_mean=float(probabilities.mean()), reference_event_a_covered=covered,
                         incumbent_risk_a=r0a, incumbent_risk_b=r0b,
                         candidate_lower_a=result["lower"], candidate_upper_a=result["upper"],
                         actual_contrast_a=contrast_a, actual_contrast_b=contrast_b,
                         certified_on_a=certified, false_certificate_on_a=bool(certified and contrast_a > TOL),
                         b_improves=bool(contrast_b < -TOL), b_increases=bool(contrast_b > TOL),
                         b_near_zero=bool(abs(contrast_b) <= TOL), invalid_evidence=result["invalid_evidence"],
                         incumbent_weights=vector(w), redistribution_policy=vector(result["policy"]),
                         replacement_weights=vector(after), solver_status=result["optimizer_status"],
                         seconds_replacement=result["seconds"]))
    saved = {"fingerprint": fingerprint, "rows": rows, "seconds": time.perf_counter()-started,
             "audit": {"a_original_row_ids": data["original_row_id"][in_a],
                       "b_original_row_ids": data["original_row_id"][~in_a],
                       "mask_a": mask, "probabilities_a": probabilities,
                       "moment_lower_a": audit.box.lower, "moment_upper_a": audit.box.upper}}
    write_json(path, saved)
    return clean(saved)


def transfer_analysis(workers):
    protocol = read_protocol()
    tasks = list(itertools.product(protocol["datasets"], protocol["partition_seeds"],
                                   protocol["transfer"]["fractions"], range(3)))
    rows = []
    started = time.perf_counter()
    if workers == 1:
        for index, task in enumerate(tasks, 1):
            rows.extend(transfer_task(task)["rows"])
            if index % 10 == 0:
                print(f"Transfer audits completed: {index}/{len(tasks)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(transfer_task, task): task for task in tasks}
            for index, future in enumerate(as_completed(futures), 1):
                rows.extend(future.result()["rows"])
                if index % 10 == 0:
                    print(f"Transfer audits completed: {index}/{len(tasks)}", flush=True)
    frame = pd.DataFrame(rows).sort_values(["dataset", "seed", "fraction", "repetition", "source"])
    if len(frame) != 315 or frame.duplicated(["dataset", "seed", "fraction", "repetition", "source"]).any():
        raise RuntimeError("Held-out transfer output is incomplete or duplicated")
    frame.to_csv(OUT / "transfer_source_results.csv", index=False, float_format="%.17g")
    write_json(OUT / "transfer_run.json", {"complete": True, "audits": len(tasks), "source_rows": len(frame),
               "protocol_sha256": sha(PROTOCOL_PATH), "source_sha256": sha(__file__),
               "seconds_total": time.perf_counter()-started})
    print(json.dumps({"transfer_complete": True, "audits": len(tasks), "source_rows": len(frame)}), flush=True)


def tex(value):
    return str(value).replace("_", r"\_").replace("%", r"\%")


def number(value, digits=4):
    return f"{float(value):.{digits}f}"


def scientific(value):
    return f"{float(value):.3g}"


def compact_vector(value):
    x = json.loads(value) if isinstance(value, str) else value
    return "(" + ", ".join(f"{a:.4f}" for a in x) + ")"


def write_table(name, caption, label, headers, rows, align):
    folder = OUT / "tables"
    folder.mkdir(exist_ok=True)
    lines = [r"\begin{table}[t]", r"\centering", r"\fontsize{10}{12}\selectfont",
             r"\setlength{\tabcolsep}{3pt}", r"\caption{"+caption+"}", r"\label{"+label+"}",
             r"\begin{tabularx}{\textwidth}{"+align+"}", r"\toprule", " & ".join(headers)+r" \\", r"\midrule"]
    lines += [" & ".join(str(v) for v in row)+r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""]
    (folder / (name+".tex")).write_text("\n".join(lines))


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=15))


def save_fig(fig, name):
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / (name+".pdf"), bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(folder / (name+".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def create_report():
    protocol = read_protocol()
    static = json.loads((OUT / "static_run.json").read_text())
    ensure_unchanged(static["input_sha256"])
    baseline = read_csv(OUT / "baseline_metrics.csv")
    weights = read_csv(OUT / "fusion_weights.csv")
    attribution = read_csv(OUT / "attribution_comparisons.csv")
    domains = read_csv(OUT / "policy_domain_comparison.csv")
    cases = read_csv(OUT / "case_diagnostics.csv")
    partial = read_csv(OUT / "tau_partial_by_fraction.csv")
    census = read_csv(OUT / "tau_census_overall.csv")
    transfer = read_csv(OUT / "transfer_source_results.csv")
    if len(transfer) != 315:
        raise RuntimeError("Report requires the complete transfer panel")
    bsum = baseline.groupby(["dataset", "model"], sort=True).agg(
        partitions=("seed", "nunique"), half_brier_mean=("half_brier", "mean"),
        half_brier_min=("half_brier", "min"), half_brier_max=("half_brier", "max"),
        accuracy_mean=("accuracy", "mean"), auc_mean=("auc", "mean")).reset_index()
    asum, dsum, tsum = [], [], []
    for dataset in protocol["datasets"] + ["all"]:
        a = attribution if dataset == "all" else attribution[attribution.dataset == dataset]
        d = domains if dataset == "all" else domains[domains.dataset == dataset]
        asum.append(dict(dataset=dataset, cases=len(a), positive_shapley=int(a.positive_shapley.sum()),
                         positive_permutation=int(a.positive_permutation.sum()),
                         improving_removal=int(a.improving_removal.sum()),
                         positive_shapley_with_improving_removal=int(a.positive_shapley_with_improving_removal.sum()),
                         positive_permutation_with_improving_removal=int(a.positive_permutation_with_improving_removal.sum())))
        dsum.append(dict(dataset=dataset, cases=len(d),
                         restricted_all_positive=int((d.restricted_lower > TOL).sum()),
                         unrestricted_all_positive=int((d.unrestricted_lower > TOL).sum()),
                         restricted_improving=int((d.restricted_minimum < -TOL).sum()),
                         unrestricted_improving=int((d.unrestricted_minimum < -TOL).sum()),
                         new_improving_removal=int(d.new_improving_removal.sum()),
                         nonnegligible_enlargement_improvement=int((d.enlargement_improvement > TOL).sum()),
                         median_enlargement_improvement=float(d.enlargement_improvement.median()),
                         max_enlargement_improvement=float(d.enlargement_improvement.max()),
                         maximum_unrestricted_qp_gap=float(d.unrestricted_gap.max())))
        for fraction in protocol["transfer"]["fractions"] + ["all"]:
            t = transfer if dataset == "all" else transfer[transfer.dataset == dataset]
            if fraction != "all":
                t = t[t.fraction == fraction]
            selected = t[t.certified_on_a]
            cohorts = t.drop_duplicates(["dataset", "seed", "fraction", "repetition"])
            tsum.append(dict(dataset=dataset, fraction=fraction, source_evaluations=len(t),
                             audits=len(cohorts), event_covered_a=int(cohorts.reference_event_a_covered.sum()),
                             certified_on_a=len(selected), false_certificate_on_a=int(t.false_certificate_on_a.sum()),
                             b_improves=int(selected.b_improves.sum()), b_increases=int(selected.b_increases.sum()),
                             b_near_zero=int(selected.b_near_zero.sum()),
                             median_b_contrast=float(selected.actual_contrast_b.median()) if len(selected) else None,
                             maximum_b_contrast=float(selected.actual_contrast_b.max()) if len(selected) else None,
                             minimum_b_contrast=float(selected.actual_contrast_b.min()) if len(selected) else None))
    asum, dsum, tsum = pd.DataFrame(asum), pd.DataFrame(dsum), pd.DataFrame(tsum)
    for name, frame in [("baseline_summary", bsum), ("attribution_summary", asum),
                        ("domain_summary", dsum), ("transfer_summary", tsum)]:
        frame.to_csv(OUT / (name+".csv"), index=False, float_format="%.17g")
    rows = []
    for _, row in bsum.iterrows():
        rows.append([DATASET_NAMES[row.dataset], VIEW_NAMES[row.model], number(row.half_brier_mean),
                     f"[{row.half_brier_min:.4f}, {row.half_brier_max:.4f}]",
                     number(row.accuracy_mean), number(row.auc_mean)])
    write_table("baseline_metrics", "Baseline evaluation metrics. Means and half-Brier ranges describe the five overlapping partitions; they are not population confidence intervals. The unmixed fusion uses the validation optimum before uniform shrinkage.",
                "tab:extension_baselines", ["Archive", "Predictor", "Half-Brier", "Range", "Accuracy", "AUC"], rows, "lXrrrr")
    rows = []
    for (dataset, seed), part in weights.groupby(["dataset", "seed"], sort=True):
        part = part.sort_values("source")
        rows.append([DATASET_NAMES[dataset], seed, compact_vector(part.unmixed_weight.tolist()),
                     compact_vector(part.frozen_weight.tolist())])
    write_table("fusion_weights", "Validation-optimal and frozen mixture weights for every partition. Coordinates follow the information-view order in the data specification. Frozen weights equal 0.8 times the unmixed weights plus 0.2 times the uniform vector.",
                "tab:extension_weights", ["Archive", "Seed", r"$\widehat w$", r"$\overline w$"], rows, "llXX")
    rows = [[DATASET_NAMES.get(r.dataset,"Combined"), int(r.cases), int(r.positive_shapley),
             int(r.positive_shapley_with_improving_removal), int(r.positive_permutation),
             int(r.positive_permutation_with_improving_removal)] for _,r in asum.iterrows()]
    write_table("attribution_comparisons", "Positive attribution scores accompanied by an improving constrained removal. The source-coalition Shapley game and source-output permutation contrast have different estimands from all-policy necessity; the accompanying improvements do not make those attribution scores incorrect.",
                "tab:extension_attributions", ["Archive", "Cases", r"\shortstack{Positive\\Shapley}", r"\shortstack{With improving\\removal}",
                r"\shortstack{Positive\\permutation}", r"\shortstack{With improving\\removal}"], rows, "Xrrrrr")
    rows = [[DATASET_NAMES.get(r.dataset,"Combined"), int(r.cases), int(r.restricted_improving),
             int(r.unrestricted_improving), int(r.new_improving_removal), scientific(r.max_enlargement_improvement)]
            for _,r in dsum.iterrows()]
    write_table("policy_domains", "Complete-reference comparison of removed-mass redistribution with unrestricted optimization of survivor weights. The latter is a hindsight comparator over a larger policy domain. Newly improving cases had a positive restricted minimum.",
                "tab:extension_domains", ["Archive", "Cases", r"\shortstack{Restricted\\improving}", r"\shortstack{Unrestricted\\improving}", r"\shortstack{Newly\\improving}", r"\shortstack{Largest further\\risk reduction}"], rows, "Xrrrrr")
    rows = []
    for _, r in cases.iterrows():
        flags = ",".join(x for x,b in [("M",r.menu_positive_improving),("V",r.vertex_positive_improving),
                                      ("O",r.certified_policy_dependence)] if b)
        audit = f"{VIEW_NAMES[r.source_name]}; {r.fraction:.2f}/{int(r.repetition)} ({flags})"
        rows.append([r.case_id, audit, scientific(r.fixed_proportional_lower),
                     scientific(r.fixed_uniform_lower), scientific(r.minimum_vertex_lower),
                     scientific(r.lower_all_policy), scientific(r.replacement_upper),
                     scientific(r.census_minimum)])
    write_table("case_diagnostics", "Recorded diagnostic rows, all from Iranian Churn partition 27101. Each audit is identified by its expected fraction and mask index. M denotes two positive fixed-rule lower bounds with an improving complete-reference removal; V denotes positive vertex lower bounds with such a removal; O denotes certified opposite policy signs. Proportional and uniform columns are fixed-policy lower bounds, the vertex column is the smallest vertex lower bound, and the final columns are the global lower, candidate upper and complete-reference minimum. Full-precision values accompany the table as data.",
                "tab:extension_cases", ["ID", "Source; audit", r"\shortstack{Prop.\\lower}",
                r"\shortstack{Unif.\\lower}", r"\shortstack{Vertex\\lower}", r"$\underline L$",
                r"$\overline u$", r"$\min_r B$"], rows, "lXrrrrrr")
    rows = [[r.case_id, compact_vector(r.incumbent_weights), compact_vector(r.replacement_weights),
             compact_vector(r.census_minimising_weights)] for _,r in cases.iterrows()]
    write_table("case_weights", "Weight vectors for the diagnostic rows in Table~\\ref{tab:extension_cases}. Coordinates are usage activity, service issues and account context. A partial-audit candidate is not certified merely by appearing here; its upper bound determines its status. The census optimum uses complete references.",
                "tab:extension_case_weights", ["ID", "Incumbent", "Partial-audit candidate", "Census optimum"], rows, "lXXX")
    rows=[]
    for _,r in tsum[(tsum.dataset=="all") & (tsum.fraction!="all")].iterrows():
        rows.append([f"{r.fraction:.2f}",int(r.source_evaluations),int(r.certified_on_a),int(r.b_improves),
                     int(r.b_increases),int(r.b_near_zero), scientific(r.median_b_contrast) if pd.notna(r.median_b_contrast) else "--"])
    write_table("heldout_transfer", "Unchanged A-derived replacement policies evaluated on group-disjoint B records. B columns concern only policies certified on A. Counts are descriptive across overlapping original partitions and repeated audits; a positive B contrast is not a failure of the A-cohort certificate.",
                "tab:extension_transfer", ["Fraction", "Cases", r"\shortstack{Certified\\on A}", r"\shortstack{B risk\\decreases}", r"\shortstack{B risk\\increases}", r"\shortstack{B near\\zero}", r"\shortstack{Median B\\contrast}"], rows, "lrrrrrX")
    plt.rcParams.update({"font.size":11,"axes.titlesize":12,"axes.labelsize":11,
                         "xtick.labelsize":10,"ytick.labelsize":10,"legend.fontsize":10,
                         "pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,1,figsize=(6.15,7.0))
    colors=["#0072B2","#D55E00","#009E73","#AA4499"]
    for ax,state,title in zip(axes,["necessity","replacement"],["All-policy contrast exceeds tolerance","Certified candidate meets tolerance"]):
        for color,(fraction,part) in zip(colors,partial.groupby("fraction")):
            ax.plot(part.tau,part[state+"_share"],marker="o",color=color,label=f"Audit fraction {fraction:.2f}")
        ax.plot(census.tau,census[state+"_share"],color="black",linestyle="--",label="Complete references")
        ax.set(xscale="symlog",xlabel=r"Absolute tolerance $\tau$",ylabel="Descriptive share",title=title,ylim=(-.03,1.03))
        ax.set_xscale("symlog",linthresh=.0001)
        ax.grid(alpha=.18)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc="lower center",frameon=False,bbox_to_anchor=(.5,0))
    fig.tight_layout(rect=(0,.14,1,1))
    save_fig(fig,"tau_sensitivity")
    fig,axes=plt.subplots(2,1,figsize=(6.15,7.0))
    for ax,column,title in zip(axes,["coalition_shapley","permutation_mean"],["Source-coalition Shapley","Source-output permutation"]):
        for color,dataset in zip(["#0072B2","#D55E00"],protocol["datasets"]):
            part=attribution[attribution.dataset==dataset]
            ax.scatter(part[column],part.constrained_minimum,s=38,color=color,label=DATASET_NAMES[dataset],alpha=.85)
        ax.axhline(0,color=".35",lw=.8);ax.axvline(0,color=".35",lw=.8)
        ax.set(xlabel="Attribution contrast",ylabel="Minimum constrained removal contrast",title=title)
        ax.ticklabel_format(axis="both",style="sci",scilimits=(-3,3));ax.grid(alpha=.16)
    axes[0].legend(frameon=False)
    fig.tight_layout();save_fig(fig,"attribution_and_removal")
    fig,ax=plt.subplots(figsize=(6.15,4.8))
    for color,dataset in zip(["#0072B2","#D55E00"],protocol["datasets"]):
        part=domains[domains.dataset==dataset]
        ax.scatter(part.restricted_minimum,part.unrestricted_minimum,s=42,color=color,label=DATASET_NAMES[dataset])
    limits=[min(domains.restricted_minimum.min(),domains.unrestricted_minimum.min()),max(domains.restricted_minimum.max(),domains.unrestricted_minimum.max())]
    ax.plot(limits,limits,color=".5",linestyle="--",label="Equal minima")
    ax.axhline(0,color=".35",lw=.8);ax.axvline(0,color=".35",lw=.8)
    ax.set(xlabel="Constrained minimum contrast",ylabel="Unrestricted minimum contrast")
    ax.legend(frameon=False);ax.grid(alpha=.16);fig.tight_layout();save_fig(fig,"policy_domain_enlargement")
    fig,axes=plt.subplots(2,1,figsize=(6.15,7.0))
    for ax,dataset in zip(axes,protocol["datasets"]):
        part=transfer[transfer.dataset==dataset]
        selected=part[part.certified_on_a]
        remaining=part[~part.certified_on_a]
        ax.scatter(remaining.candidate_upper_a,remaining.actual_contrast_b,s=18,color=".75",label="Not certified on A",alpha=.5)
        ax.scatter(selected.candidate_upper_a,selected.actual_contrast_b,s=40,color="#0072B2",label="Certified on A",alpha=.85)
        ax.axhline(0,color=".35",lw=.8);ax.axvline(0,color=".35",lw=.8)
        ax.set(title=DATASET_NAMES[dataset],xlabel="Candidate upper certificate on A",ylabel="Unchanged-policy contrast on B")
        ax.ticklabel_format(axis="both",style="sci",scilimits=(-3,3));ax.grid(alpha=.16)
    axes[0].legend(frameon=False);fig.tight_layout();save_fig(fig,"heldout_transfer")
    overall_a=asum[asum.dataset=="all"].iloc[0]
    overall_d=dsum[dsum.dataset=="all"].iloc[0]
    overall_t=tsum[(tsum.dataset=="all") & (tsum.fraction=="all")].iloc[0]
    summary={"complete":True,"protocol_sha256":sha(PROTOCOL_PATH),"source_sha256":sha(__file__),
             "static_input_sha256":static["input_sha256"],"baseline":records(bsum),
             "attribution":records(asum),"policy_domain":records(dsum),"transfer":records(tsum),
             "case_counts":{"union_rows":len(cases),"menu_positive_improving":int(cases.menu_positive_improving.sum()),
                            "vertex_positive_improving":int(cases.vertex_positive_improving.sum()),
                            "opposite_signs":int(cases.certified_policy_dependence.sum()),
                            "menu_and_opposite":int((cases.menu_positive_improving & cases.certified_policy_dependence).sum()),
                            "vertex_and_opposite":int((cases.vertex_positive_improving & cases.certified_policy_dependence).sum())},
             "tau_overall":records(read_csv(OUT/"tau_partial_overall.csv")),
             "inference_scope":"All comparisons descriptive and conditional on recorded archives; source cases, masks and overlapping partitions are not independent population replications. B is held out within the existing evaluation archive, not a future or temporal cohort."}
    write_json(OUT/"summary.json",summary)
    fragment=rf'''\subsection{{Additional portfolio comparisons}}

The additional analyses were specified after the primary evaluation. They use its frozen views and weights without refitting. Table~\ref{{tab:extension_baselines}} reports half-Brier loss \citep{{Brier1950}}, accuracy at the two-class argmax and empirical ROC AUC \citep{{HanleyMcNeil1982}}. Table~\ref{{tab:extension_weights}} supplies the unmixed validation optimum and the frozen weights for every partition. Summaries across the five overlapping partitions are descriptive.

For a complete-reference attribution comparison, define a source-coalition game whose nonempty coalition predicts with the incumbent weights restricted to that coalition and renormalized. The empty coalition predicts the original training-class proportion. Its value is the empty-coalition risk minus coalition risk. Exact enumeration evaluates its Shapley allocation \citep{{Shapley1953}}. A second comparison permutes one source's output among evaluation rows while preserving all other outputs and the incumbent weights, adapting the permutation principle of \citet{{Breiman2001}}. Twenty fixed permutations supply its mean loss contrast. These estimands describe coalitional value and output dependence; neither is an all-policy necessity criterion, and the coalition game is not SAGE.

Across 35 source--partition cases, {int(overall_a.positive_shapley)} have positive coalition Shapley scores and {int(overall_a.positive_permutation)} have positive mean permutation contrasts. An improving constrained removal accompanies {int(overall_a.positive_shapley_with_improving_removal)} of the former and {int(overall_a.positive_permutation_with_improving_removal)} of the latter (Table~\ref{{tab:extension_attributions}}). These are positive attributions accompanied by an improving removal, not incorrect attribution estimates.

Allowing all survivor weights to be reoptimized changes the intervention domain. Complete-reference unrestricted optimization permits an improving removal in {int(overall_d.unrestricted_improving)} cases, compared with {int(overall_d.restricted_improving)} under removed-mass redistribution. None of the restricted positive minima becomes negative after domain enlargement in these archives. The minimum contrast decreases by more than the numerical margin in {int(overall_d.nonnegligible_enlargement_improvement)} cases, with a largest additional reduction of {scientific(overall_d.max_enlargement_improvement)}. This hindsight comparison quantifies the scope of the restriction rather than an independently validated deployment gain (Table~\ref{{tab:extension_domains}}).

Absolute tolerances were fixed on a common grid from $-0.002$ to $0.005$. Retained partial-audit lower and candidate upper bounds were compared with each tolerance, using the same $10^{{-8}}$ numerical margin. The resulting counts are conservative for the chosen computational budget because the original lower search stopped on a zero sign; no threshold-specific refinement was performed. Complete-reference curves use the cohort's quadratic minima. Ratios of tolerance to incumbent risk are retrospective descriptors and do not determine a partial-audit threshold. Table~\ref{{tab:extension_cases}} identifies every one of the six positive-menu/improving-removal rows and the one positive-vertex/improving-removal row, with the overlap with certified opposite signs and the actual candidate weights.

\input{{../results/extensions/portfolio/tables/baseline_metrics.tex}}
\input{{../results/extensions/portfolio/tables/fusion_weights.tex}}
\input{{../results/extensions/portfolio/tables/attribution_comparisons.tex}}
\input{{../results/extensions/portfolio/tables/policy_domains.tex}}
\input{{../results/extensions/portfolio/tables/case_diagnostics.tex}}
\input{{../results/extensions/portfolio/tables/case_weights.tex}}

\subsection{{Held-out transfer of the selected policy}}

An outcome-blind hash assigns each retained predictor-profile group in the original evaluation partition to A or B, keeping every group together. The same group assignment is used across the overlapping partitions. Audits at fractions $0.50$, $0.80$ and $0.95$, with three masks each, construct their reference regions and candidate replacement policies using A only. Every returned policy is then applied unchanged to B. The study contains 90 A audits and 315 source evaluations; it evaluates held-out records within the available archives, not future periods or an intervention on the business outcome.

{int(overall_t.certified_on_a)} candidates receive a replacement certificate on A. Among these, {int(overall_t.b_improves)} decrease half-Brier risk on B, {int(overall_t.b_increases)} increase it and {int(overall_t.b_near_zero)} lie within the numerical zero margin. The median B contrast among A-certified policies is {scientific(overall_t.median_b_contrast)}. There are {int(overall_t.false_certificate_on_a)} incorrect certificates on the A target cohort. A positive B contrast concerns transfer beyond the certified cohort and is not an error in the original A-cohort guarantee. Repeated masks and overlapping original partitions remain dependent, so the transfer counts do not receive population confidence intervals (Table~\ref{{tab:extension_transfer}}).

\input{{../results/extensions/portfolio/tables/heldout_transfer.tex}}
'''
    (ROOT/"manuscript/extension_portfolio_results.tex").write_text(fragment)
    artifact_paths = sorted(p for p in OUT.rglob("*") if p.is_file()
                            and p.name != "artifact_sha256.json")
    artifact_paths += [Path(__file__), ROOT/"manuscript/extension_portfolio_results.tex"]
    write_json(OUT/"artifact_sha256.json", {
        "protocol_sha256": sha(PROTOCOL_PATH),
        "artifacts": {str(p.relative_to(ROOT)): sha(p) for p in artifact_paths},
        "source_files_preserved": static["input_sha256"],
    })
    print(json.dumps({"report_complete":True,"attribution":clean(overall_a.to_dict()),
                      "domain":clean(overall_d.to_dict()),"transfer":clean(overall_t.to_dict()),
                      "case_counts":summary["case_counts"]}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["static","transfer","report","all"])
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.stage in {"static","all"}:static_analysis()
    if args.stage in {"transfer","all"}:transfer_analysis(args.workers)
    if args.stage in {"report","all"}:create_report()


if __name__=="__main__":
    main()
