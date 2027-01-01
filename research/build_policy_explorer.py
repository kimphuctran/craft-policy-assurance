"""Build the offline CRAFT supplementary viewer from completed recorded results.

Run from any directory:
    python build_policy_explorer.py

No fitting, audit optimization, or certificate construction takes place here.
The build cross-checks saved results against the frozen evaluation predictions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TOLERANCE_GRID = [-.002, -.001, -.0005, -.0001, 0, .0001, .0005, .001, .002, .005]
DECISION_MARGIN = 1e-8


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b, label, atol=2e-8):
    if not np.allclose(a, b, rtol=2e-8, atol=atol):
        raise ValueError(f"Saved-output mismatch: {label}: {a!r} != {b!r}")


def parse_value(value):
    if value in ("True", "False"):
        return value == "True"
    if value.startswith("["):
        return json.loads(value)
    try:
        return float(value) if any(c in value for c in ".eE") else int(value)
    except ValueError:
        return value


def read_csv(path):
    with path.open(newline="") as handle:
        return [{k: parse_value(v) for k, v in row.items()}
                for row in csv.DictReader(handle)]


def build_payload(root):
    inputs = set()

    def read_json(path):
        inputs.add(path)
        return json.loads(path.read_text())

    protocol = read_json(root / "research/protocol.json")
    census_path = root / "results/census_policy_ranges.csv"
    recorded_path = root / "results/recorded_results.csv"
    inputs.update((census_path, recorded_path))
    census = read_csv(census_path)
    recorded = read_csv(recorded_path)
    # This optional extension supplies a saved feasible-reference lower bound on
    # V. Loading it does not rerun an optimization or construct a new certificate.
    ambiguity_path = root / "results/extensions/ambiguity/results.csv"
    ambiguity = {}
    if ambiguity_path.exists():
        inputs.add(ambiguity_path)
        for row in read_csv(ambiguity_path):
            key = (row["dataset"], row["seed"], row["source"],
                   row["fraction"], row["mask_seed"])
            if key in ambiguity:
                raise ValueError("Duplicate optional ambiguity-diagnostic key")
            if not row["reference_valid"] or not all(
                    np.isfinite(row[name]) for name in ("lower", "upper")):
                raise ValueError("Optional ambiguity row has no valid saved reference bound")
            if row["lower"] > row["upper"]:
                raise ValueError("Optional robust-minimum bracket is reversed")
            ambiguity[key] = row
    numeric_keys = ["lower_all_policy", "replacement_upper", "replacement_actual",
                    "fixed_proportional_lower", "fixed_proportional_upper",
                    "fixed_uniform_lower", "fixed_uniform_upper"]
    expected = {(z["dataset"], z["seed"], z["source"], z["fraction"],
                 z["repetition"]): z for z in recorded}
    if len(expected) != len(recorded):
        raise ValueError("Duplicate recorded-result key")
    data = {"study": protocol["study"], "protocol_date": protocol["protocol_date"],
            "alpha": protocol["reference_event_alpha"],
            "sign_tolerance": protocol["numerics"]["sign_tolerance"],
            "decision_margin": DECISION_MARGIN,
            "tolerance_grid": TOLERANCE_GRID, "default_tolerance": 0,
            "datasets": [], "checks": {}}
    close(data["sign_tolerance"], DECISION_MARGIN, "decision margin", 1e-15)
    contexts = {}
    cases = {}
    quadratic_checks = 0
    for dataset in protocol["recorded_data"]["datasets"]:
        base = root / "data/new_benchmarks" / dataset
        provenance = read_json(base / "provenance.json")
        preparation = read_json(base / "protocol.json")
        ds = {"id": dataset, "name": provenance["dataset"],
              "doi": provenance["doi"], "citation": provenance["citation"],
              "license": provenance["license"], "archive_rows": provenance["raw_rows"],
              "archive_sha256": provenance["archive_sha256"],
              "views": preparation["sources"],
              "excluded": preparation["excluded_columns"],
              "setting": preparation["setting"],
              "limitations": preparation["limitations"],
              "partitions": []}
        for seed in protocol["recorded_data"]["partition_seeds"]:
            folder = base / "processed" / f"split_{seed}"
            metadata = read_json(folder / "metadata.json")
            path = folder / "evaluation.npz"
            inputs.add(path)
            with np.load(path, allow_pickle=False) as z:
                predictions = z["predictions"].copy()
                y = z["y"].copy()
                weights = z["weights"].copy()
                source_names = z["source_names"].tolist()
            scalar = predictions[:, :, 1]
            current = scalar @ weights
            current_risk = float(np.mean((current - y) ** 2))
            n, m = scalar.shape
            if source_names != [s["name"] for s in ds["views"]]:
                raise ValueError("Source order does not match the prepared views")
            part = {"seed": seed, "n": n, "weights": weights.tolist(),
                    "role_counts": metadata["role_counts"],
                    "positive_proportions": metadata["role_positive_proportions"],
                    "risk": current_risk, "sources": []}
            contexts[dataset, seed] = (scalar, y, weights, current)
            for source in range(m):
                survivors = np.delete(np.arange(m), source)

                def contrast(r):
                    changed = current + weights[source] * (
                        scalar[:, survivors] @ np.asarray(r) - scalar[:, source])
                    return float(np.mean((changed - y) ** 2) - current_risk)

                ranges = sorted((z for z in census if z["dataset"] == dataset
                                 and z["seed"] == seed and z["source"] == source),
                                key=lambda z: z["breadth"])
                if [z["breadth"] for z in ranges] != protocol["restricted_policy_breadths"]:
                    raise ValueError("Missing or duplicate saved policy-family breadth")
                for c in ranges:
                    close(c["minimum"], contrast(c["minimising_policy"]), "census minimizer")
                    close(c["risk"], current_risk, "incumbent risk")
                    close(c["source_weight"], weights[source], "removed source weight")
                    r0 = weights[survivors] / weights[survivors].sum()
                    vertices = ((1-c["breadth"])*r0 + c["breadth"]*np.eye(m-1)
                                if c["breadth"] else r0[None, :])
                    values = [contrast(r) for r in vertices]
                    close(c["vertex_values"], values, "saved vertex contrasts")
                    close(c["maximum"], max(values), "census maximum")
                    close(c["proportional"], contrast(r0), "proportional contrast")
                    close(c["uniform"], contrast(np.full(m-1, 1/(m-1))), "uniform contrast")
                    quadratic_checks += 1
                case = {"source": source, "name": source_names[source],
                        "ranges": ranges, "audits": []}
                part["sources"].append(case)
                cases[dataset, seed, source] = case
            ds["partitions"].append(part)
        data["datasets"].append(ds)

    seen = set()
    seen_ambiguity = set()
    masks = set()
    maximum_policy_error = 0.0
    for path in sorted((root / "results/recorded_runs").glob("*.json")):
        run = read_json(path)
        meta = run["metadata"]
        dataset, seed, repetition = meta["dataset"], meta["seed"], meta["repetition"]
        scalar, y, weights, current = contexts[dataset, seed]
        mask = np.asarray(run["audit"]["mask"], dtype=bool)
        probabilities = np.asarray(run["audit"]["probabilities"])
        if mask.shape != y.shape or probabilities.shape != y.shape:
            raise ValueError("Audit arrays do not match the evaluation cohort")
        details = {int(z["source"]): z for z in run["details"]}
        if len(details) != len(weights) or len(run["rows"]) != len(weights):
            raise ValueError("Incomplete source-level audit record")
        for row in run["rows"]:
            source, fraction = row["source"], row["fraction"]
            key = dataset, seed, source, fraction, repetition
            if key in seen or key not in expected:
                raise ValueError("Duplicate or unmatched audit record")
            seen.add(key)
            masks.add((dataset, seed, fraction, repetition))
            csv_row = expected[key]
            for k in numeric_keys:
                close(csv_row[k], row[k], f"recorded CSV / JSON {k}")
            for k in ["all_policy_positive", "robust_replacement", "unresolved",
                      "certified_policy_dependence", "invalid_evidence"]:
                if bool(csv_row[k]) != bool(row[k]):
                    raise ValueError(f"CSV / JSON verdict mismatch: {k}")
            if row["n_verified"] != int(mask.sum()) or row["n"] != len(y):
                raise ValueError("Verification count mismatch")
            if row["all_policy_positive"] and row["robust_replacement"]:
                raise ValueError("Incompatible certified decisions in one record")
            if row["unresolved"] != (not row["all_policy_positive"]
                                      and not row["robust_replacement"]):
                raise ValueError("Unresolved flag inconsistent with saved certificates")
            detail = details[source]
            replacement = detail["replacement"]
            close(replacement["upper"], row["replacement_upper"], "replacement upper certificate")
            close(detail["necessity"]["lower"], row["lower_all_policy"], "necessity lower certificate")
            if bool(replacement["certified_nonincrease"]) != bool(row["robust_replacement"]):
                raise ValueError("Reported replacement decision differs from its detailed certificate")
            for name in ("proportional", "uniform"):
                for side in ("lower", "upper"):
                    close(detail["fixed"][name][side], row[f"fixed_{name}_{side}"],
                          f"fixed-policy {name} {side}")
            survivors = np.delete(np.arange(len(weights)), source)
            r = np.asarray(replacement["policy"], float)
            close(r.sum(), 1, "replacement simplex sum")
            if r.min() < -1e-10:
                raise ValueError("Infeasible reported replacement policy")
            after = weights.copy()
            after[source] = 0
            after[survivors] += weights[source] * r
            actual = float(np.mean((scalar @ after - y)**2) - np.mean((current-y)**2))
            maximum_policy_error = max(maximum_policy_error, abs(actual-row["replacement_actual"]))
            close(actual, row["replacement_actual"], "reported policy / frozen predictions")
            case = cases[dataset, seed, source]
            full = next(z for z in case["ranges"] if z["breadth"] == 1)
            close(full["minimum"], detail["truth"]["minimum"], "census / audit truth minimum")
            close(full["maximum"], detail["truth"]["maximum"], "census / audit truth maximum")
            ambiguity_key = dataset, seed, source, fraction, row["mask_seed"]
            optional = ambiguity.get(ambiguity_key)
            ambiguity_diagnostic = None
            if optional is not None:
                if not row["unresolved"] or not optional["primary_source_was_unresolved"]:
                    raise ValueError("Optional ambiguity row does not match an unresolved source")
                for saved, primary in (("primary_L_lower", "lower_all_policy"),
                                       ("primary_L_upper", "lower_global_upper_bracket"),
                                       ("primary_replacement_upper", "replacement_upper")):
                    close(optional[saved], row[primary], "ambiguity / primary " + saved)
                if optional["n"] != row["n"] or optional["n_verified"] != row["n_verified"]:
                    raise ValueError("Optional ambiguity cohort or verification count differs")
                ambiguity_diagnostic = {
                    "reference_valid": True, "lower": optional["lower"],
                    "upper": optional["upper"], "status": optional["status"],
                    "reference_qp_gap": optional["reference_qp_gap"],
                    "arithmetic_allowance": optional["arithmetic_allowance"],
                    "witness_path": optional["witness_path"],
                    "witness_sha256": optional["witness_sha256"],
                    "file": str(ambiguity_path.relative_to(root))}
                seen_ambiguity.add(ambiguity_key)
            case["audits"].append({
                "fraction": fraction, "repetition": repetition,
                "mask_seed": row["mask_seed"], "n_verified": row["n_verified"],
                "probability_min": float(probabilities.min()),
                "probability_max": float(probabilities.max()),
                "probability_mean": float(probabilities.mean()),
                "necessity_lower": row["lower_all_policy"],
                "necessity_upper_bracket": row["lower_global_upper_bracket"],
                "necessity_gap": row["lower_gap"], "necessity_status": row["lower_status"],
                "necessity_splits": row["lower_splits"],
                "necessity_policy": detail["necessity"]["candidate_policy"],
                "necessity": row["all_policy_positive"],
                "replacement": row["robust_replacement"], "unresolved": row["unresolved"],
                "policy_dependence": row["certified_policy_dependence"],
                "invalid_evidence": row["invalid_evidence"],
                "fixed": {name: {k: detail["fixed"][name][k]
                                  for k in ("policy", "lower", "upper")}
                          for name in ("proportional", "uniform")},
                "replacement_policy": r.tolist(), "replacement_weights": after.tolist(),
                "replacement_lower": replacement["lower"],
                "replacement_upper": replacement["upper"],
                "replacement_actual": actual,
                "replacement_solver": replacement["optimizer_status"],
                "robust_minimum_diagnostic": ambiguity_diagnostic,
                "coverage_diagnostic": row["event_covered"],
                "file": str(path.relative_to(root))})
    if seen != set(expected):
        raise ValueError("Some recorded CSV rows have no completed audit JSON")
    if seen_ambiguity != set(ambiguity):
        raise ValueError("An optional ambiguity row has no matching primary source audit")
    for case in cases.values():
        case["audits"].sort(key=lambda z: (z["fraction"], z["repetition"]))
        combinations = {(z["fraction"], z["repetition"]) for z in case["audits"]}
        required = {(f, k) for f in protocol["recorded_data"]["audit_expected_fractions"]
                    for k in range(protocol["recorded_data"]["masks_per_partial_fraction"])}
        if combinations != required:
            raise ValueError("Incomplete fraction/mask grid")

    verification = read_json(root / "results/verification.json")
    exact = next(z for z in verification["checks"] if z["name"] == "exact_categorical_counterexample")
    if not exact["passed"]:
        raise ValueError("The saved analytic-example verification did not pass")
    observed = exact["details"]["observed"]
    analytic = {"coefficients": [.25, -.12, .008], "minimum_t": .24,
                "uniform_t": .5, "proportional_t": .8,
                "n": 100, "positive_outcomes": 52,
                "predictions": [.4, 0, 1], "weights": [.5, .1, .4]}
    curve = lambda t: .25*t*t-.12*t+.008
    close(curve(.24), observed["minimum"], "analytic minimum", 1e-12)
    close(curve(.5), observed["fixed"]["uniform"], "analytic uniform", 1e-12)
    close(curve(.8), observed["fixed"]["proportional"], "analytic proportional", 1e-12)
    data["analytic"] = analytic
    totals = Counter("necessity" if z["all_policy_positive"] else "replacement"
                     if z["robust_replacement"] else "unresolved" for z in recorded)
    data["counts"] = {"datasets": len(data["datasets"]), "partitions": len(contexts),
                      "source_cases": len(cases), "census_rows": len(census),
                      "audit_masks": len(masks), "source_audits": len(seen),
                      "optional_robust_minimum_diagnostics": len(seen_ambiguity),
                      "decisions": dict(totals)}
    data["checks"] = {"census_prediction_checks": quadratic_checks,
                      "replacement_prediction_checks": len(seen),
                      "maximum_replacement_reconstruction_error": maximum_policy_error,
                      "optional_ambiguity_primary_matches": len(seen_ambiguity),
                      "absolute_tolerance_grid": TOLERANCE_GRID,
                      "default_tolerance": 0,
                      "tolerance_uses_retrospective_risk": False,
                      "complete_fraction_mask_grids": True}
    core = root / "research/policy_audit.py"
    data["core_sha256"] = sha256(core)
    manifest = [{"path": str(p.relative_to(root)), "sha256": sha256(p)}
                for p in sorted(inputs)]
    data["input_manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return data, manifest


HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; connect-src 'none'; font-src 'none'; object-src 'none'; base-uri 'none'">
<title>CRAFT · Source-removal policy explorer</title>
<style>
:root{--ink:#152e43;--muted:#526575;--rule:#d8e1e7;--paper:#fff;--wash:#f3f6f8;--blue:#255a9b;--teal:#007f78;--purple:#8051a8;--amber:#9a640a;--red:#a94442;--mono:ui-monospace,SFMono-Regular,Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--wash);color:var(--ink);font:15px/1.5 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}main{max-width:1260px;margin:auto;padding:38px 28px 32px}h1,h2,h3,p{margin:0}h1{font-size:clamp(27px,3vw,38px);font-weight:650;letter-spacing:-.7px;line-height:1.15;margin:7px 0 15px}h2{font-size:20px;letter-spacing:-.25px;margin-bottom:8px}h3{font-size:15px;margin-bottom:8px}header{margin-bottom:26px}.eyebrow{font-size:11px;letter-spacing:1.65px;text-transform:uppercase;font-weight:650;color:var(--blue)}.intro{max-width:900px;color:var(--muted);font-size:16px}.pill{display:inline-block;font-size:12px;padding:4px 10px;border:1px solid var(--rule);border-radius:30px;background:var(--paper);margin:14px 7px 0 0}.controls{display:grid;grid-template-columns:1.5fr .8fr 1.4fr;gap:18px;padding:22px;background:var(--ink);border-radius:12px;margin-bottom:22px;color:white}label{display:block;font-size:12px;font-weight:600;letter-spacing:.2px;margin-bottom:6px}select{font:inherit;border:1px solid var(--rule);border-radius:6px;padding:10px 12px;width:100%;background:#fff;color:var(--ink);min-height:44px}select:focus,input:focus,button:focus,summary:focus{outline:3px solid #82bbf5;outline-offset:3px}.context{font-size:13px;color:var(--muted);margin:0 0 18px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;align-items:start}.panel{background:var(--paper);border:1px solid var(--rule);border-radius:12px;padding:24px;min-width:0}.panel.full{grid-column:1/-1}.section-tag{display:inline-block;font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase;padding:4px 8px;background:#edf3f9;color:var(--blue);border-radius:4px;margin-bottom:12px}.section-tag.audit{background:#edf5f2;color:#176b61}.subtle{font-size:13px;color:var(--muted)}.lead{min-height:59px}.metric-grid{display:grid;grid-template-columns:1fr 1fr;gap:11px;margin:18px 0}.metric{border:1px solid var(--rule);border-radius:7px;padding:12px 13px}.metric .label{font-size:12px;color:var(--muted);display:block}.metric .value{font-family:var(--mono);font-size:20px;font-variant-numeric:tabular-nums;display:block;margin:4px 0}.metric .note{font-size:11px;color:var(--muted)}.metric.wide{grid-column:1/-1}.badge{display:block;padding:10px 12px;border-left:4px solid var(--amber);background:#faf4e9;color:#725016;border-radius:4px;font-weight:600;font-size:13px;margin:15px 0}.badge.necessity{background:#e8f4f1;color:#075d55;border-color:var(--teal)}.badge.replacement{background:#edf0fa;color:#374785;border-color:#687fc6}.badge.invalid{background:#fceeee;color:#8e3333;border-color:var(--red)}.explanation{font-size:13px;margin:10px 0 15px}.chart{width:100%;display:block;height:auto;overflow:visible}.chart text{font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;font-size:12px;fill:var(--muted)}.chart .axis{stroke:#bac8d1;stroke-width:1}.chart .zero{stroke:#81919c;stroke-dasharray:4 4}.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:11px;color:var(--muted);margin:6px 0 15px}.key{display:inline-block;width:8px;height:8px;margin-right:5px;border-radius:50%;background:var(--blue)}.key.purple{background:var(--purple)}.key.teal{background:var(--teal)}.audit-controls{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:18px 0}details{border-top:1px solid var(--rule);margin-top:18px;padding-top:13px}summary{cursor:pointer;font-size:13px;font-weight:600}.detail-body{padding-top:12px;font-size:12px;color:var(--muted)}table{width:100%;border-collapse:collapse;font-size:12px;text-align:left}th{color:var(--muted);font-weight:550;border-bottom:1px solid var(--rule);padding:9px 5px}td{padding:9px 5px;border-bottom:1px solid #e8edf0;vertical-align:top}th.number,td.number{text-align:right;font-family:var(--mono);font-variant-numeric:tabular-nums}.removed{color:var(--red);background:#fcf5f4}.table-wrap{overflow:auto}.mono{font-family:var(--mono);font-variant-numeric:tabular-nums;overflow-wrap:anywhere}.weight-table .feature{display:block;font-size:11px;color:var(--muted);max-width:360px}.small{font-size:11px}.scope-note{background:#f4f7f9;border-radius:6px;padding:12px;margin-top:15px;font-size:12px;color:var(--muted)}.analytic-grid{display:grid;grid-template-columns:1.5fr 1fr;gap:28px;align-items:center}.formula{font-family:var(--mono);font-size:16px;background:#f4f7f9;padding:12px 14px;border-radius:7px;margin:16px 0}input[type=range]{width:100%;accent-color:var(--teal);height:24px}.range-label{display:flex;justify-content:space-between;font-size:12px;color:var(--muted)}.analytic-readout{font-family:var(--mono);font-size:19px;padding:8px 0}.source-note{display:grid;grid-template-columns:1fr 1fr;gap:22px;font-size:12px;color:var(--muted)}.source-note p{margin-bottom:8px}.method{font-size:12px;color:var(--muted);margin-top:22px;max-width:1120px}.method p{margin-bottom:9px}button{background:white;border:1px solid #aebfcb;color:var(--blue);border-radius:6px;font:inherit;font-size:12px;padding:9px 13px;cursor:pointer;margin-top:10px}button:hover{background:#f0f5fa}.footer{border-top:1px solid var(--rule);margin-top:22px;padding-top:14px;font-size:11px;color:var(--muted);display:flex;justify-content:space-between;gap:15px}.nowrap{white-space:nowrap}noscript{display:block;padding:20px;background:#fff3e0;border:1px solid #a66a1e;margin-bottom:20px}
@media(max-width:850px){main{padding:24px 16px}.grid,.analytic-grid,.source-note{grid-template-columns:1fr}.controls{grid-template-columns:1fr 1fr}.controls>div:first-child{grid-column:1/-1}.panel{padding:19px}.lead{min-height:0}.footer{display:block}}@media(max-width:470px){.controls{grid-template-columns:1fr}.controls>div:first-child{grid-column:auto}.metric .value{font-size:16px}.audit-controls{grid-template-columns:1fr}.metric-grid{gap:7px}.panel{padding:16px}}@media print{body{background:white}main{max-width:none;padding:0}.controls,button{display:none}.panel{break-inside:avoid}.grid{display:block}.panel{margin:12px 0}details{display:none}.footer{font-size:9px}}

/* Learning guide follows the page language and preserves the current experiment. */
.study-guide {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px 22px;
  margin:18px 0;padding:15px 19px;border-left:3px solid #09776e;border-radius:4px 10px 10px 4px;
  background:#e6f3f1;color:#193947;font-size:.925rem;line-height:1.47;overflow-wrap:anywhere}
.eyebrow, .section-tag, .section-tag.audit, h2, h3, details summary, .study-guide dt {color:#226E93}
.study-guide dt {font-size:.875rem;line-height:1.35;font-weight:700;margin:0 0 4px}
.study-guide dd {margin:0}
@media (max-width:970px){.study-guide {grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:600px){.study-guide {grid-template-columns:minmax(0,1fr);gap:10px;padding:13px 15px}
  .study-guide dt,.study-guide dd {display:inline}
  .study-guide dt {margin-right:.45em}}
</style>
</head>
<body><main>
<noscript>This supplementary viewer needs JavaScript to display its embedded recorded results. It makes no network requests.</noscript>
<header>
<div class="eyebrow">CRAFT · Supplementary research demonstration</div>
<h1>Source-removal policy explorer</h1>
<p class="intro">Inspect how a source-contribution statement changes with the redistribution of its weight, and what remains certifiable when only some recorded outcomes are verified.</p>
<dl class="study-guide" lang="en">
  <div><dt>Learning objective</dt><dd>Distinguish a result based on all outcomes from what a partial audit can certify.</dd></div>
  <div><dt>Purpose</dt><dd>Check whether the removal decision holds when different outcomes are verified.</dd></div>
  <div><dt>Try it</dt><dd>Keep the source and τ fixed. Change the mask replicate and compare the audit verdict with the complete-outcome result.</dd></div>
  <div><dt>Why it matters</dt><dd>An unresolved audit leaves both retention and replacement open. More evidence may be needed to justify a decision.</dd></div>
</dl>
<div id="counts"></div>
</header>
<section class="controls" aria-label="Recorded case selection">
<div><label for="dataset">Recorded dataset</label><select id="dataset"></select></div>
<div><label for="partition">Partition seed</label><select id="partition"></select></div>
<div><label for="source">Source to remove</label><select id="source"></select></div>
<div style="grid-column:1/-1"><label for="tolerance">Declared risk tolerance τ · absolute contrast units</label><select id="tolerance"></select><p class="small" style="margin-top:9px;color:#dce7ef">A positive τ allows that amount of excess half-Brier risk; a negative τ requires a decrease. This declared value is not derived from complete-outcome risk. The viewer compares saved bounds and performs no optimization.</p></div>
</section>
<p class="context" id="context"></p>
<div class="grid">
<section class="panel" aria-labelledby="census-title">
<span class="section-tag">Complete recorded outcomes</span>
<h2 id="census-title">The policy-dependent contrast</h2>
<p class="subtle lead">Retrospective reference calculation for the selected evaluation cohort. These outcomes are withheld from construction of the partial-audit certificates.</p>
<div class="metric-grid" id="census-metrics"></div>
<div id="census-status" class="badge"></div>
<svg class="chart" id="census-chart" viewBox="0 0 500 145" role="img" aria-label="Complete-outcome range and two fixed-policy contrasts"></svg>
<div class="legend"><span><i class="key"></i>Proportional</span><span><i class="key purple"></i>Uniform</span><span><i class="key teal"></i>Full-family range</span></div>
<p class="subtle">Contrast Δ = removal risk − current risk. A positive contrast favours retention for that policy; a negative contrast favours that removal. Risk is mean one-half Brier loss.</p>
<p class="subtle" id="census-tolerance-note" style="margin-top:8px"></p>
<details><summary>Restricted-family ranges</summary><div class="detail-body"><p>For breadth λ, the allowed redistribution is (1−λ)r<sub>prop</sub> + λs, where s is any survivor-simplex point. All rows use complete recorded outcomes.</p><div class="table-wrap" id="breadth-table"></div></div></details>
<details><summary>Full-family minimizing policy</summary><div class="detail-body" id="census-policy"></div></details>
</section>
<section class="panel" aria-labelledby="audit-title">
<span class="section-tag audit">Partial outcome verification</span>
<h2 id="audit-title">The saved audit certificate</h2>
<p class="subtle lead">Each result uses one saved Bernoulli verification mask and the full survivor simplex. Select the expected verification fraction and mask replicate.</p>
<div class="audit-controls"><div><label for="fraction">Expected verification fraction</label><select id="fraction"></select></div><div><label for="mask">Mask replicate</label><select id="mask"></select></div></div>
<div id="audit-status" class="badge" aria-live="polite"></div>
<p class="explanation" id="audit-explanation"></p>
<div id="ambiguity-status" aria-live="polite"></div>
<p class="explanation" id="ambiguity-explanation"></p>
<div class="metric-grid" id="audit-metrics"></div>
<svg class="chart" id="audit-chart" viewBox="0 0 500 180" role="img" aria-label="Saved partial-audit intervals for fixed policies and the reported candidate"></svg>
<p class="subtle">Intervals above concern individual policies. The all-policy lower certificate separately bounds every permitted redistribution. A negative lower bound alone does not certify a usable replacement.</p>
<details><summary>Saved audit and numerical diagnostics</summary><div class="detail-body" id="audit-diagnostics"></div></details>
</section>
<section class="panel full" aria-labelledby="weights-title">
<h2 id="weights-title">The reported removal operation</h2>
<p class="subtle" id="policy-caption"></p>
<div class="table-wrap weight-table" id="weight-table"></div>
<div class="scope-note" id="weight-note"></div>
<button id="export" type="button">Save the selected result as JSON</button>
</section>
<section class="panel full" aria-labelledby="analytic-title">
<span class="section-tag">Exact analytic example · distinct from recorded-data results</span>
<h2 id="analytic-title">Two positive fixed checks can miss an improving interior policy</h2>
<div class="analytic-grid"><div>
<svg class="chart" id="analytic-chart" viewBox="0 0 650 320" role="img" aria-label="Exact quadratic counterexample over the continuous redistribution interval"></svg>
<div class="legend"><span><i class="key"></i>Proportional: t = 0.8</span><span><i class="key purple"></i>Uniform: t = 0.5</span><span><i class="key teal"></i>Selected policy</span></div>
</div><div>
<p class="subtle">A cohort of 100 units contains 52 outcomes equal to one. Constant source predictions are (0.4, 0, 1), with current mixture weights (0.5, 0.1, 0.4). Remove the first source; t is the share of its weight reassigned to the survivor predicting one.</p>
<div class="formula">Δ(t) = 0.25t² − 0.12t + 0.008</div>
<label for="analytic-t">Redistribution share t</label><input id="analytic-t" type="range" min="0" max="1" step="0.01" value="0.24">
<div class="range-label"><span>0 · all to prediction 0</span><span>1 · all to prediction 1</span></div>
<div class="analytic-readout" id="analytic-readout" aria-live="polite"></div>
<p class="subtle" id="analytic-description"></p>
<p class="scope-note">Uniform and proportional contrasts are +0.0105 and +0.072. The minimum occurs at t = 0.24 with Δ = −0.0064. This curve is evaluated exactly from the stated equation; it is not fitted to the benchmark results.</p>
</div></div>
</section>
<section class="panel full" aria-labelledby="data-title">
<h2 id="data-title">Data and interpretation</h2>
<div class="source-note" id="data-notes"></div>
</section>
</div>
<section class="method" aria-label="Methodology caption">
<p>This offline viewer presents saved Python outputs and an exact analytic curve. Changing a selector retrieves an existing result; it does not fit a model, collect evidence, or rerun the auditor. Recomputing a certificate requires the Python analysis and its recorded inputs. The displayed operation is one feasible redistribution of the removed weight, while every survivor retains its original weight.</p>
<p>Models are fitted on training records only. Mixture weights are selected by validation Brier minimization and mixed with 20% uniform weights. Identical retained predictor profiles stay in one split role. Five repeated partitions of each archive use approximately 50% training, 20% validation and 30% evaluation records; they are not independent populations. Verification masks are repeated conditional on each frozen evaluation cohort. The sources are disjoint feature-view models within one archive, not independent organizations or physical data suppliers.</p>
<p>Audit intervals use the shared admissible reference region from an event with nominal probability at least 95% under the specified verification design. This is a per-audit guarantee conditional on the frozen cohort and predictions, not a simultaneous 95% statement across every displayed partition and mask. Displayed verdicts compare the saved bounds with the declared absolute tolerance τ, using an outward margin of 10<sup>−8</sup>. When L<sub>lower</sub> &gt; τ + 10<sup>−8</sup>, every permitted removal exceeds the threshold: for nonnegative τ this supports necessity to meet tolerance; for negative τ it rules out removals achieving the required improvement, which retention does not achieve either. Replacement requires the reported-policy upper bound &lt; τ − 10<sup>−8</sup>. At τ = 0, the displayed study decisions reproduce the saved zero-threshold classification. Changing τ does not reoptimize the reported policy. An unresolved result does not establish zero contribution. No causal, economic or field-deployment effect is inferred.</p>
<p>Where a saved feasible-reference diagnostic is available, L<sub>upper</sub> &lt; τ − 10<sup>−8</sup> and V<sub>lower</sub> &gt; τ + 10<sup>−8</sup> certify reference-model ambiguity: the shared convex reference region permits a policy–reference pair below tolerance, while no single redistribution meets tolerance for every reference in that region. This is a statement about the stated reference model, not an observed hard-label effect or a claim that the numerical solver failed.</p>
</section>
<footer class="footer"><span>CRAFT supplementary demonstration · fully embedded data · no network requests</span><span id="build-caption"></span></footer>
<details><summary>Build provenance</summary><div class="detail-body mono" id="build-provenance"></div></details>
</main>
<script id="study-data" type="application/json">__PAYLOAD__</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('study-data').textContent);
const $=id=>document.getElementById(id);
const E=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pretty=s=>s.replace(/_/g,' ').replace(/\b\w/g,c=>c.toUpperCase());
const num=(x,d=6)=>Number.isFinite(x)?(Math.abs(x)<0.000001&&x!==0?x.toExponential(3):x.toFixed(d)):'unavailable';
const signed=x=>(x>0?'+':'')+num(x);
const pct=x=>(100*x).toFixed(2)+'%';
const option=(value,label)=>`<option value="${E(value)}">${E(label)}</option>`;
const state={dataset:null,partition:null,source:null,audit:null,tau:DATA.default_tolerance,verdict:null};
function setOptions(el,rows,preferred){el.innerHTML=rows.map(z=>option(z[0],z[1])).join('');if(rows.some(z=>String(z[0])===String(preferred)))el.value=preferred;}
function metric(label,value,note,wide=false){return `<div class="metric ${wide?'wide':''}"><span class="label">${label}</span><span class="value">${value}</span><span class="note">${note}</span></div>`;}
function classifyAudit(a,tau){
 const margin=DATA.decision_margin;
 const invalid=!!a.invalid_evidence||!Number.isFinite(a.necessity_lower)||!Number.isFinite(a.replacement_upper);
 const diagnostic=a.robust_minimum_diagnostic;
 const hasV=!!diagnostic&&diagnostic.reference_valid===true&&Number.isFinite(diagnostic.lower);
 const necessity=!invalid&&a.necessity_lower>tau+margin;
 const replacement=!invalid&&a.replacement_upper<tau-margin;
 if(necessity&&replacement)throw Error('Saved bounds imply incompatible threshold decisions');
 const ambiguity=!invalid&&hasV&&Number.isFinite(a.necessity_upper_bracket)&&a.necessity_upper_bracket<tau-margin&&diagnostic.lower>tau+margin;
 return {kind:invalid?'invalid':necessity?'necessity':replacement?'replacement':'unresolved',necessity,replacement,unresolved:!invalid&&!necessity&&!replacement,reference_model_ambiguity:ambiguity,declared_absolute_risk_tolerance:tau,numerical_margin:margin,robust_minimum_lower:hasV?diagnostic.lower:null};
}
function zeroClassification(a){return {necessity:a.necessity,replacement:a.replacement,unresolved:a.unresolved,policy_dependence:a.policy_dependence,invalid_evidence:a.invalid_evidence};}
function thresholdLine(x,tau,top,bottom){const pos=x(tau),anchor=pos>400?'end':'start';return `<line x1="${pos}" x2="${pos}" y1="${top}" y2="${bottom}" stroke="#9a640a" stroke-dasharray="6 3"/><text x="${pos+(anchor==='end'?-5:5)}" y="${top-3}" text-anchor="${anchor}" style="fill:#9a640a;font-size:10px">τ = ${E(num(tau,4))}</text>`;}
function axisRange(values){let lo=Math.min(0,...values),hi=Math.max(0,...values);let span=hi-lo;if(span<1e-7)span=1e-7;return [lo-.1*span,hi+.1*span];}
function baseAxis(lo,hi,width,y,left=155,right=20){const x=v=>left+(v-lo)/(hi-lo)*(width-left-right);let s=`<line x1="${left}" x2="${width-right}" y1="${y}" y2="${y}" class="axis"/>`;for(let k=0;k<=4;k++){const v=lo+(hi-lo)*k/4;s+=`<line x1="${x(v)}" x2="${x(v)}" y1="${y}" y2="${y+4}" class="axis"/><text x="${x(v)}" y="${y+19}" text-anchor="middle" style="font-size:10px">${E(num(v,4))}</text>`;}return {x,s};}
function rangeLine(x,lo,hi,y,color){return `<line x1="${x(lo)}" x2="${x(hi)}" y1="${y}" y2="${y}" stroke="${color}" stroke-width="5" stroke-linecap="round"/><line x1="${x(lo)}" x2="${x(lo)}" y1="${y-6}" y2="${y+6}" stroke="${color}"/><line x1="${x(hi)}" x2="${x(hi)}" y1="${y-6}" y2="${y+6}" stroke="${color}"/>`;}
function renderCensus(){
 const c=state.source,z=c.ranges.find(x=>x.breadth===1),tau=state.tau,margin=DATA.decision_margin;
 $('census-metrics').innerHTML=metric('Proportional redistribution',signed(z.proportional),'Survivors receive mass in their current proportions')+metric('Uniform redistribution',signed(z.uniform),'Survivors receive equal shares of the removed mass')+metric('Full-family minimum',signed(z.minimum),'Minimum over the complete survivor simplex')+metric('Full-family maximum',signed(z.maximum),'Maximum over the complete survivor simplex');
 let text,cls='';
 if(tau===0){
  if(z.all_policy_positive){text='Complete outcomes: every allowed removal increases risk';cls='necessity';}
  else if(z.policy_dependent_sign){text='Complete outcomes: the contribution sign depends on the removal policy';}
  else if(z.maximum<=DATA.sign_tolerance){text='Complete outcomes: no allowed removal has a positive contrast';cls='replacement';}
  else{text='Complete outcomes: strict all-policy necessity is not established';}
 }else if(z.minimum_lower>tau+margin){text=tau<0?'Complete outcomes: no admissible removal meets the required improvement':'Complete outcomes: every allowed removal exceeds tolerance';cls='necessity';}
 else if(z.maximum<tau-margin){text='Complete outcomes: every allowed removal is within tolerance';cls='replacement';}
 else if(z.minimum<tau-margin){text='Complete outcomes: a removal within tolerance exists';cls='replacement';}
 else{text='Complete outcomes: the numerical bracket does not resolve tolerance';}
 $('census-status').textContent=text;$('census-status').className='badge '+cls;
 $('census-tolerance-note').textContent=`Declared τ = ${signed(tau)}. The amber dashed line marks this threshold. These complete-outcome comparisons are retrospective and do not supply the partial-audit verdict.`+(tau<0?' Retention has contrast zero and does not achieve the required improvement.':'');
 const [lo,hi]=axisRange([z.minimum,z.maximum,z.proportional,z.uniform,tau]);const {x,s}=baseAxis(lo,hi,500,108);
 $('census-chart').innerHTML=`<title>Complete-recorded-outcome risk contrasts</title><desc>Full-family minimum ${z.minimum}, maximum ${z.maximum}; proportional ${z.proportional}; uniform ${z.uniform}; declared tolerance ${tau}.</desc>${s}<line x1="${x(0)}" x2="${x(0)}" y1="15" y2="108" class="zero"/>${thresholdLine(x,tau,15,108)}<text x="8" y="35">Full family</text>${rangeLine(x,z.minimum,z.maximum,31,'#007f78')}<text x="8" y="65">Proportional</text><circle cx="${x(z.proportional)}" cy="61" r="5" fill="#255a9b"/><text x="8" y="95">Uniform</text><circle cx="${x(z.uniform)}" cy="91" r="5" fill="#8051a8"/>`;
 $('breadth-table').innerHTML=`<table><thead><tr><th>Breadth λ</th><th class="number">Minimum</th><th class="number">Maximum</th></tr></thead><tbody>${c.ranges.map(r=>`<tr><td>${r.breadth.toFixed(2)}</td><td class="number">${signed(r.minimum)}</td><td class="number">${signed(r.maximum)}</td></tr>`).join('')}</tbody></table>`;
 const survivors=state.dataset.views.map((v,i)=>[v,i]).filter(z=>z[1]!==c.source);
 $('census-policy').innerHTML=`<p>Shares of the removed mass: ${survivors.map(([v,i],j)=>`${E(pretty(v.name))} ${pct(z.minimising_policy[j])}`).join('; ')}.</p><p style="margin-top:7px">The saved minimum has lower bracket ${num(z.minimum_lower)} and numerical gap ${Number(z.minimum_gap).toExponential(2)}. This minimizing policy uses complete outcomes and is not supplied to the partial auditor.</p>`;
}
function renderAudit(){
 const c=state.source,a=c.audits.find(z=>z.fraction===Number($('fraction').value)&&z.repetition===Number($('mask').value));
 if(!a)throw Error('Missing selected saved audit');
 state.audit=a;const tau=state.tau,verdict=classifyAudit(a,tau),diagnostic=a.robust_minimum_diagnostic;state.verdict=verdict;
 let status,explanation,cls;
 if(verdict.kind==='invalid'){status='Evidence region invalid';explanation='The saved evidence region does not support a substantive certificate.';cls='invalid';}
 else if(verdict.necessity){
  status=tau<0?'No admissible removal meets the required improvement':tau===0?'Certified all-policy necessity':'Certified necessity to meet tolerance';
  explanation=tau<0?`The all-policy lower certificate exceeds the required contrast τ = ${signed(tau)} by more than the numerical margin. No permitted removal achieves this improvement for any reference in the audit region.`:tau===0?'The positive lower certificate establishes higher risk for every redistribution in the stated family and every reference moment allowed by this audit.':`The all-policy lower certificate exceeds the declared τ = ${signed(tau)} by more than the numerical margin. Every permitted removal exceeds this contrast tolerance for every reference in the audit region.`;
  cls='necessity';
 }else if(verdict.replacement){
  status=tau===0?'Certified non-increasing-risk replacement':'Certified replacement within tolerance';
  explanation=tau===0?'The reported redistribution has a negative independently evaluated upper contrast. This single operation is valid for every reference moment allowed by this audit.':`The reported redistribution has an upper contrast below τ = ${signed(tau)} minus the numerical margin. This operation meets the declared tolerance for every reference in the audit region. A positive tolerance can permit an increase in risk.`;
  cls='replacement';
 }else{
  status=tau===0?'Unresolved under this verification mask':'Unresolved at the declared tolerance';
  explanation=tau===0?'Neither strict all-policy necessity nor a non-increasing-risk replacement is certified. The reported candidate remains an operation to inspect; its benefit is not established by this audit.':`The saved bounds certify neither all-policy necessity nor this reported replacement at τ = ${signed(tau)}. The reported candidate remains feasible, but its within-tolerance guarantee is not established.`;
  cls='';
 }
 if(tau===0&&a.policy_dependence)explanation+=' The saved audit also certifies a positive conventional-rule contrast, so these policy statements differ within the same evidence region.';
 if(tau<0)explanation+=' A negative τ specifies a required risk reduction. The unchanged incumbent has contrast zero, so retention does not achieve that improvement either.';
 $('audit-status').textContent=status;$('audit-status').className='badge '+cls;$('audit-explanation').textContent=explanation;
 $('ambiguity-status').textContent=verdict.reference_model_ambiguity?'Certified reference-model ambiguity at τ':'';
 $('ambiguity-status').className=verdict.reference_model_ambiguity?'badge':'';
 $('ambiguity-explanation').textContent=verdict.reference_model_ambiguity?`The saved L upper bracket (${signed(a.necessity_upper_bracket)}) is below τ, and the feasible-reference lower bound on V (${signed(diagnostic.lower)}) is above τ, both with the numerical margin. The stated convex reference region permits a policy–reference pair within tolerance, but no single redistribution meets tolerance for every reference in that region. This is model ambiguity, not evidence of failed numerical convergence.`:'';
 $('audit-metrics').innerHTML=metric('Verified outcomes',`${a.n_verified.toLocaleString()} / ${state.partition.n.toLocaleString()}`,`${pct(a.n_verified/state.partition.n)} realized; ${pct(a.fraction)} expected`)+metric('Declared absolute tolerance τ',signed(tau),'Compared with saved bounds; numerical margin 1e−8')+metric('All-policy lower certificate L',signed(a.necessity_lower),'Lower bound over all policies and admissible references')+metric('Reported-policy upper certificate',signed(a.replacement_upper),'Upper contrast bound for the candidate shown below')+(verdict.robust_minimum_lower!==null?metric('Robust-replacement lower bound V',signed(verdict.robust_minimum_lower),'Lower bound on the best achievable worst-case contrast',true):'');
 const rows=[['Proportional',a.fixed.proportional.lower,a.fixed.proportional.upper,'#255a9b'],['Uniform',a.fixed.uniform.lower,a.fixed.uniform.upper,'#8051a8'],['Reported candidate',a.replacement_lower,a.replacement_upper,'#007f78']];
 const [lo,hi]=axisRange([...rows.flatMap(r=>[r[1],r[2]]),tau]);const {x,s}=baseAxis(lo,hi,500,140);
 $('audit-chart').innerHTML=`<title>Partial-audit intervals for three stated policies</title><desc>${E(rows.map(r=>`${r[0]}: ${r[1]} to ${r[2]}`).join('; '))}; declared tolerance ${tau}.</desc>${s}<line x1="${x(0)}" x2="${x(0)}" y1="18" y2="140" class="zero"/>${thresholdLine(x,tau,18,140)}${rows.map((r,i)=>`<text x="8" y="${35+i*40}">${r[0]}</text>${rangeLine(x,r[1],r[2],31+i*40,r[3])}`).join('')}`;
 const optionalRows=diagnostic?`<tr><td>Robust-minimum saved bracket V</td><td class="number">[${num(diagnostic.lower)}, ${num(diagnostic.upper)}]</td></tr><tr><td>Feasible-reference diagnostic status</td><td>${E(diagnostic.status)}; reference feasibility checked in saved analysis</td></tr><tr><td>Reference-QP numerical gap</td><td class="number">${diagnostic.reference_qp_gap.toExponential(2)}</td></tr><tr><td>Optional diagnostic record</td><td class="mono small">${E(diagnostic.file)}</td></tr>`:'<tr><td>Robust-minimum lower diagnostic V</td><td>Not stored for this record</td></tr>';
 const saved=zeroClassification(a);
 $('audit-diagnostics').innerHTML=`<table><tbody><tr><td>Mask seed / replicate</td><td class="number">${a.mask_seed} / ${a.repetition+1}</td></tr><tr><td>Verification probability range</td><td class="number">${pct(a.probability_min)}–${pct(a.probability_max)}</td></tr><tr><td>Mean verification probability</td><td class="number">${pct(a.probability_mean)}</td></tr><tr><td>Lower-minimum numerical bracket L</td><td class="number">[${num(a.necessity_lower)}, ${num(a.necessity_upper_bracket)}]</td></tr><tr><td>Lower-minimum numerical gap</td><td class="number">${a.necessity_gap.toExponential(2)}</td></tr><tr><td>Necessity solver status</td><td>${E(a.necessity_status.replace(/_/g,' '))}</td></tr><tr><td>Simplex refinements</td><td class="number">${a.necessity_splits}</td></tr><tr><td>Replacement optimizer status</td><td>${E(a.replacement_solver)}</td></tr>${optionalRows}<tr><td>Original saved classification at τ = 0</td><td>${saved.necessity?'Necessity':saved.replacement?'Replacement':'Unresolved'}</td></tr><tr><td>Saved source record</td><td class="mono small">${E(a.file)}</td></tr></tbody></table><p style="margin-top:10px">The L bracket concerns the minimum over policy and reference uncertainty; it is not an interval for a single chosen policy. A negative minimum witness does not imply a robust replacement. An unavailable V diagnostic is not evidence that a replacement exists. The viewer reads these numerical certificates without rerunning their optimization.</p>`;
 renderWeights();
}
function renderWeights(){
 const d=state.dataset,p=state.partition,c=state.source,a=state.audit,tau=state.tau,v=state.verdict;
 const survivors=d.views.map((_,i)=>i).filter(i=>i!==c.source);
 $('policy-caption').textContent=v.replacement?(tau===0?'This saved candidate is certified to have non-increasing risk under the selected partial audit. Its weights below define one executable frozen mixture.':`This saved candidate is certified within the declared tolerance τ = ${signed(tau)} under the selected partial audit. Its weights define one executable frozen mixture; a positive tolerance permits some excess risk.`):(tau===0?'This is the saved candidate from the replacement program. Its weights define a feasible operation; the selected audit does not certify non-increasing risk.':`This is the saved candidate from the replacement program. Its weights define a feasible operation; the selected audit does not certify that it meets τ = ${signed(tau)}.`);
 $('weight-table').innerHTML=`<table><thead><tr><th>Feature-view source</th><th class="number">Current weight</th><th class="number">Share of removed mass</th><th class="number">Weight after removal</th></tr></thead><tbody>${d.views.map((v,i)=>`<tr class="${i===c.source?'removed':''}"><td>${E(pretty(v.name))}${i===c.source?' · removed':''}<span class="feature">${E([...v.numeric,...v.categorical].join(', '))}</span></td><td class="number">${pct(p.weights[i])}</td><td class="number">${i===c.source?'—':pct(a.replacement_policy[survivors.indexOf(i)])}</td><td class="number">${pct(a.replacement_weights[i])}</td></tr>`).join('')}</tbody></table>`;
 $('weight-note').innerHTML=`The removed source carries ${pct(p.weights[c.source])} of the current mixture. After removal, each survivor keeps its current weight and receives the displayed share of that mass. Rounded percentages are for display; the exported JSON retains full precision. The actual contrast of this candidate, calculated later from <em>complete recorded outcomes</em>, is <span class="mono">${signed(a.replacement_actual)}</span>. That retrospective diagnostic is separate from the partial-audit upper certificate <span class="mono">${signed(a.replacement_upper)}</span> and does not choose τ.`;
}
function changeTolerance(){const tau=Number($('tolerance').value);if(!DATA.tolerance_grid.includes(tau))throw Error('Tolerance must belong to the declared grid');state.tau=tau;renderCensus();renderAudit();}
function changeDataset(){const oldSeed=$('partition').value;state.dataset=DATA.datasets.find(d=>d.id===$('dataset').value);setOptions($('partition'),state.dataset.partitions.map(p=>[p.seed,p.seed]),oldSeed);changePartition();}
function changePartition(){const oldSource=$('source').value;state.partition=state.dataset.partitions.find(p=>p.seed===Number($('partition').value));setOptions($('source'),state.partition.sources.map(s=>[s.source,pretty(s.name)]),oldSource);changeSource();}
function changeSource(){state.source=state.partition.sources.find(s=>s.source===Number($('source').value));const oldFraction=$('fraction').value,oldMask=$('mask').value;setOptions($('fraction'),[...new Set(state.source.audits.map(a=>a.fraction))].map(f=>[f,Math.round(f*100)+'%']),oldFraction||.5);setOptions($('mask'),[...new Set(state.source.audits.map(a=>a.repetition))].map(k=>[k,'Replicate '+(k+1)]),oldMask||0);const d=state.dataset,p=state.partition;$('context').textContent=`${p.n.toLocaleString()} evaluation records · ${d.views.length} disjoint feature-view sources · training / validation / evaluation: ${p.role_counts.train.toLocaleString()} / ${p.role_counts.validation.toLocaleString()} / ${p.role_counts.evaluation.toLocaleString()} · current complete-outcome risk: ${num(p.risk)}`;renderCensus();renderAudit();renderDataNotes();}
function renderDataNotes(){const d=state.dataset,p=state.partition;$('data-notes').innerHTML=`<div><h3>${E(d.name)}</h3><p>${E(d.setting)}</p><p>${d.archive_rows.toLocaleString()} released records. The selected evaluation partition contains ${p.n.toLocaleString()} records, with positive-outcome fraction ${pct(p.positive_proportions.evaluation)}.</p><p>${E(d.citation)} License: ${E(d.license)}. Dataset DOI: <span class="mono">${E(d.doi)}</span>.</p><p>Excluded inputs: ${Object.entries(d.excluded).map(([k,v])=>`${E(k)} — ${E(v)}`).join(' ')}</p></div><div><h3>Scope of the recorded evidence</h3>${d.limitations.map(t=>`<p>${E(t)}</p>`).join('')}</div>`;}
function renderAnalytic(){const t=Number($('analytic-t').value);const f=z=>.25*z*z-.12*z+.008;const W=650,H=320,left=62,right=22,top=22,bottom=52;const X=z=>left+z*(W-left-right),Y=v=>H-bottom-(v+.018)/(.16+.018)*(H-top-bottom);let s='<title>Exact removal-policy counterexample</title><desc>The two fixed policies have positive risk contrasts, but the interior minimum at t 0.24 has contrast negative 0.0064.</desc>';s+=`<rect x="${X(.08)}" y="${top}" width="${X(.4)-X(.08)}" height="${H-top-bottom}" fill="#edf7f3"/>`;for(const v of [0,.04,.08,.12,.16])s+=`<line x1="${left}" x2="${W-right}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e2e8ec"/><text x="${left-10}" y="${Y(v)+4}" text-anchor="end">${v.toFixed(2)}</text>`;s+=`<line x1="${left}" x2="${W-right}" y1="${Y(0)}" y2="${Y(0)}" class="zero"/>`;for(let k=0;k<=5;k++)s+=`<text x="${X(k/5)}" y="${H-bottom+22}" text-anchor="middle">${(k/5).toFixed(1)}</text>`;s+=`<text x="${W/2}" y="${H-8}" text-anchor="middle">Share t allocated to the survivor predicting one</text><text x="${left}" y="14">Risk contrast Δ(t)</text>`;const path=Array.from({length:201},(_,i)=>`${i?'L':'M'}${X(i/200).toFixed(3)},${Y(f(i/200)).toFixed(3)}`).join(' ');s+=`<path d="${path}" fill="none" stroke="#1c405b" stroke-width="2.5"/>`;for(const z of [[.5,'#8051a8','Uniform'],[.8,'#255a9b','Proportional']]){s+=`<line x1="${X(z[0])}" x2="${X(z[0])}" y1="${Y(z[0]===.5?.0105:.072)}" y2="${Y(0)}" stroke="${z[1]}" stroke-dasharray="3 4"/><circle cx="${X(z[0])}" cy="${Y(f(z[0]))}" r="5" fill="${z[1]}"/><text x="${X(z[0])-8}" y="${Y(f(z[0]))-13}" text-anchor="end" style="fill:${z[1]}">${z[2]}</text>`;}s+=`<line x1="${X(t)}" x2="${X(t)}" y1="${top}" y2="${H-bottom}" stroke="#007f78" stroke-opacity=".35"/><circle cx="${X(t)}" cy="${Y(f(t))}" r="6" fill="#007f78" stroke="white" stroke-width="2"/>`;$('analytic-chart').innerHTML=s;$('analytic-readout').textContent=`t = ${t.toFixed(2)}  ·  Δ = ${signed(f(t))}`;$('analytic-description').textContent=`The resulting positive-class probability is ${(0.4+0.5*t).toFixed(3)}. The remaining mixture weights are ${(0.1+0.5*(1-t)).toFixed(3)} and ${(0.4+0.5*t).toFixed(3)}.`;}
function exportSelection(){
 const d=state.dataset,p=state.partition,c=state.source;
 const v=state.verdict;
 const displayedVerdict={kind:state.tau<0&&v.necessity?'all_removals_exceed_required_improvement':v.kind,all_removals_exceed_threshold:v.necessity,retention_necessity:state.tau>=0&&v.necessity,retention_itself_meets_threshold:state.tau>=0,replacement_within_tolerance:v.replacement,unresolved:v.unresolved,reference_model_ambiguity:v.reference_model_ambiguity,declared_absolute_risk_tolerance:state.tau,numerical_margin:v.numerical_margin,robust_minimum_lower:v.robust_minimum_lower,display_label:$('audit-status').textContent,explanation:$('audit-explanation').textContent};
 const payload={dataset:d.id,dataset_doi:d.doi,partition_seed:p.seed,evaluation_n:p.n,source:c.name,source_index:c.source,current_weights:p.weights,source_names:d.views.map(v=>v.name),loss:'one-half Brier',contrast:'removal risk minus current risk',policy_family:'full survivor simplex; redistribute only removed weight',declared_absolute_risk_tolerance:state.tau,tolerance_grid:DATA.tolerance_grid,numerical_decision_margin:DATA.decision_margin,displayed_verdict:displayedVerdict,saved_zero_threshold_classification:zeroClassification(state.audit),complete_recorded_outcomes:c.ranges,partial_audit:state.audit,nominal_audit_event_alpha:DATA.alpha,core_sha256:DATA.core_sha256,input_manifest_sha256:DATA.input_manifest_sha256};
 const blob=new Blob([JSON.stringify(payload,null,2)+'\n'],{type:'application/json'});const url=URL.createObjectURL(blob);const link=document.createElement('a');link.href=url;link.download=`CRAFT_${d.id}_${p.seed}_${c.name}_${Math.round(state.audit.fraction*100)}_${state.audit.repetition+1}_tau_${state.tau}.json`;link.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
}
$('counts').innerHTML=[`${DATA.counts.datasets} recorded datasets`,`${DATA.counts.source_cases} source–partition cases`,`${DATA.counts.audit_masks} verification masks`,`${DATA.counts.source_audits} saved source audits`].map(t=>`<span class="pill">${t}</span>`).join('');
$('build-caption').textContent='Protocol: '+DATA.protocol_date;
$('build-provenance').innerHTML=`Core implementation SHA-256: ${E(DATA.core_sha256)}<br>Input manifest SHA-256: ${E(DATA.input_manifest_sha256)}<br>${DATA.checks.census_prediction_checks} census-family checks and ${DATA.checks.replacement_prediction_checks} reported-policy reconstructions against frozen predictions.<br>Maximum replacement reconstruction discrepancy: ${DATA.checks.maximum_replacement_reconstruction_error.toExponential(3)}.<br>Across saved source audits at τ = 0: ${DATA.counts.decisions.necessity||0} necessity, ${DATA.counts.decisions.replacement||0} replacement, ${DATA.counts.decisions.unresolved||0} unresolved. These counts describe the saved study grid, not independent trials or acceptance probabilities.<br>${DATA.counts.optional_robust_minimum_diagnostics} optional feasible-reference lower diagnostics loaded. Tolerance choices use the declared absolute grid; no complete-outcome risk is used to select them.`;
setOptions($('dataset'),DATA.datasets.map(d=>[d.id,d.name]));
setOptions($('tolerance'),DATA.tolerance_grid.map(t=>[t,`${signed(t)}${t===0?' · no excess risk':''}`]),DATA.default_tolerance);
$('tolerance').addEventListener('change',changeTolerance);$('dataset').addEventListener('change',changeDataset);$('partition').addEventListener('change',changePartition);$('source').addEventListener('change',changeSource);$('fraction').addEventListener('change',renderAudit);$('mask').addEventListener('change',renderAudit);$('analytic-t').addEventListener('input',renderAnalytic);$('export').addEventListener('click',exportSelection);
changeDataset();renderAnalytic();
window.CRAFT_EXPLORER={data:DATA,state,classifyAudit,zeroClassification,setTolerance:function(tau){if(!DATA.tolerance_grid.includes(Number(tau)))throw Error('Tolerance must belong to the declared grid');$('tolerance').value=tau;changeTolerance();},select:function(dataset,seed,source,fraction,mask){$('dataset').value=dataset;changeDataset();$('partition').value=seed;changePartition();$('source').value=source;changeSource();$('fraction').value=fraction;$('mask').value=mask;renderAudit();}};
</script>
</body>
</html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    core_path = root / "research/policy_audit.py"
    core_before = sha256(core_path)
    payload, inputs = build_payload(root)
    embedded = json.dumps(payload, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).replace("<", "\\u003c")
    output = args.output or root / "explorer/CRAFT_Policy_Explorer.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(HTML.replace("__PAYLOAD__", embedded), encoding="utf-8")
    if core_before != sha256(core_path):
        raise RuntimeError("The core implementation changed during the viewer build")
    report = {"artifact": str(output.relative_to(root)), "bytes": output.stat().st_size,
              "artifact_sha256": sha256(output), "counts": payload["counts"],
              "checks": payload["checks"], "core_sha256": core_before,
              "input_manifest_sha256": payload["input_manifest_sha256"],
              "inputs": inputs}
    (root / "results/policy_explorer_build.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: v for k, v in report.items() if k != "inputs"}, indent=2))


if __name__ == "__main__":
    main()
