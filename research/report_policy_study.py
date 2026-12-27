"""Reproduce the policy-study aggregates, manuscript tables, and figures.

Run with the study environment:
    .venv/bin/python research/report_policy_study.py

The three input CSVs and protocol.json are read only. Publication outputs are
created only when every prescribed census case, recorded audit, and independent
simulation cohort is present. Use --check-only to inspect completion without
writing outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import scipy
from scipy.stats import beta


ROOT = Path(__file__).resolve().parents[1]
SOURCE_COUNTS = {"online_shoppers": 4, "iranian_churn": 3}
DATASET_NAMES = {"online_shoppers": "Online Shoppers", "iranian_churn": "Iranian Churn"}
SOURCE_NAMES = {
    "product_browsing": "Product browsing",
    "support_navigation": "Support navigation",
    "page_exit_metrics": "Page exits",
    "session_context": "Session context",
    "usage_activity": "Usage activity",
    "service_issues": "Service issues",
    "account_context": "Account context",
}
COLORS = {
    "positive": "#0072B2", "replacement": "#009E73", "unresolved": "#B3B3B3",
    "both": "#AA4499", "proportional": "#D55E00", "uniform": "#332288",
}
BOOLEAN_COLUMNS = {
    "all_policy_positive", "policy_dependent_sign", "fixed_both_positive",
    "vertices_all_positive", "event_covered", "fixed_intervals_covered",
    "robust_replacement", "certified_policy_dependence", "unresolved",
    "wrong_necessity", "wrong_replacement", "census_all_policy_positive",
    "census_policy_dependent", "menu_positive", "vertex_positive", "invalid_evidence",
}
STATE_COLUMNS = ("all_policy_positive", "robust_replacement", "unresolved")
INPUT_NAMES = ("census_policy_ranges.csv", "recorded_results.csv", "simulation_results.csv")


class ReportInputError(ValueError):
    pass


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_inputs(root):
    paths = [root / "research/protocol.json"] + [root / "results" / x for x in INPUT_NAMES]
    snapshots = {str(p.relative_to(root)): p.read_bytes() for p in paths}
    protocol = json.loads(snapshots["research/protocol.json"])
    frames = {}
    for name in INPUT_NAMES:
        frame = pd.read_csv(io.BytesIO(snapshots["results/" + name]))
        for column in BOOLEAN_COLUMNS.intersection(frame.columns):
            values = frame[column].astype(str).str.lower().map({"true": True, "false": False})
            if values.isna().any():
                raise ReportInputError(f"{name}: invalid or missing boolean in {column}")
            frame[column] = values.astype(bool)
        frames[name] = frame
    return protocol, frames, snapshots


def key_set(frame, columns):
    if frame.duplicated(columns).any():
        raise ReportInputError(f"Duplicated result keys: {columns}")
    return set(frame[columns].itertuples(index=False, name=None))


def validate_inputs(protocol, frames):
    rec = protocol["recorded_data"]
    sim = protocol["simulation"]
    census = frames["census_policy_ranges.csv"]
    recorded = frames["recorded_results.csv"]
    simulation = frames["simulation_results.csv"]
    if set(rec["datasets"]) != set(SOURCE_COUNTS):
        raise ReportInputError("The dataset list does not match this reporting specification.")
    expected_census = {
        (d, s, m, b) for d in rec["datasets"] for s in rec["partition_seeds"]
        for m in range(SOURCE_COUNTS[d]) for b in protocol["restricted_policy_breadths"]
    }
    expected_recorded = {
        (d, s, f, r, m) for d in rec["datasets"] for s in rec["partition_seeds"]
        for f in rec["audit_expected_fractions"]
        for r in range(rec["masks_per_partial_fraction"]) for m in range(SOURCE_COUNTS[d])
    }
    expected_simulation = {
        (g, f, r, m) for g in sim["regimes"] for f in sim["audit_expected_fractions"]
        for r in range(sim["independent_cohorts_per_cell"]) for m in range(sim["sources"])
    }
    observed = {
        "census": key_set(census, ["dataset", "seed", "source", "breadth"]),
        "recorded": key_set(recorded, ["dataset", "seed", "fraction", "repetition", "source"]),
        "simulation": key_set(simulation, ["regime", "fraction", "repetition", "source"]),
    }
    expected = {"census": expected_census, "recorded": expected_recorded,
                "simulation": expected_simulation}
    counts = {
        "census_rows": len(census),
        "census_source_partition_cases": len(census[census.breadth == 1]),
        "recorded_source_rows": len(recorded),
        "recorded_audits": len(recorded.drop_duplicates(["dataset", "seed", "fraction", "repetition"])),
        "simulation_source_rows": len(simulation),
        "simulation_cohorts": len(simulation.drop_duplicates(["regime", "fraction", "repetition"])),
    }
    missing = {name: len(expected[name] - observed[name]) for name in expected}
    extra = {name: len(observed[name] - expected[name]) for name in expected}
    if any(extra.values()):
        raise ReportInputError(f"Unexpected result keys: {extra}")
    complete = not any(missing.values())
    status = {"complete": complete, "counts": counts, "missing_source_case_keys": missing}
    if not complete:
        return status
    if counts != {
        "census_rows": 175, "census_source_partition_cases": 35,
        "recorded_source_rows": 700, "recorded_audits": 200,
        "simulation_source_rows": 1200, "simulation_cohorts": 300,
    }:
        raise ReportInputError("The full protocol differs from the declared final reporting counts.")

    tol = protocol["numerics"]["sign_tolerance"]
    if not np.isfinite(census[["minimum", "minimum_lower", "maximum"]].to_numpy()).all():
        raise ReportInputError("Nonfinite census extrema.")
    if (census.minimum_lower > census.minimum + 1e-9).any():
        raise ReportInputError("A census lower bound exceeds its feasible minimum.")
    if (census.minimum > census.maximum + 1e-9).any():
        raise ReportInputError("A census minimum exceeds its maximum.")
    checks = {
        "all_policy_positive": census.minimum_lower > tol,
        "policy_dependent_sign": (census.minimum < -tol) & (census.maximum > tol),
        "fixed_both_positive": census[["proportional", "uniform"]].min(axis=1) > tol,
        "vertices_all_positive": census.vertex_values.map(lambda s: min(json.loads(s)) > tol),
    }
    for name, result in checks.items():
        if not (census[name] == result).all():
            raise ReportInputError(f"Census flag disagrees with values: {name}")
    for name, frame in (("recorded", recorded), ("simulation", simulation)):
        if (frame.all_policy_positive & frame.robust_replacement).any():
            raise ReportInputError(f"{name}: conflicting necessity and replacement certificates.")
        expected_flags = {
            "all_policy_positive": (frame.lower_all_policy > tol) & ~frame.invalid_evidence,
            "robust_replacement": (frame.replacement_upper < -tol) & ~frame.invalid_evidence,
            "unresolved": ~(frame.all_policy_positive | frame.robust_replacement),
            "wrong_necessity": frame.all_policy_positive & (frame.census_minimum <= 0),
            "wrong_replacement": frame.robust_replacement & (frame.replacement_actual > 0),
            "certified_policy_dependence": (
                frame[["fixed_proportional_lower", "fixed_uniform_lower"]].max(axis=1) > tol
            ) & frame.robust_replacement,
        }
        for column, result in expected_flags.items():
            if not (frame[column] == result).all():
                raise ReportInputError(f"{name}: flag disagrees with values: {column}")
    full = census[census.breadth == 1][["dataset", "seed", "source", "minimum", "maximum"]]
    joined = recorded.merge(full, on=["dataset", "seed", "source"], validate="many_to_one")
    if not (np.allclose(joined.minimum, joined.census_minimum, atol=1e-9, rtol=0)
            and np.allclose(joined.maximum, joined.census_maximum, atol=1e-9, rtol=0)):
        raise ReportInputError("Recorded audits disagree with the complete-reference census.")
    if simulation.cohort_seed.nunique() != 300:
        raise ReportInputError("Simulation cohort seeds are not unique across the full design.")
    return status


def extend_census(census, tol):
    result = census.copy()
    result["all_policy_negative"] = result.maximum < -tol
    result["sign_ambiguous"] = (result.minimum < -tol) & (result.maximum > tol)
    result["near_zero_or_unresolved"] = ~(
        result.all_policy_positive | result.all_policy_negative | result.sign_ambiguous
    )
    result["two_rule_minimum"] = result[["proportional", "uniform"]].min(axis=1)
    result["two_rule_gap"] = result.two_rule_minimum - result.minimum
    result["fixed_positive_with_improving_policy"] = result.fixed_both_positive & (result.minimum < -tol)
    result["vertices_positive_with_improving_policy"] = result.vertices_all_positive & (result.minimum < -tol)
    result["two_rule_sign_disagreement"] = (
        (result.proportional > tol) & (result.uniform < -tol)
    ) | ((result.uniform > tol) & (result.proportional < -tol))
    result["range_width"] = result.maximum - result.minimum
    return result


def census_aggregate(frame, metadata):
    columns = [
        "all_policy_positive", "all_policy_negative", "sign_ambiguous",
        "near_zero_or_unresolved", "fixed_both_positive", "vertices_all_positive",
        "fixed_positive_with_improving_policy", "vertices_positive_with_improving_policy",
        "two_rule_sign_disagreement",
    ]
    row = dict(metadata, source_partition_cases=len(frame))
    for column in columns:
        row[column + "_n"] = int(frame[column].sum())
        row[column + "_share"] = float(frame[column].mean())
    row.update(
        minimum_median=float(frame.minimum.median()),
        maximum_median=float(frame.maximum.median()),
        range_width_median=float(frame.range_width.median()),
        range_width_mean=float(frame.range_width.mean()),
        two_rule_gap_median=float(frame.two_rule_gap.median()),
        two_rule_gap_max=float(frame.two_rule_gap.max()),
        largest_census_qp_gap=float(frame.minimum_gap.max()),
    )
    return row


def source_aggregate(frame, metadata, tol):
    row = dict(metadata, source_evaluations=len(frame))
    for column in list(STATE_COLUMNS) + [
        "certified_policy_dependence", "menu_positive", "vertex_positive",
        "invalid_evidence", "wrong_necessity", "wrong_replacement",
    ]:
        row[column + "_n"] = int(frame[column].sum())
        row[column + "_share"] = float(frame[column].mean())
    row["menu_positive_with_improving_policy_n"] = int(
        (frame.menu_positive & (frame.census_minimum < -tol)).sum()
    )
    row["vertices_positive_with_improving_policy_n"] = int(
        (frame.vertex_positive & (frame.census_minimum < -tol)).sum()
    )
    row["necessity_seconds_median"] = float(frame.seconds_necessity.median())
    row["replacement_seconds_median"] = float(frame.seconds_replacement.median())
    row["necessity_splits_median"] = float(frame.lower_splits.median())
    row["necessity_splits_max"] = int(frame.lower_splits.max())
    row["necessity_gap_median"] = float(frame.lower_gap.median())
    row["necessity_gap_max"] = float(frame.lower_gap.max())
    row["point_queries_median"] = float(frame.point_queries.median())
    return row


def collapse_cohorts(frame, group_columns):
    rows = []
    for key, group in frame.groupby(group_columns, sort=True, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_columns, key))
        shared = ["n", "n_verified", "mask_seed", "event_covered"]
        if "cohort_seed" in group:
            shared.append("cohort_seed")
        for field in shared:
            if group[field].nunique(dropna=False) != 1:
                raise ReportInputError(f"Inconsistent cohort field {field} at {key}")
            row[field] = group[field].iloc[0]
        row.update(
            source_evaluations=len(group),
            realised_verification_fraction=float(group.n_verified.iloc[0] / group.n.iloc[0]),
            all_fixed_intervals_covered=bool(group.fixed_intervals_covered.all()),
            any_false_necessity=bool(group.wrong_necessity.any()),
            any_false_replacement=bool(group.wrong_replacement.any()),
            any_false_certificate=bool((group.wrong_necessity | group.wrong_replacement).any()),
            any_invalid_evidence=bool(group.invalid_evidence.any()),
            any_necessity_certificate=bool(group.all_policy_positive.any()),
            any_replacement_certificate=bool(group.robust_replacement.any()),
            any_opposite_policy_signs=bool(group.certified_policy_dependence.any()),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def add_audit_descriptives(row, cohorts):
    row.update(
        audits=len(cohorts),
        realised_verification_fraction_mean=float(cohorts.realised_verification_fraction.mean()),
        realised_verification_fraction_min=float(cohorts.realised_verification_fraction.min()),
        realised_verification_fraction_max=float(cohorts.realised_verification_fraction.max()),
        event_covered_audits=int(cohorts.event_covered.sum()),
        any_false_certificate_audits=int(cohorts.any_false_certificate.sum()),
        any_invalid_evidence_audits=int(cohorts.any_invalid_evidence.sum()),
    )
    return row


def clopper_pearson(successes, trials, confidence=0.95):
    """Two-sided equal-tailed exact binomial confidence limits."""
    if not 0 <= successes <= trials or trials <= 0:
        raise ValueError("Invalid binomial count.")
    tail = (1 - confidence) / 2
    lower = 0.0 if successes == 0 else float(beta.ppf(tail, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(1 - tail, successes + 1, trials - successes))
    return lower, upper


def simulation_events(cohorts):
    event_names = [
        "event_covered", "all_fixed_intervals_covered", "any_false_certificate",
        "any_false_necessity", "any_false_replacement", "any_invalid_evidence",
    ]
    groups = [({"scope": "overall", "regime": "all", "fraction": "all"}, cohorts)]
    groups += [
        ({"scope": "cell", "regime": key[0], "fraction": float(key[1])}, part)
        for key, part in cohorts.groupby(["regime", "fraction"], sort=True)
    ]
    rows = []
    for metadata, group in groups:
        for event in event_names:
            count, n = int(group[event].sum()), len(group)
            if metadata["scope"] == "cell":
                lo, hi = clopper_pearson(count, n)
                method = "two-sided equal-tailed Clopper-Pearson within homogeneous cell"
            else:
                lo, hi = None, None
                method = "descriptive pooled rate across prespecified heterogeneous cells"
            # With independent indicators having possibly different event
            # probabilities p_i, AM-GM gives P(no events) = product(1-p_i)
            # <= (1-mean(p_i))**n. Inverting at alpha=.05 bounds the average
            # event probability when the observed event count is zero.
            zero_upper = None
            if metadata["scope"] == "overall" and event.startswith("any_false_") and count == 0:
                zero_upper = float(-np.expm1(np.log(0.05) / n))
            rows.append(dict(metadata, event=event, cohorts=n, count=count, rate=count / n,
                             interval_method=method, confidence=0.95,
                             cp_lower=lo, cp_upper=hi,
                             zero_event_average_probability_upper_onesided=zero_upper))
    return pd.DataFrame(rows)


def aggregate(protocol, frames):
    tol = protocol["numerics"]["sign_tolerance"]
    census = extend_census(frames["census_policy_ranges.csv"], tol)
    full = census[census.breadth == 1].copy().sort_values(["dataset", "source", "seed"])
    csum = [census_aggregate(g, {"dataset": d}) for d, g in full.groupby("dataset", sort=True)]
    csum.append(census_aggregate(full, {"dataset": "all"}))
    breadth_rows = []
    for (dataset, breadth), group in census.groupby(["dataset", "breadth"], sort=True):
        row = census_aggregate(group, {"dataset": dataset, "breadth": float(breadth)})
        # A uniform removal policy need not belong to a restricted family.
        # Fixed-menu comparisons are therefore reported only at full breadth.
        for column in list(row):
            if breadth < 1 and (column.startswith("two_rule") or column.startswith("fixed_")):
                row[column] = None
        breadth_rows.append(row)
    recorded = frames["recorded_results.csv"]
    simulation = frames["simulation_results.csv"]
    rec_cohorts = collapse_cohorts(recorded, ["dataset", "seed", "fraction", "repetition"])
    sim_cohorts = collapse_cohorts(simulation, ["regime", "fraction", "repetition"])
    rec_cells = []
    for (dataset, fraction), group in recorded.groupby(["dataset", "fraction"], sort=True):
        cg = rec_cohorts[(rec_cohorts.dataset == dataset) & (rec_cohorts.fraction == fraction)]
        row = source_aggregate(group, {"dataset": dataset, "fraction": float(fraction)}, tol)
        rec_cells.append(add_audit_descriptives(row, cg))
    rec_summary = [
        add_audit_descriptives(
            source_aggregate(g, {"dataset": d}, tol), rec_cohorts[rec_cohorts.dataset == d]
        ) for d, g in recorded.groupby("dataset", sort=True)
    ]
    rec_summary.append(add_audit_descriptives(
        source_aggregate(recorded, {"dataset": "all"}, tol), rec_cohorts
    ))
    rec_sources = [
        source_aggregate(g, {"dataset": k[0], "fraction": float(k[1]), "source": int(k[2])}, tol)
        for k, g in recorded.groupby(["dataset", "fraction", "source"], sort=True)
    ]
    sim_sources = [
        source_aggregate(g, {"regime": k[0], "fraction": float(k[1])}, tol)
        for k, g in simulation.groupby(["regime", "fraction"], sort=True)
    ]
    sim_sources.append(source_aggregate(simulation, {"regime": "all", "fraction": "all"}, tol))
    return {
        "census_source_cases": full,
        "census_summary": pd.DataFrame(csum),
        "census_by_breadth": pd.DataFrame(breadth_rows),
        "recorded_cohorts": rec_cohorts,
        "recorded_by_dataset_fraction": pd.DataFrame(rec_cells),
        "recorded_by_dataset": pd.DataFrame(rec_summary),
        "recorded_by_source": pd.DataFrame(rec_sources),
        "simulation_cohorts": sim_cohorts,
        "simulation_source_summary": pd.DataFrame(sim_sources),
        "simulation_family_summary": simulation_events(sim_cohorts),
    }


def tex_escape(value):
    return str(value).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def write_table(path, caption, label, headers, rows, align=None):
    if align is None:
        align = "l" + "r" * (len(headers) - 1)
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{" + caption + "}", r"\label{" + label + "}",
        r"\begin{tabular}{" + align + "}", r"\toprule",
        " & ".join(headers) + r" \\", r"\midrule",
    ]
    lines += [" & ".join(map(str, row)) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines))


def tables(stage, data):
    out = stage / "manuscript/tables"
    out.mkdir(parents=True)
    rows = []
    for _, row in data["census_summary"].iterrows():
        rows.append([
            DATASET_NAMES.get(row.dataset, "Combined"), int(row.source_partition_cases),
            int(row.all_policy_positive_n), int(row.sign_ambiguous_n),
            int(row.fixed_both_positive_n), int(row.fixed_positive_with_improving_policy_n),
            int(row.vertices_all_positive_n), int(row.vertices_positive_with_improving_policy_n),
        ])
    write_table(
        out / "tab_census_comparison.tex",
        r"Complete-reference analysis of the full redistribution simplex. Cases are source--partition pairs. "
        r"Menu positivity means that both proportional and uniform redistribution increase loss. "
        r"The following column counts those positive-menu cases with an improving policy in the full simplex. "
        r"The final pair gives the analogous vertex-only comparison. Counts describe the recorded partitions.",
        "tab:census_comparison",
        ["Dataset", "Cases", r"\shortstack{All-policy\\positive}", r"\shortstack{Both\\signs}",
         r"\shortstack{Menu\\positive}", r"\shortstack{With\\improvement}",
         r"\shortstack{Vertices\\positive}", r"\shortstack{With\\improvement}"], rows,
    )
    rows = []
    for _, row in data["recorded_by_dataset_fraction"].iterrows():
        rows.append([
            DATASET_NAMES[row.dataset], f"{row.fraction:.2f}", int(row.audits),
            int(row.source_evaluations), int(row.all_policy_positive_n),
            int(row.robust_replacement_n), int(row.unresolved_n),
            int(row.certified_policy_dependence_n),
        ])
    write_table(
        out / "tab_recorded_certificates.tex",
        r"Selective-verification certificate counts. The fraction is the expected verification fraction. "
        r"Necessity, replacement, and unresolved partition the source evaluations. Opposite signs denotes "
        r"a certified positive fixed-policy contrast and a certified negative replacement contrast; "
        r"it is a subset of replacement. The audit masks are repeated within overlapping recorded partitions, "
        r"so these counts do not constitute independent population samples.",
        "tab:recorded_certificates",
        ["Dataset", "Fraction", "Audits", r"\shortstack{Source\\evaluations}", "Necessity",
         "Replacement", "Unresolved", r"\shortstack{Opposite\\signs}"], rows,
    )
    names = {
        "event_covered": "Reference event covered",
        "all_fixed_intervals_covered": "All fixed-policy intervals covered",
        "any_false_certificate": "Any false certificate",
        "any_false_necessity": "Any false necessity certificate",
        "any_false_replacement": "Any false replacement certificate",
        "any_invalid_evidence": "Any invalid evidence flag",
    }
    family = data["simulation_family_summary"]
    rows = []
    for _, row in family[family.scope == "overall"].iterrows():
        rows.append([
            names[row.event], f"{int(row['count'])}/{int(row.cohorts)}",
            f"{100 * row.rate:.2f}",
        ])
    write_table(
        out / "tab_simulation_family.tex",
        r"Simulation coverage and errors at the independent-cohort level. A false-certificate event occurs "
        r"if any source in the cohort receives a false necessity or replacement certificate. "
        r"The denominator is the number of regenerated cohorts, not the number of source evaluations. "
        r"Pooled rates are descriptive because the declared simulation cells have different data-generating "
        r"distributions; binomial intervals are reported within cells in Table~\ref{tab:simulation_cells}.",
        "tab:simulation_family", ["Event", "Cohorts", r"Rate (\%)"], rows,
    )
    rows = []
    for (regime, fraction), group in family[family.scope == "cell"].groupby(["regime", "fraction"], sort=True):
        coverage = group[group.event == "event_covered"].iloc[0]
        errors = group[group.event == "any_false_certificate"].iloc[0]
        rows.append([
            regime.capitalize(), f"{float(fraction):.2f}", int(coverage.cohorts),
            int(coverage["count"]), f"[{100 * coverage.cp_lower:.2f}, {100 * coverage.cp_upper:.2f}]",
            int(errors["count"]), f"[{100 * errors.cp_lower:.2f}, {100 * errors.cp_upper:.2f}]",
        ])
    write_table(
        out / "tab_simulation_cells.tex",
        r"Simulation reference-event coverage and family false-certificate counts within each homogeneous "
        r"regime--fraction cell. Intervals are two-sided equal-tailed 95\% Clopper--Pearson intervals "
        r"for the corresponding cohort-level probability. A cohort contributes once to each event.",
        "tab:simulation_cells",
        ["Regime", "Fraction", "Cohorts", r"\shortstack{Event\\covered}",
         r"\shortstack{95\% interval\\(\%)}", r"\shortstack{Any false\\certificate}",
         r"\shortstack{95\% interval\\(\%)}"], rows,
    )
    rows = []
    for _, row in data["census_by_breadth"].iterrows():
        rows.append([
            DATASET_NAMES[row.dataset], f"{row.breadth:.2f}", int(row.source_partition_cases),
            int(row.all_policy_positive_n), int(row.sign_ambiguous_n),
            int(row.all_policy_negative_n), f"{row.range_width_median:.6f}",
        ])
    write_table(
        out / "tab_policy_breadth.tex",
        r"Effect of redistribution-family breadth in the complete-reference analysis. The family contracts "
        r"toward proportional redistribution as breadth decreases to zero. Each row for a dataset evaluates "
        r"the same source--partition cases. Range width is the maximum minus the minimum loss contrast.",
        "tab:policy_breadth",
        ["Dataset", "Breadth", "Cases", r"\shortstack{All\\positive}", r"\shortstack{Both\\signs}",
         r"\shortstack{All\\negative}", r"\shortstack{Median\\range width}"], rows,
    )


def configure_figures():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 14, "axes.titlesize": 15,
        "axes.labelsize": 14, "axes.titleweight": "normal", "axes.labelweight": "normal",
        "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 220,
        "axes.unicode_minus": True,
    })


def save_figure(fig, folder, name, title):
    fig.savefig(folder / (name + ".pdf"), bbox_inches="tight",
                metadata={"Title": title, "Author": "", "Creator": "Matplotlib",
                          "CreationDate": None, "ModDate": None})
    fig.savefig(folder / (name + ".png"), bbox_inches="tight")
    plt.close(fig)


def analytic_figure(folder):
    # This figure is placed at 90% of a 160 mm manuscript text width.
    with plt.rc_context({"font.size": 10.5, "axes.titlesize": 11,
                         "axes.labelsize": 10.5, "xtick.labelsize": 10.5,
                         "ytick.labelsize": 10.5, "legend.fontsize": 10.5}):
        return _analytic_figure_at_print_size(folder)


def _analytic_figure_at_print_size(folder):
    function = lambda t: 0.25 * t ** 2 - 0.12 * t + 0.008
    t = np.linspace(0, 1, 1001)
    points = np.array([0, 0.24, 0.5, 0.8, 1])
    kinds = ["vertex", "interior minimum", "fixed rule", "fixed rule", "vertex"]
    curve = pd.DataFrame({"redistribution_t": t, "loss_contrast": function(t)})
    point_frame = pd.DataFrame({"redistribution_t": points, "loss_contrast": function(points), "role": kinds})
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 3.25), gridspec_kw={"width_ratios": [1.1, 1]})
    for ax in axes:
        ax.plot(t, function(t), color="#222222", lw=1.6)
        ax.axhline(0, color="#777777", lw=0.8)
        ax.fill_between(t, function(t), 0, where=function(t) < 0,
                        color=COLORS["replacement"], alpha=0.17)
        ax.scatter([0, 1], function(np.array([0, 1])), marker="s", s=34, color=COLORS["positive"], zorder=4)
        ax.scatter([0.5, 0.8], function(np.array([0.5, 0.8])), marker="o", s=34,
                   facecolors="white", edgecolors=COLORS["proportional"], linewidths=1.4, zorder=4)
        ax.scatter([0.24], [function(0.24)], marker="D", s=32, color=COLORS["replacement"], zorder=5)
        ax.set_xlabel("Redistribution weight t")
        ax.set_ylabel("Change in half-Brier risk")
        ax.grid(axis="y", alpha=0.16)
    axes[0].set(xlim=(-0.025, 1.025), ylim=(-0.014, 0.151), title="Full policy interval")
    axes[1].set(xlim=(-0.015, 0.535), ylim=(-0.009, 0.0145), title="Interior improvement")
    axes[1].set_xticks([0, 0.08, 0.24, 0.4, 0.5], ["0", ".08", ".24", ".40", ".50"])
    axes[1].annotate("Minimum\n−0.0064", xy=(0.24, function(0.24)), xytext=(0.24, 0.0075),
                     arrowprops={"arrowstyle": "-", "color": "#444444"}, fontsize=10.5,
                     ha="center", va="bottom")
    handles = [
        Line2D([], [], color="#222222", label=r"$0.25t^2-0.12t+0.008$"),
        Line2D([], [], color=COLORS["positive"], marker="s", lw=0, label="Vertices"),
        Line2D([], [], color=COLORS["proportional"], marker="o", markerfacecolor="white", lw=0,
               label="Fixed rules (t = 0.5, 0.8)"),
        Line2D([], [], color=COLORS["replacement"], marker="D", lw=0, label="Interior minimum"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.015),
               columnspacing=1.1, handlelength=1.6, handletextpad=0.55)
    fig.tight_layout(rect=(0, 0.18, 1, 1), w_pad=1.0)
    save_figure(fig, folder, "fig_analytic_policy_curve", "Constructed 100-unit policy example")
    return curve, point_frame


def census_figure(folder, data, protocol):
    # Group names appear once per block so the 35 ranges retain readable type
    # at journal text width without requiring an excessively tall figure.
    with plt.rc_context({"font.size": 11, "axes.titlesize": 11.5,
                         "axes.labelsize": 11, "xtick.labelsize": 11,
                         "ytick.labelsize": 11, "legend.fontsize": 11}):
        return _census_figure_at_print_size(folder, data, protocol)


def _census_figure_at_print_size(folder, data, protocol):
    full = data["census_source_cases"]
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 4.95))
    datasets = protocol["recorded_data"]["datasets"]
    partitions = {seed: i + 1 for i, seed in enumerate(protocol["recorded_data"]["partition_seeds"])}
    for ax, dataset in zip(axes, datasets):
        frame = full[full.dataset == dataset].sort_values(["source", "seed"]).reset_index(drop=True)
        y = np.arange(len(frame))
        for i, row in frame.iterrows():
            color = COLORS["both"] if row.sign_ambiguous else (
                COLORS["positive"] if row.all_policy_positive else (
                    COLORS["replacement"] if row.all_policy_negative else COLORS["unresolved"]
                )
            )
            ax.hlines(i, row.minimum, row.maximum, color=color, lw=1.7, zorder=2)
            ax.plot([row.minimum, row.maximum], [i, i], "|", color=color, ms=5, zorder=2)
        ax.scatter(frame.proportional, y, marker="o", s=18, facecolors="white",
                   edgecolors=COLORS["proportional"], linewidths=1.2, zorder=4)
        ax.scatter(frame.uniform, y, marker="D", s=15, facecolors="white",
                   edgecolors=COLORS["uniform"], linewidths=1.0, zorder=4)
        labels = [f"P{partitions[row.seed]}" for _, row in frame.iterrows()]
        ax.set_yticks(y, labels)
        for _, group in frame.groupby("source", sort=True):
            source_name = SOURCE_NAMES.get(group.iloc[0].source_name, group.iloc[0].source_name)
            ax.text(-0.19, float(np.mean(group.index)), source_name.replace(" ", "\n", 1),
                    transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=11,
                    linespacing=1.1, clip_on=False)
        ax.invert_yaxis()
        ax.axvline(0, color="#666666", lw=0.8, zorder=1)
        for separator in np.arange(4.5, len(frame), 5):
            ax.axhline(separator, color="#EEEEEE", lw=0.8, zorder=0)
        ax.set(title=DATASET_NAMES[dataset], xlabel="Change in half-Brier risk")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3), useMathText=True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.xaxis.labelpad = 14
        ax.grid(axis="x", alpha=0.12)
        ax.margins(x=0.08)
    handles = [
        Line2D([], [], color=COLORS["positive"], lw=2, label="All policies positive"),
        Line2D([], [], color=COLORS["replacement"], lw=2, label="All policies negative"),
        Line2D([], [], color=COLORS["both"], lw=2, label="Both signs"),
        Line2D([], [], color=COLORS["proportional"], marker="o", markerfacecolor="white", lw=0,
               label="Proportional"),
        Line2D([], [], color=COLORS["uniform"], marker="D", markerfacecolor="white", lw=0, label="Uniform"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.0, handlelength=1.5, handletextpad=0.45)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.93, bottom=0.23, wspace=0.88)
    save_figure(fig, folder, "fig_census_policy_ranges", "Source-level policy ranges with complete references")


def certificates_figure(folder, data, protocol):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.5))
    frame = data["recorded_by_dataset_fraction"]
    specs = [
        ("all_policy_positive_n", "Necessity", COLORS["positive"]),
        ("robust_replacement_n", "Replacement", COLORS["replacement"]),
        ("unresolved_n", "Unresolved", COLORS["unresolved"]),
    ]
    for ax, dataset in zip(axes, protocol["recorded_data"]["datasets"]):
        part = frame[frame.dataset == dataset].sort_values("fraction")
        x = np.arange(len(part))
        bottom = np.zeros(len(part))
        for column, label, color in specs:
            vals = part[column].to_numpy()
            ax.bar(x, vals, bottom=bottom, color=color, width=0.64, label=label)
            for xx, yy, base in zip(x, vals, bottom):
                if yy >= 5:
                    ax.text(xx, base + yy / 2, str(int(yy)), ha="center", va="center",
                            color="white" if label != "Unresolved" else "#222222", fontsize=12)
            bottom += vals
        signs = part.certified_policy_dependence_n.to_numpy()
        ax.plot(x, signs, color="#222222", marker="D", ms=4, lw=0.9, linestyle="--")
        for xx, yy in zip(x, signs):
            if yy:
                ax.annotate(str(int(yy)), xy=(xx, yy), xytext=(0, 6), textcoords="offset points",
                            ha="center", fontsize=12)
        ax.set_xticks(x, [f"{value:.2f}" for value in part.fraction])
        ax.set(title=DATASET_NAMES[dataset], xlabel="Expected verification fraction",
               ylabel="Source evaluations", ylim=(0, float(bottom.max()) * 1.07))
    handles = [Patch(color=color, label=label) for _, label, color in specs]
    handles.append(Line2D([], [], color="#222222", marker="D", linestyle="--",
                          label="Opposite signs (subset)"))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=2.0)
    save_figure(fig, folder, "fig_recorded_certificates", "Selective-verification certificate counts")


def breadth_figure(folder, data, protocol):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.1))
    frame = data["census_by_breadth"]
    specs = [
        ("all_policy_positive_n", "All policies positive", COLORS["positive"], "o"),
        ("sign_ambiguous_n", "Both signs", COLORS["both"], "D"),
        ("all_policy_negative_n", "All policies negative", COLORS["replacement"], "s"),
    ]
    for ax, dataset in zip(axes, protocol["recorded_data"]["datasets"]):
        part = frame[frame.dataset == dataset].sort_values("breadth")
        for column, label, color, marker in specs:
            ax.plot(part.breadth, part[column], marker=marker, ms=4.5, color=color, label=label)
        ax.set(title=DATASET_NAMES[dataset], xlabel="Policy-family breadth",
               ylabel="Source–partition cases", xticks=protocol["restricted_policy_breadths"],
               ylim=(-0.5, float(part.source_partition_cases.max()) + 1))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=2)
    save_figure(fig, folder, "fig_policy_breadth", "Policy breadth and complete-reference claim direction")


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=15))


def summary_object(protocol, data, status, snapshots, generated_files):
    family = data["simulation_family_summary"]
    return {
        "schema_version": 1,
        "protocol_date": protocol["protocol_date"],
        "counts": status["counts"],
        "input_sha256": {name: sha256(value) for name, value in snapshots.items()},
        "report_source_sha256": sha256(Path(__file__).read_bytes()),
        "software": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "census": {
            "unit": "source-partition pair; each pair appears at every declared breadth",
            "by_dataset": records(data["census_summary"]),
            "by_breadth": records(data["census_by_breadth"]),
            "fixed_menu_comparison_domain": "Full simplex only; uniform policy may be outside restricted families",
        },
        "recorded": {
            "interpretation": protocol["reporting"]["recorded_uncertainty"],
            "population_confidence_intervals": "None",
            "by_dataset": records(data["recorded_by_dataset"]),
            "by_dataset_fraction": records(data["recorded_by_dataset_fraction"]),
        },
        "simulation": {
            "independent_unit": "Regenerated cohort; all source results within a cohort form one family",
            "cohort_denominator": len(data["simulation_cohorts"]),
            "source_denominator_for_descriptive_output_shares": int(data["simulation_source_summary"].query("regime == 'all'").source_evaluations.iloc[0]),
            "interval_method": "Two-sided equal-tailed 95% Clopper-Pearson binomial intervals within each homogeneous regime-by-fraction cell only",
            "interval_scope": "Each prespecified 50-cohort cell; pooled rates across heterogeneous cells are descriptive",
            "zero_false_event_bound": {
                "scope": "Average family false-certificate probability of the declared independent heterogeneous simulation mix",
                "method": "One-sided 95% upper bound 1-alpha**(1/n) when zero events are observed; product inequality and AM-GM",
                "alpha": 0.05,
                "note": "Not a claim about a new population or individual source evaluations",
            },
            "family_overall": records(family[family.scope == "overall"]),
            "family_by_cell": records(family[family.scope == "cell"]),
            "source_output_counts": records(data["simulation_source_summary"]),
        },
        "analytic_example": {
            "cohort_size": 100, "contrast_polynomial_coefficients_descending": [0.25, -0.12, 0.008],
            "reported_points": [0.0, 0.24, 0.5, 0.8, 1.0], "minimizer": 0.24,
            "minimum": -0.0064, "zero_crossings": [0.08, 0.4],
            "role": "Constructed analytical example, separate from recorded and simulation counts",
        },
        "generated_files": sorted(generated_files + ["results/report_summary.json"]),
    }


def build_report(root, protocol, data, status, snapshots):
    with tempfile.TemporaryDirectory(prefix=".policy-report-", dir=root) as temp:
        stage = Path(temp)
        (stage / "results").mkdir()
        for name, frame in data.items():
            frame.to_csv(stage / "results" / (name + ".csv"), index=False, float_format="%.15g")
        tables(stage, data)
        figure_dir = stage / "figures"
        figure_dir.mkdir()
        configure_figures()
        curve, points = analytic_figure(figure_dir)
        curve.to_csv(stage / "results/analytic_policy_curve.csv", index=False, float_format="%.15g")
        points.to_csv(stage / "results/analytic_policy_points.csv", index=False, float_format="%.15g")
        census_figure(figure_dir, data, protocol)
        certificates_figure(figure_dir, data, protocol)
        breadth_figure(figure_dir, data, protocol)
        outputs = sorted(str(path.relative_to(stage)) for path in stage.rglob("*") if path.is_file())
        summary = summary_object(protocol, data, status, snapshots, outputs)
        (stage / "results/report_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        for name, original in snapshots.items():
            if (root / name).read_bytes() != original:
                raise ReportInputError(f"Input changed during reporting: {name}")
        # The reporting summary is distinct from the experiment runner's summary.
        # It is committed last and is the completion marker for these outputs.
        for name in outputs + ["results/report_summary.json"]:
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage / name, destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        protocol, frames, snapshots = load_inputs(args.root)
        status = validate_inputs(protocol, frames)
        if args.check_only or not status["complete"]:
            print(json.dumps(status, indent=2))
            return 0 if status["complete"] else 2
        data = aggregate(protocol, frames)
        summary = build_report(args.root, protocol, data, status, snapshots)
        print(json.dumps({
            "status": "complete", "counts": summary["counts"],
            "generated_files": summary["generated_files"],
        }, indent=2))
        return 0
    except (ReportInputError, FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        print(json.dumps({"status": "not_published", "reason": str(error)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
