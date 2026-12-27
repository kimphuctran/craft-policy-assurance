#!/usr/bin/env python3
"""Prepare frozen information-view predictions for retrospective source comparisons.

Each source is an authored, disjoint column group from one public table. It is not
an independently collected sensor or organization. Hyperparameters and groups are
fixed below. Evaluation labels are used for stratified partitioning and storage,
never for fitting a model or selecting fusion weights. No removal analysis occurs
in this program.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from threadpoolctl import threadpool_limits


DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "new_benchmarks"
SEEDS = [27101, 27102, 27103, 27104, 27105]
MODEL_SETTINGS = dict(
    learning_rate=0.05,
    max_iter=100,
    max_leaf_nodes=15,
    min_samples_leaf=30,
    l2_regularization=1.0,
    max_bins=255,
    early_stopping=False,
    class_weight=None,
)
UNIFORM_MIX = 0.20

SPECS = {
    "online_shoppers": {
        "title": "Online Shoppers Purchasing Intention Dataset",
        "uci_id": 468,
        "landing_url": "https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset",
        "download_url": "https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip",
        "archive_member": "online_shoppers_intention.csv",
        "raw_name": "online_shoppers_intention.csv",
        "archive_sha256": "2972e6184d3ad7beaaa831d9fc2b059dc3ee29df69d1ec593c466a5cd8485d14",
        "csv_sha256": "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9",
        "doi": "10.24432/C5F88Q",
        "citation": "Sakar, C. and Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository. doi:10.24432/C5F88Q.",
        "rows": 12330,
        "target": "Revenue",
        "positive_label": "purchase",
        "excluded": {
            "PageValues": "Transaction-derived page valuation; excluded to avoid outcome-derived information with unverifiable construction timing.",
            "Revenue": "Outcome, never an input.",
        },
        "groups": [
            {"name": "product_browsing", "numeric": ["ProductRelated", "ProductRelated_Duration"], "categorical": []},
            {"name": "support_navigation", "numeric": ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration"], "categorical": []},
            {"name": "page_exit_metrics", "numeric": ["BounceRates", "ExitRates"], "categorical": []},
            {"name": "session_context", "numeric": ["SpecialDay"], "categorical": ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"]},
        ],
        "setting": "Retrospective purchase-outcome prediction from four disjoint views of a website-session archive.",
        "limitations": [
            "These views are authored partitions of one table, not independently acquired information sources.",
            "UCI describes one session per user over one year; released rows have no user identifier with which to verify that claim independently.",
            "No within-session event times or full dates are supplied. Counts and durations may summarize completed sessions. No real-time pre-purchase prediction claim is made.",
            "The historical construction windows of BounceRates and ExitRates cannot be independently established from this file.",
            "Month is a categorical predictor, not evidence that the file can reconstruct chronological deployment.",
            "Repeated retained predictor profiles stay in one partition. Equal profiles cannot be resolved into people without identifiers, so no rows are deleted.",
        ],
    },
    "iranian_churn": {
        "title": "Iranian Churn",
        "uci_id": 563,
        "landing_url": "https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset",
        "download_url": "https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip",
        "archive_member": "Customer Churn.csv",
        "raw_name": "customer_churn.csv",
        "archive_sha256": "696c3a1812267980751f30d19193a1b430ac4ad76172bb089e664c96813ead66",
        "csv_sha256": "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1",
        "doi": "10.24432/C5JW3Z",
        "citation": "Iranian Churn (2020). UCI Machine Learning Repository. doi:10.24432/C5JW3Z.",
        "rows": 3150,
        "target": "Churn",
        "positive_label": "churn",
        "excluded": {
            "Customer Value": "Calculated value with insufficient construction detail; excluded conservatively, not asserted to be proven label leakage.",
            "Status": "Active/non-active service state; omitted conservatively to avoid reliance on a close outcome proxy. UCI describes all inputs as months 1-9.",
            "Age Group": "Redundant age encoding; retain numeric Age in account_context only.",
            "Churn": "Outcome, never an input.",
        },
        "groups": [
            {"name": "usage_activity", "numeric": ["Seconds of Use", "Frequency of use", "Frequency of SMS", "Distinct Called Numbers"], "categorical": []},
            {"name": "service_issues", "numeric": ["Call Failure"], "categorical": ["Complains"]},
            {"name": "account_context", "numeric": ["Subscription Length", "Charge Amount", "Age"], "categorical": ["Tariff Plan"]},
        ],
        "setting": "Retrospective churn prediction from usage, service-issue and account information views.",
        "limitations": [
            "The three sources are authored feature groups within one telecom archive, not three providers or independent systems.",
            "UCI states inputs aggregate the first nine months and churn is recorded at month twelve, leaving a three-month planning gap.",
            "Released rows do not contain individual dates or a customer identifier; chronological validation and repeated-customer auditing cannot be reconstructed.",
            "No observed retention intervention, treatment effect, monetary value or contact cost is available.",
            "Repeated retained predictor profiles stay in one partition. Identical profiles need not be duplicate people, so no rows are deleted.",
        ],
    },
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def ensure_raw(root: Path, spec: dict) -> tuple[pd.DataFrame, dict]:
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    archive_path = raw / "uci_original.zip"
    if not archive_path.exists():
        with urllib.request.urlopen(spec["download_url"], timeout=45) as response:
            payload = response.read(10_000_001)
        if len(payload) > 10_000_000:
            raise RuntimeError("Archive exceeds the specified size limit")
        archive_path.write_bytes(payload)
    payload = archive_path.read_bytes()
    if sha256(payload) != spec["archive_sha256"]:
        raise RuntimeError("Archive checksum differs from the inspected source")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csv_bytes = archive.read(spec["archive_member"])
    if sha256(csv_bytes) != spec["csv_sha256"]:
        raise RuntimeError("CSV checksum differs from the inspected source")
    csv_path = raw / spec["raw_name"]
    csv_path.write_bytes(csv_bytes)
    df = pd.read_csv(io.BytesIO(csv_bytes))
    rename = {str(c): " ".join(str(c).split()) for c in df.columns}
    if len(set(rename.values())) != len(rename):
        raise RuntimeError("Column-name normalization would merge distinct fields")
    df = df.rename(columns=rename)
    if len(df) != spec["rows"]:
        raise RuntimeError("Unexpected source row count")
    provenance = {
        "dataset": spec["title"], "uci_id": spec["uci_id"],
        "landing_url": spec["landing_url"], "download_url": spec["download_url"],
        "doi": spec["doi"], "citation": spec["citation"],
        "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "retrieval_date": "2026-12-27", "archive_member": spec["archive_member"],
        "archive_sha256": sha256(payload), "archive_bytes": len(payload),
        "csv_sha256": sha256(csv_bytes), "csv_bytes": len(csv_bytes),
        "column_name_normalization": rename,
        "raw_rows": len(df), "raw_columns": len(df.columns),
        "missing_cells": int(df.isna().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "raw_values_changed": False,
        "row_id_definition": "One-based original CSV data-row position; not a person/session identifier.",
    }
    write_json(root / "provenance.json", provenance)
    return df, provenance


def make_model(group: dict, seed: int) -> Pipeline:
    numeric, categorical = group["numeric"], group["categorical"]
    transformers = []
    if numeric:
        transformers.append(("numeric", SimpleImputer(strategy="median"), numeric))
    if categorical:
        transformers.append(("categorical", OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1,
            encoded_missing_value=-1, dtype=np.float64), categorical))
    transformer = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)
    categorical_mask = [False] * len(numeric) + [True] * len(categorical)
    classifier = HistGradientBoostingClassifier(
        **MODEL_SETTINGS, categorical_features=categorical_mask, random_state=seed)
    return Pipeline([("transform", transformer), ("classifier", classifier)])


def simplex_brier_weights(probability: np.ndarray, outcome: np.ndarray) -> tuple[np.ndarray, dict]:
    """Minimize scalar binary Brier risk on validation rows only."""
    m = probability.shape[1]
    uniform = np.full(m, 1.0 / m)

    def objective(w):
        residual = probability @ w - outcome
        return float(np.mean(residual * residual))

    def gradient(w):
        return 2.0 * probability.T @ (probability @ w - outcome) / len(outcome)

    result = minimize(objective, uniform, jac=gradient, method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0,
                     "jac": lambda w: np.ones_like(w)},
        options={"ftol": 1e-12, "maxiter": 1000})
    if not result.success:
        raise RuntimeError(f"Validation fusion fit failed: {result.message}")
    raw = np.clip(np.asarray(result.x, dtype=float), 0.0, 1.0)
    raw /= raw.sum()
    grad = gradient(raw)
    # A convex simplex problem has suboptimality at most this Frank-Wolfe gap.
    gap = max(0.0, float(grad @ raw - np.min(grad)))
    if gap > 2e-6:
        raise RuntimeError(f"Validation fusion optimum has unresolved gap {gap}")
    frozen = (1.0 - UNIFORM_MIX) * raw + UNIFORM_MIX * uniform
    return frozen, {
        "optimization": "SLSQP with analytic gradient for convex validation Brier objective",
        "solver_success": bool(result.success), "solver_message": str(result.message),
        "solver_iterations": int(result.nit), "duality_gap_bound": gap,
        "raw_simplex_weights": raw.tolist(), "uniform_fraction": UNIFORM_MIX,
        "frozen_weights": frozen.tolist(),
        "validation_brier_raw": objective(raw),
        "validation_brier_frozen": objective(frozen),
        "validation_brier_uniform": objective(uniform),
        "validation_brier_sources": np.mean((probability - outcome[:, None]) ** 2, axis=0).tolist(),
        "loss_convention": "(p_positive-y)^2, equal to one-half of two-class vector Brier loss",
    }


def profile_hash(df: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)


def cross_role_duplicates(hashes: np.ndarray, roles: np.ndarray) -> dict:
    table = pd.DataFrame({"hash": hashes, "role": roles})
    counts = table.groupby("hash")["role"].nunique()
    crossing = counts[counts > 1].index
    return {
        "distinct_profiles_in_multiple_roles": int(len(crossing)),
        "rows_in_profiles_spanning_roles": int(table["hash"].isin(crossing).sum()),
        "evaluation_rows_matching_training_profile": int(np.isin(hashes[roles == 2], hashes[roles == 0]).sum()),
    }


def prepare(slug: str, root: Path, seeds: list[int]) -> dict:
    spec = SPECS[slug]
    out = root / slug
    df, provenance = ensure_raw(out, spec)
    target = spec["target"]
    if slug == "online_shoppers":
        mapped = df[target].astype(str).str.lower().map({"true": 1, "false": 0})
        if mapped.isna().any():
            raise ValueError("Unrecognized Revenue label")
        y = mapped.to_numpy(dtype=np.int8)
    else:
        y = df[target].to_numpy(dtype=np.int8)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected binary outcomes")
    groups = spec["groups"]
    columns = [column for group in groups for column in group["numeric"] + group["categorical"]]
    if len(columns) != len(set(columns)) or any(c in spec["excluded"] for c in columns):
        raise ValueError("Feature groups overlap or contain an excluded field")
    if set(columns) | set(spec["excluded"]) != set(df.columns):
        raise ValueError("Every released field must be assigned or explicitly excluded")
    x = df[columns].copy()
    for group in groups:
        for column in group["categorical"]:
            x[column] = x[column].astype(str)
    row_id = np.arange(1, len(df) + 1, dtype=np.int64)
    features_hash = profile_hash(x)
    exact_hash = profile_hash(df)
    # Factorization groups complete retained predictor profiles, without outcomes.
    # Unlike a fixed-width hash alone, factorization resolves equal-key collisions.
    group_id = pd.factorize(pd.MultiIndex.from_frame(x), sort=False)[0].astype(np.int64)
    group_frame = pd.DataFrame({"group": group_id, "y": y})
    group_size = group_frame.groupby("group").size()
    group_summary = {
        "number_of_groups": int(len(group_size)),
        "groups_with_multiple_rows": int((group_size > 1).sum()),
        "rows_in_groups_with_multiple_rows": int(group_size[group_size > 1].sum()),
        "maximum_group_size": int(group_size.max()),
        "groups_with_discordant_labels": int((group_frame.groupby("group")["y"].nunique() > 1).sum()),
        "grouping_fields": columns,
        "grouping_uses_outcome": False,
    }
    protocol = {
        "protocol_date": "2026-12-27", "dataset": slug,
        "design": "Fixed retrospective preparation protocol; not public preregistration.",
        "sources": groups, "excluded_columns": spec["excluded"],
        "model": "sklearn.ensemble.HistGradientBoostingClassifier", "model_settings": MODEL_SETTINGS,
        "preprocessing": "Train-only median imputation for numeric columns; train-only ordinal category encoding; unseen categories map to missing.",
        "seeds": seeds, "split_fractions": {"train": 0.50, "validation": 0.20, "evaluation": 0.30},
        "split_method": "StratifiedGroupKFold with 10 shuffled folds; folds 0-4 train, 5-6 validation, 7-9 evaluation. Groups are identical retained predictor profiles, created without outcomes. Fractions are approximate.",
        "split_seed_rule": "StratifiedGroupKFold shuffle seed=s; model seed=s*10+source_index.",
        "role_encoding": {"train": 0, "validation": 1, "evaluation": 2},
        "fusion": "Validation-only simplex Brier minimization, then 0.8*optimum + 0.2*uniform; no refit.",
        "setting": spec["setting"], "limitations": spec["limitations"],
        "replication_unit": "Five repeated partitions of one public archive, not five independent populations.",
        "duplicate_policy": "Retain all records; identical retained predictor profiles, including discordant-label records, share one split role. No person-ID deduplication is claimed.",
        "predictor_profile_groups": group_summary,
        "program_sha256": sha256(Path(__file__).read_bytes()),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__},
    }
    write_json(out / "protocol.json", protocol)
    processed = out / "processed"
    processed.mkdir(exist_ok=True)
    # This file preserves original row positions and original included values.
    clean = df[columns].copy()
    clean.insert(0, "original_row_id", row_id)
    clean.insert(1, "predictor_group_id", group_id)
    clean["outcome"] = y
    clean.to_csv(processed / "analysis_table.csv", index=False)
    summaries = []
    for seed in seeds:
        started = time.perf_counter()
        splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
        fold_id = np.full(len(df), -1, dtype=np.int8)
        for fold, (_, indices) in enumerate(splitter.split(x, y, groups=group_id)):
            fold_id[indices] = fold
        roles = np.where(fold_id < 5, 0, np.where(fold_id < 7, 1, 2)).astype(np.int8)
        train, validation, evaluation = (np.flatnonzero(roles == role) for role in [0, 1, 2])
        if (roles < 0).any() or len(set(train) & set(validation)) or len(set(train) & set(evaluation)):
            raise RuntimeError("Invalid partition")
        if (fold_id < 0).any() or pd.DataFrame({"group": group_id, "role": roles}).groupby("group")["role"].nunique().max() != 1:
            raise RuntimeError("Identical retained predictor profiles cross split roles")
        split_dir = processed / f"split_{seed}"
        split_dir.mkdir(exist_ok=True)
        p = np.empty((len(df), len(groups), 2), dtype=np.float64)
        model_records = []
        for j, group in enumerate(groups):
            model_seed = seed * 10 + j
            model = make_model(group, model_seed)
            with threadpool_limits(limits=1):
                model.fit(x.iloc[train], y[train])
                p[:, j, :] = model.predict_proba(x)
            if list(model.classes_) != [0, 1]:
                raise RuntimeError("Unexpected class-probability order")
            filename = f"model_{j}_{group['name']}.joblib"
            joblib.dump(model, split_dir / filename, compress=3)
            fitted_transform = model.named_steps["transform"]
            imputer = fitted_transform.named_transformers_.get("numeric")
            encoder = fitted_transform.named_transformers_.get("categorical")
            model_records.append({
                "source_index": j, "name": group["name"], "file": filename,
                "model_seed": model_seed, "numeric": group["numeric"], "categorical": group["categorical"],
                "numeric_imputation_medians": imputer.statistics_.tolist() if imputer is not None else [],
                "training_categories": [a.tolist() for a in encoder.categories_] if encoder is not None else [],
                "iterations": int(model.named_steps["classifier"].n_iter_),
                "training_count": len(train), "trained_on": "role=0 only",
            })
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1 or not np.allclose(p.sum(axis=2), 1.0):
            raise RuntimeError("Invalid probability tensor")
        weights, fusion = simplex_brier_weights(p[validation, :, 1], y[validation])
        source_names = np.asarray([g["name"] for g in groups])
        np.savez_compressed(split_dir / "predictions.npz", predictions=p, y=y,
            original_row_id=row_id, predictor_group_id=group_id, fold_id=fold_id, roles=roles, train_indices=np.sort(train),
            validation_indices=np.sort(validation), evaluation_indices=np.sort(evaluation),
            weights=weights, weights_raw=np.asarray(fusion["raw_simplex_weights"]),
            source_names=source_names, class_values=np.array([0, 1], dtype=np.int8), seed=seed)
        for role_name, indices in [("validation", validation), ("evaluation", evaluation)]:
            ii = np.sort(indices)
            np.savez_compressed(split_dir / f"{role_name}.npz", predictions=p[ii], y=y[ii],
                original_row_id=row_id[ii], predictor_group_id=group_id[ii], weights=weights, source_names=source_names,
                class_values=np.array([0, 1], dtype=np.int8), seed=seed)
        pd.DataFrame({"original_row_id": row_id, "predictor_group_id": group_id, "fold_id": fold_id, "role": roles,
                      "role_name": np.asarray(["train", "validation", "evaluation"])[roles]}).to_csv(split_dir / "split_roles.csv", index=False)
        metadata = {
            "dataset": slug, "seed": seed, "prediction_shape": list(p.shape),
            "class_order": [0, 1], "positive_label": spec["positive_label"],
            "role_counts": {label: int((roles == code).sum()) for code, label in enumerate(["train", "validation", "evaluation"])},
            "role_positive_counts": {label: int(y[roles == code].sum()) for code, label in enumerate(["train", "validation", "evaluation"])},
            "role_positive_proportions": {label: float(y[roles == code].mean()) for code, label in enumerate(["train", "validation", "evaluation"])},
            "models": model_records, "fusion": fusion,
            "exact_row_overlap": cross_role_duplicates(exact_hash, roles),
            "retained_feature_profile_overlap": cross_role_duplicates(features_hash, roles),
            "elapsed_seconds": time.perf_counter() - started,
            "evaluation_outcomes_used_for_model_or_weight_selection": False,
            "evaluation_outcomes_used_for_stratification": True,
        }
        write_json(split_dir / "metadata.json", metadata)
        summaries.append({"seed": seed, "role_counts": metadata["role_counts"],
                          "frozen_weights": weights.tolist(),
                          "validation_brier": fusion["validation_brier_frozen"],
                          "exact_row_overlap": metadata["exact_row_overlap"],
                          "retained_feature_profile_overlap": metadata["retained_feature_profile_overlap"]})
        print(json.dumps({"dataset": slug, **summaries[-1]}), flush=True)
    result = {"dataset": slug, "row_count": len(df), "positives": int(y.sum()),
              "sources": len(groups), "splits": summaries}
    write_json(out / "preparation_summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=list(SPECS), default=list(SPECS))
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = [prepare(slug, args.output, args.seeds) for slug in args.datasets]
    write_json(args.output / "preparation_summary.json", {"datasets": results})


if __name__ == "__main__":
    main()
