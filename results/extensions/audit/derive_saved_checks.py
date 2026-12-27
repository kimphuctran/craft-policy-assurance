"""Reproduce saved-result diagnostics without rerunning or altering an audit.

Run from any directory. The default checks the existing diagnostic files;
``--write`` regenerates only the paired-count CSV and region-check JSON.
This post-processing helper is separate from the frozen experiment source.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]


def derive():
    audits = pd.read_csv(OUT / "audit_results.csv")
    uniform = audits.loc[audits.variant.eq("uniform_design")].copy()
    paired = uniform[
        ["dataset", "seed", "fraction", "repetition", "n", "n_verified", "primary_n_verified"]
    ].copy()
    paired["realized_fraction"] = uniform.n_verified / uniform.n
    paired["primary_fraction"] = uniform.primary_n_verified / uniform.n
    paired["verified_count_change"] = uniform.n_verified - uniform.primary_n_verified
    paired["paired_mask_changed"] = uniform.paired_mask_changed
    paired = paired.reset_index(drop=True)
    assert len(paired) == 200

    checked = 0
    for path in sorted((OUT / "runs/drop_rho_fixed").glob("*.json")):
        fixed = json.loads(path.read_text())["metadata"]
        primary = json.loads((ROOT / fixed["primary_record"]).read_text())["audit"]
        realloc = json.loads((OUT / "runs/drop_rho_reallocated" / path.name).read_text())["metadata"]
        bernstein = json.loads((OUT / "runs/bernstein" / path.name).read_text())["metadata"]
        pl, pu = np.asarray(primary["lower"]), np.asarray(primary["upper"])
        fl, fu = np.asarray(fixed["lower"]), np.asarray(fixed["upper"])
        rl, ru = np.asarray(realloc["lower"]), np.asarray(realloc["upper"])
        bl, bu = np.asarray(bernstein["lower"]), np.asarray(bernstein["upper"])
        assert np.array_equal(pl[:, :-1], fl[:, :-1])
        assert np.array_equal(pu[:, :-1], fu[:, :-1])
        assert np.all(fl <= pl + 1e-11) and np.all(fu >= pu - 1e-11)
        assert np.all(rl[:, :-1] >= fl[:, :-1] - 1e-11)
        assert np.all(ru[:, :-1] <= fu[:, :-1] + 1e-11)
        assert np.all(pl >= bl - 1e-10) and np.all(pu <= bu + 1e-10)
        for item in (fixed, realloc, bernstein):
            assert item["geometry_dimension"] == item["sources"]
            assert item["reference_coordinates"] == item["sources"]
        checked += 1
    assert checked == 200
    checks = {
        "matched_audits_checked": checked,
        "fixed_rho_omission_preserves_slope_intervals": True,
        "reallocation_tightens_slope_intervals": True,
        "endpoint_within_bernstein_up_to_outward_allowance": True,
        "primary_reference_region_within_fixed_rho_omission": True,
    }
    return paired, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the two diagnostic files")
    args = parser.parse_args()
    paired, checks = derive()
    csv_path = OUT / "verification_design_paired_counts.csv"
    json_path = OUT / "full_grid_region_checks.json"
    if args.write:
        paired.to_csv(csv_path, index=False)
        json_path.write_text(json.dumps(checks, indent=2) + "\n")
    else:
        pd.testing.assert_frame_equal(
            pd.read_csv(csv_path), paired, check_dtype=False, atol=1e-14, rtol=0
        )
        assert json.loads(json_path.read_text()) == checks
    print(json.dumps({"paired_audits": len(paired), "region_checks": checks, "write": args.write}))


if __name__ == "__main__":
    main()
