"""Post-primary audit ablations; original core and primary results are read only.

Commands: protocol, pilot, run, refine, collect. See the saved extension protocol
for tail allocations, pairing, comparison units and the refinement subset.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform
import time
import warnings

import clarabel
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import OptimizeWarning
from threadpoolctl import threadpool_limits

import policy_audit as core
import solver_joint as support_core
from run_policy_study import audit_probabilities, load_cohort
from solver_joint import JointSupport, MomentAudit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extensions/audit"
ALPHA = .05
NEW_VARIANTS = ("drop_rho_fixed", "drop_rho_reallocated", "bernstein", "uniform_design")
ALL_VARIANTS = ("full_replay",) + NEW_VARIANTS
SEEDS = (27101, 27102, 27103, 27104, 27105)
FRACTIONS = (.2, .5, .8, .95)
DATASETS = ("online_shoppers", "iranian_churn")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else str(float(value))
    return value


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(safe(value), separators=(",", ":"), allow_nan=False)+"\n")
    temporary.replace(path)


def source_hashes():
    names = ["research/policy_audit.py", "research/solver_joint.py",
             "research/run_policy_study.py", "research/protocol.json",
             "results/recorded_results.csv", "results/census_policy_ranges.csv"]
    return {name: sha(ROOT/name) for name in names}


def input_manifest():
    paths = sorted((ROOT / "results/recorded_runs").glob("*.json"))
    paths += [ROOT / "data/new_benchmarks" / d / "processed" / f"split_{s}" / "evaluation.npz"
              for d in DATASETS for s in SEEDS]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def initialize_protocol():
    target = OUT / "protocol.json"
    if target.exists():
        raise FileExistsError("The extension protocol is already frozen; do not overwrite it.")
    primary = pd.read_csv(ROOT / "results/recorded_results.csv")
    unresolved = primary[primary.unresolved]
    selected = unresolved[unresolved.lower_gap > 1e-6]
    rows = selected[["dataset", "seed", "fraction", "repetition", "source"]].to_dict("records")
    specification = {
        "study": "Post-primary audit-anchor, concentration and verification-design comparisons",
        "protocol_date": "2026-12-27", "status": "Fixed before extension execution; not preregistered",
        "selection_context": "The primary study and the supplied manuscript review were already known.",
        "fixed_primary_grid": {"datasets": DATASETS, "partition_seeds": SEEDS,
                               "expected_fractions": FRACTIONS, "masks_per_cell": 5,
                               "audit_count": 200, "source_row_count": 700},
        "variants": {
            "full_replay": "Pilot only: primary endpoint-MGF, all M moment coordinates and original tail allocation.",
            "drop_rho_fixed": "Preserve all M coordinates and common hidden-label geometry; replace anchor-loss box bounds with deterministic remaining-reference bounds. Slopes keep x=log(2JM/alpha).",
            "drop_rho_reallocated": "As drop_rho_fixed, but slopes use x=log(2J(M-1)/alpha). Keep K=M; call existing radii at alpha*M/(M-1) only to obtain these slope radii, then discard its loss radius. Box alpha remains the stated alpha.",
            "bernstein": "Full g+rho region and original allocation, using the existing bounded-sum Bernstein radius; no empirical variance or iid bootstrap.",
            "uniform_design": "Full endpoint-MGF region with constant pi equal to the expected fraction. Use the same uniform random variates as the primary disagreement mask; realized mask sizes may differ."},
        "geometry": "Categorical common-unit moment body retained exactly; rho's deterministic range is implied by that body. No source count or reduced-coordinate dimension is changed.",
        "concentration": {"alpha": ALPHA,
            "bernstein_variance_envelope": "v=sum_i h_i^2*(1/pi_i-1)",
            "bernstein_absolute_bound": "b=max_i h_i*max(1,1/pi_i-1), with probability-one terms zero",
            "bernstein_radius": "b*x/3 + sqrt(2*v*x + (b*x/3)^2)",
            "assumptions": "Fixed cohort and predictions; known preaudit ranges and probabilities; independent, potentially non-identical Bernoulli indicators.",
            "fixed_drop_error_budget": "alpha*(M-1)/M <= alpha for J=1",
            "reallocated_drop_error_budget": "alpha across the 2J(M-1) slope tails",
            "no_additive_decomposition": True},
        "numerics": {"source_algorithm": "unchanged SourcePolicyAudit", "max_splits": 16,
                     "stop_on_sign": True, "gap_tolerance": 1e-6,
                     "sign_tolerance": core.SIGN_TOL, "workers": 2,
                     "thread_limits": "one per numerical library and solver"},
        "pilot": {"datasets": DATASETS, "seed": 27101, "fractions": [.2, .95],
                  "repetition": 0, "variants": ALL_VARIANTS},
        "refinement_diagnostic": {"primary_unresolved": len(unresolved),
            "primary_negative_upper_brackets": int((unresolved.lower_global_upper_bracket < -core.SIGN_TOL).sum()),
            "selection": "Every primary unresolved source with saved lower-minimum gap greater than 1e-6.",
            "selected_count": len(rows), "selected_source_keys": rows,
            "max_splits": 64, "stop_on_sign": False, "gap_tolerance": 1e-6,
            "interpretation": "Precision diagnostic within the original reference set; not a new test population and not an additive attribution of unresolved cases."},
        "reporting": "Paired descriptive case comparisons. One shared event per audit, not per source. Repeated partitions are not independent populations. Timing is operational, not a controlled speed benchmark.",
        "primary_source_hashes": source_hashes(), "frozen_input_sha256": input_manifest(),
        "extension_source_sha256": sha(Path(__file__)),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scipy": scipy.__version__,
                        "clarabel": clarabel.__version__}}
    write_json(target, specification)
    print(json.dumps({"protocol": str(target.relative_to(ROOT)),
                      "full_grid_new_audits": 800, "refinement_sources": len(rows)}, indent=2))


def load_protocol():
    protocol = json.loads((OUT/"protocol.json").read_text())
    if protocol["primary_source_hashes"] != source_hashes():
        raise ValueError("A primary source or primary CSV changed after extension freeze")
    if protocol["extension_source_sha256"] != sha(Path(__file__)):
        raise ValueError("Extension source differs from its protocol fingerprint")
    if protocol["frozen_input_sha256"] != input_manifest():
        raise ValueError("A frozen primary audit record or evaluation array changed")
    return protocol


def install_single_thread_solvers():
    original_lp = support_core.linprog
    original_settings = clarabel.DefaultSettings
    def lp(*args, **kwargs):
        options = dict(kwargs.get("options", {})); options["threads"] = 1
        kwargs["options"] = options
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning,
                                    message="Unrecognized options detected.*")
            return original_lp(*args, **kwargs)
    def settings():
        value = original_settings(); value.max_threads = 1
        return value
    support_core.linprog = lp
    clarabel.DefaultSettings = settings


class ExtensionAudit(core.PolicyAudit):
    """Change only the coordinate audit region; keep the original geometry."""
    def __init__(self, p, w, observed, mask, pi, variant):
        self.audit = MomentAudit(p, w, np.full((1, len(p)), 1/len(p)), categorical=True)
        audit = self.audit
        method = "bernstein" if variant == "bernstein" else "endpoint_mgf"
        alpha_for_radii = ALPHA * audit.K/(audit.K-1) if variant == "drop_rho_reallocated" else ALPHA
        radius = audit.radii(pi, alpha=alpha_for_radii, method=method)
        self.box = audit.box(observed, mask, pi, alpha=ALPHA, method=method,
                             precomputed_radius=radius)
        self.deterministic_lower = self.box.observed_moments + audit.target_weights[:, ~mask] @ audit.item_lower[~mask]
        self.deterministic_upper = self.box.observed_moments + audit.target_weights[:, ~mask] @ audit.item_upper[~mask]
        if variant.startswith("drop_rho"):
            self.box.lower[:, -1] = np.nextafter(self.deterministic_lower[:, -1], -np.inf)
            self.box.upper[:, -1] = np.nextafter(self.deterministic_upper[:, -1], np.inf)
            self.box.valid = bool(np.all(self.box.lower <= self.box.upper))
        self.support = JointSupport(audit, self.box, mode="joint", verify_primal=True, time_limit=60)
        self.alpha = ALPHA


def run_id(dataset, seed, fraction, repetition):
    return f"{dataset}_{seed}_{int(round(fraction*100)):02d}_{repetition:02d}"


def load_task(dataset, seed, fraction, repetition):
    name = run_id(dataset, seed, fraction, repetition)
    primary = json.loads((ROOT/"results/recorded_runs"/(name+".json")).read_text())
    p, y, w, names = load_cohort(dataset, seed)
    pi = np.asarray(primary["audit"]["probabilities"], float)
    mask = np.asarray(primary["audit"]["mask"], bool)
    mask_seed = int(primary["audit"]["mask_seed"])
    u = np.random.default_rng(mask_seed).random(len(p))
    if not np.array_equal(u < pi, mask):
        raise ValueError("Primary mask cannot be reproduced from its saved seed")
    if not np.allclose(audit_probabilities(p, fraction), pi, atol=1e-14, rtol=0):
        raise ValueError("Saved primary probabilities differ from the frozen design")
    return primary, p, y, w, names, pi, mask, u


def certificate_flags(necessity, replacement, invalid):
    n = bool(necessity["lower"] > core.SIGN_TOL and not invalid)
    r = bool(replacement["upper"] < -core.SIGN_TOL and not invalid)
    return n, r, not(n or r)


def one_audit(task):
    variant, dataset, seed, fraction, repetition, phase = task
    name = run_id(dataset, seed, fraction, repetition)
    destination = OUT / phase / variant / (name+".json")
    if destination.exists():
        return {"file": str(destination.relative_to(ROOT)), "cached": True}
    start = time.perf_counter()
    try:
        primary,p,y,w,names,primary_pi,primary_mask,u = load_task(dataset,seed,fraction,repetition)
        pi = np.full(len(p), fraction) if variant == "uniform_design" else primary_pi.copy()
        mask = u < pi
        observed = np.full_like(y, np.nan); observed[mask] = y[mask]
        with threadpool_limits(limits=1):
            audit = ExtensionAudit(p,w,observed,mask,pi,variant)
            details,rows = [],[]
            old_rows = {r["source"]:r for r in primary["rows"]}
            old_details = {r["source"]:r for r in primary["details"]}
            for m,name_source in enumerate(names):
                source = audit.source(m)
                fixed = {name:source.point(r) for name,r in core.conventional_policies(w,m).items()}
                vertices = [source.point(r) for r in np.eye(len(w)-1)]
                necessity = source.necessity(max_splits=16, stop_on_sign=True)
                replacement = source.replacement()
                nflag,rflag,unresolved = certificate_flags(necessity,replacement,source.invalid_evidence)
                # Full outcomes below are retrospective checks, never audit inputs.
                after = core.removal_weights(w,m,replacement["policy"])
                actual = float(audit.audit.true_risks(after,y)[0]-audit.audit.true_risks(w,y)[0])
                old = old_rows[m]; truth = old_details[m]["truth"]
                rows.append(dict(variant=variant,dataset=dataset,seed=seed,fraction=fraction,
                    repetition=repetition,source=m,source_name=name_source,n=len(p),
                    n_verified=int(mask.sum()),primary_n_verified=int(primary_mask.sum()),
                    lower=necessity["lower"],minimum_upper=necessity["upper"],gap=necessity["gap"],
                    splits=necessity["splits"],status=necessity["status"],
                    replacement_upper=replacement["upper"],replacement_actual=actual,
                    necessity=nflag,replacement=rflag,unresolved=unresolved,
                    primary_necessity=old["all_policy_positive"],primary_replacement=old["robust_replacement"],
                    primary_unresolved=old["unresolved"],
                    wrong_necessity=bool(nflag and truth["minimum"]<=0),
                    wrong_replacement=bool(rflag and actual>0),invalid_evidence=source.invalid_evidence,
                    fixed_proportional_lower=fixed["proportional"]["lower"],
                    fixed_proportional_upper=fixed["proportional"]["upper"],
                    fixed_uniform_lower=fixed["uniform"]["lower"],
                    fixed_uniform_upper=fixed["uniform"]["upper"],
                    primary_lower=old["lower_all_policy"],primary_replacement_upper=old["replacement_upper"],
                    solver=replacement["optimizer_status"],
                    necessity_seconds=necessity["seconds"],replacement_seconds=replacement["seconds"]))
                details.append(dict(source=m,fixed=fixed,vertices=vertices,necessity=necessity,
                                    replacement=replacement,actual_change=actual))
            theta = audit.audit.moments(y)
            covered = bool(np.all(theta>=audit.box.lower-1e-12) and np.all(theta<=audit.box.upper+1e-12))
        metadata = dict(variant=variant,dataset=dataset,seed=seed,fraction=fraction,repetition=repetition,
            n=len(p),sources=len(w),mask_seed=primary["audit"]["mask_seed"],n_verified=int(mask.sum()),
            primary_n_verified=int(primary_mask.sum()),event_covered=covered,
            probability_mean=float(pi.mean()),probability_min=float(pi.min()),probability_max=float(pi.max()),
            probability_cap_fraction=float(np.mean(pi>=.98-1e-12)),
            primary_probability_min=float(primary_pi.min()),primary_probability_max=float(primary_pi.max()),
            primary_probability_cap_fraction=float(np.mean(primary_pi>=.98-1e-12)),
            paired_mask_changed=int(np.count_nonzero(mask!=primary_mask)),
            slope_box_width_mean=float(np.mean(audit.box.upper[:,:-1]-audit.box.lower[:,:-1])),
            rho_upper_reduction=float(audit.deterministic_upper[0,-1]-audit.box.upper[0,-1]),
            geometry_dimension=audit.audit.K,reference_coordinates=audit.audit.K,
            lower=audit.box.lower,upper=audit.box.upper,radius=audit.box.radius,
            primary_record="results/recorded_runs/"+run_id(dataset,seed,fraction,repetition)+".json")
        for row in rows:row["event_covered"]=covered
        output=dict(status="complete",metadata=metadata,rows=rows,details=details,
                    support_statistics=audit.support.statistics(),seconds=time.perf_counter()-start)
        if variant=="uniform_design":output["uniform_mask"]=mask.astype(int)
        write_json(destination,output)
        return {"file":str(destination.relative_to(ROOT)),"seconds":output["seconds"],"source_rows":len(rows)}
    except Exception as exc:
        error=dict(status="failed",task=task,error_type=type(exc).__name__,error=str(exc),seconds=time.perf_counter()-start)
        write_json(OUT/"failures"/(phase+"_"+variant+"_"+name+".json"),error)
        raise


def one_refinement(task):
    dataset,seed,fraction,repetition,sources=task
    dest=OUT/"refinement"/(run_id(dataset,seed,fraction,repetition)+".json")
    if dest.exists():return {"cached":True,"file":str(dest.relative_to(ROOT))}
    start=time.perf_counter()
    primary,p,y,w,names,pi,mask,u=load_task(dataset,seed,fraction,repetition)
    observed=np.full_like(y,np.nan);observed[mask]=y[mask]
    audit=ExtensionAudit(p,w,observed,mask,pi,"full_replay")
    old={r["source"]:r for r in primary["rows"]};rows=[];details=[]
    with threadpool_limits(limits=1):
        for m in sources:
            source=audit.source(m)
            for r in core.conventional_policies(w,m).values():source.point(r)
            for r in np.eye(len(w)-1):source.point(r)
            result=source.necessity(max_splits=64,stop_on_sign=False,gap_tolerance=1e-6)
            rows.append(dict(dataset=dataset,seed=seed,fraction=fraction,repetition=repetition,source=m,
                primary_lower=old[m]["lower_all_policy"],primary_upper=old[m]["lower_global_upper_bracket"],
                primary_gap=old[m]["lower_gap"],lower=result["lower"],upper=result["upper"],gap=result["gap"],
                splits=result["splits"],status=result["status"],necessity=result["all_policy_positive"],
                primary_replacement_upper=old[m]["replacement_upper"],seconds=result["seconds"]))
            details.append(dict(source=m,necessity=result))
    output=dict(status="complete",rows=rows,details=details,seconds=time.perf_counter()-start,
                support_statistics=audit.support.statistics())
    write_json(dest,output);return {"file":str(dest.relative_to(ROOT)),"seconds":output["seconds"]}


def execute(tasks,fn,workers):
    start=time.perf_counter();records=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=install_single_thread_solvers) as executor:
        futures={executor.submit(fn,t):t for t in tasks}
        for i,future in enumerate(as_completed(futures),1):
            records.append(future.result())
            if i%10==0 or i==len(tasks):
                print(json.dumps({"completed":i,"tasks":len(tasks),"wall_seconds":time.perf_counter()-start}),flush=True)
    return records,time.perf_counter()-start


def pilot_review():
    files=list((OUT/"pilot").glob("*/*.json"));counts={};replay_diff=0.;flag_mismatches=0
    for path in files:
        result=json.loads(path.read_text());variant=result["metadata"]["variant"]
        counts[variant]=counts.get(variant,0)+1
        if variant=="full_replay":
            for row in result["rows"]:
                replay_diff=max(replay_diff,abs(row["lower"]-row["primary_lower"]),
                                abs(row["replacement_upper"]-row["primary_replacement_upper"]))
                flag_mismatches+=int(row["necessity"]!=row["primary_necessity"] or row["replacement"]!=row["primary_replacement"])
    assert counts=={v:4 for v in ALL_VARIANTS},counts
    assert replay_diff<2e-7 and flag_mismatches==0,(replay_diff,flag_mismatches)
    # Geometry and pure anchor removal must preserve identical slope intervals.
    nesting_checks=[]
    for full_path in (OUT/"pilot/full_replay").glob("*.json"):
        full=json.loads(full_path.read_text())["metadata"]
        same=json.loads((OUT/"pilot/drop_rho_fixed"/full_path.name).read_text())["metadata"]
        realloc=json.loads((OUT/"pilot/drop_rho_reallocated"/full_path.name).read_text())["metadata"]
        bern=json.loads((OUT/"pilot/bernstein"/full_path.name).read_text())["metadata"]
        fl,fu=np.asarray(full["lower"]),np.asarray(full["upper"])
        sl,su=np.asarray(same["lower"]),np.asarray(same["upper"])
        rl,ru=np.asarray(realloc["lower"]),np.asarray(realloc["upper"])
        bl,bu=np.asarray(bern["lower"]),np.asarray(bern["upper"])
        assert full["geometry_dimension"]==same["geometry_dimension"]==realloc["geometry_dimension"]
        assert np.array_equal(fl[:,:-1],sl[:,:-1]) and np.array_equal(fu[:,:-1],su[:,:-1])
        assert np.all(sl<=fl+1e-11) and np.all(su>=fu-1e-11)
        assert np.all(rl[:,:-1]>=sl[:,:-1]-1e-11) and np.all(ru[:,:-1]<=su[:,:-1]+1e-11)
        assert np.all(fl>=bl-1e-10) and np.all(fu<=bu+1e-10)
        nesting_checks.append(full_path.stem)
    summary=dict(passed=True,audits=len(files),source_rows=sum(len(json.loads(p.read_text())["rows"]) for p in files),
                 replay_maximum_bound_difference=replay_diff,replay_flag_mismatches=flag_mismatches,
                 geometry_and_nesting_checks=len(nesting_checks),
                 total_worker_seconds=sum(json.loads(p.read_text())["seconds"] for p in files))
    write_json(OUT/"pilot_summary.json",summary);print(json.dumps(summary,indent=2))


def collect():
    files=list((OUT/"runs").glob("*/*.json"));records=[json.loads(p.read_text()) for p in files]
    if len(records)!=800:raise ValueError(f"Expected 800 new audit records, found {len(records)}")
    rows=pd.DataFrame([row for r in records for row in r["rows"]])
    audits=pd.DataFrame([{k:v for k,v in r["metadata"].items() if not isinstance(v,(list,dict))}
                         | {"seconds":r["seconds"]} for r in records])
    assert len(rows)==2800 and all(rows.groupby("variant").size()==700)
    rows.sort_values(["variant","dataset","seed","fraction","repetition","source"]).to_csv(OUT/"source_results.csv",index=False)
    audits.sort_values(["variant","dataset","seed","fraction","repetition"]).to_csv(OUT/"audit_results.csv",index=False)
    old=pd.read_csv(ROOT/"results/recorded_results.csv")
    baseline=old.rename(columns={"all_policy_positive":"necessity","robust_replacement":"replacement", "lower_all_policy":"lower"})
    baseline["variant"]="primary_endpoint"
    totals=[];cells=[]
    for variant,frame in [("primary_endpoint",baseline)]+list(rows.groupby("variant")):
        for (dataset,fraction),group in frame.groupby(["dataset","fraction"]):
            cells.append(dict(variant=variant,dataset=dataset,fraction=fraction,source_cases=len(group),
                necessity=int(group.necessity.sum()),replacement=int(group.replacement.sum()),unresolved=int(group.unresolved.sum())))
        if variant=="primary_endpoint":
            au=frame.drop_duplicates(["dataset","seed","fraction","repetition"])
            seconds=None
        else:au=audits[audits.variant==variant];seconds=float(au.seconds.sum())
        totals.append(dict(variant=variant,source_cases=len(frame),audits=len(au),
            necessity=int(frame.necessity.sum()),replacement=int(frame.replacement.sum()),unresolved=int(frame.unresolved.sum()),
            covered_audits=int(au.event_covered.sum()),wrong_necessity=int(frame.wrong_necessity.sum()),
            wrong_replacement=int(frame.wrong_replacement.sum()),invalid_source_regions=int(frame.invalid_evidence.sum()),
            summed_worker_seconds=seconds))
    pd.DataFrame(totals).to_csv(OUT/"comparison_totals.csv",index=False)
    pd.DataFrame(cells).to_csv(OUT/"comparison_by_dataset_fraction.csv",index=False)
    transitions=[]
    for variant,frame in rows.groupby("variant"):
        for (pn,pr,n,r),group in frame.groupby(["primary_necessity","primary_replacement","necessity","replacement"]):
            state=lambda a,b:"necessity" if a else "replacement" if b else "unresolved"
            transitions.append(dict(variant=variant,primary=state(pn,pr),extension=state(n,r),source_cases=len(group)))
    pd.DataFrame(transitions).to_csv(OUT/"paired_transitions.csv",index=False)
    # Primary probability characteristics do not depend on the mask replicate.
    designs=[]
    for path in sorted((ROOT/"results/recorded_runs").glob("*.json")):
        r=json.loads(path.read_text());meta=r["metadata"];row=r["rows"][0]
        pi=np.asarray(r["audit"]["probabilities"])
        designs.append(dict(dataset=meta["dataset"],seed=meta["seed"],fraction=row["fraction"],
            repetition=meta["repetition"],n=len(pi),mean=float(pi.mean()),minimum=float(pi.min()),maximum=float(pi.max()),
            capped_fraction=float(np.mean(pi>=.98-1e-12)),realized_fraction=row["n_verified"]/len(pi)))
    design=pd.DataFrame(designs);design.to_csv(OUT/"primary_probability_characteristics.csv",index=False)
    design_summary=design.groupby("fraction").agg(audits=("mean","size"),
        mean_probability=("mean","mean"),minimum_probability=("minimum","min"),maximum_probability=("maximum","max"),
        capped_fraction_min=("capped_fraction","min"),capped_fraction_mean=("capped_fraction","mean"),
        capped_fraction_max=("capped_fraction","max"),realized_fraction_mean=("realized_fraction","mean")).reset_index()
    design_summary.to_csv(OUT/"primary_probability_summary.csv",index=False)
    refinements=[json.loads(p.read_text()) for p in (OUT/"refinement").glob("*.json")]
    ref=pd.DataFrame([row for r in refinements for row in r["rows"]])
    expected=load_protocol()["refinement_diagnostic"]["selected_count"]
    if len(ref)!=expected:raise ValueError(f"Expected {expected} refinement sources; found {len(ref)}")
    ref.to_csv(OUT/"refinement_results.csv",index=False)
    summary=dict(status="complete",new_audits=len(audits),new_source_rows=len(rows),primary_audits=200,
        primary_source_rows=700,comparisons=totals,transitions=transitions,
        primary_probability_summary=design_summary.to_dict("records"),
        refinement=dict(selected_sources=len(ref),primary_unresolved=415,
            original_negative_minimum_upper_brackets=415,
            additional_necessity_certificates=int(ref.necessity.sum()),
            gaps_at_most_1e_minus_6=int((ref.gap<=1e-6).sum()),max_gap=float(ref.gap.max()),
            max_splits=int(ref.splits.max()),budget_statuses=int((ref.status=="budget").sum()),
            summed_seconds=float(ref.seconds.sum())),
        numerical_failure_files=len(list((OUT/"failures").glob("*.json"))),
        primary_hashes_unchanged=source_hashes()==load_protocol()["primary_source_hashes"],
        extension_source_sha256=sha(Path(__file__)))
    write_json(OUT/"summary.json",summary)
    print(json.dumps(summary,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["protocol","pilot","run","refine","collect"])
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    if args.stage=="protocol":initialize_protocol();return
    protocol=load_protocol()
    if args.stage=="collect":collect();return
    if not 1<=args.workers<=2:raise ValueError("Extension workers must be one or two")
    if args.stage=="pilot":
        tasks=[(v,d,27101,f,0,"pilot") for v in ALL_VARIANTS for d in DATASETS for f in (.2,.95)]
        results,seconds=execute(tasks,one_audit,args.workers)
        write_json(OUT/"pilot_execution.json",dict(wall_seconds=seconds,records=results))
        pilot_review();return
    if args.stage=="run":
        if not json.loads((OUT/"pilot_summary.json").read_text())["passed"]:raise ValueError("Pilot did not pass")
        tasks=[(v,d,s,f,k,"runs") for v in NEW_VARIANTS for d in DATASETS for s in SEEDS for f in FRACTIONS for k in range(5)]
        results,seconds=execute(tasks,one_audit,args.workers)
        write_json(OUT/"run_execution.json",dict(wall_seconds=seconds,records=results));return
    selected=pd.DataFrame(protocol["refinement_diagnostic"]["selected_source_keys"])
    tasks=[(*key,sorted(g.source.astype(int).tolist())) for key,g in selected.groupby(["dataset","seed","fraction","repetition"])]
    results,seconds=execute(tasks,one_refinement,args.workers)
    write_json(OUT/"refinement_execution.json",dict(wall_seconds=seconds,records=results))


if __name__=="__main__":
    main()
