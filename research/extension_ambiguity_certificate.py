"""Diagnose unresolved source decisions with a feasible-reference lower bound.

A feasible reference moment theta supplies a lower bound on the robust value
through min_policy B(policy, theta). This program preserves the primary audit
and solver implementation and never uses an unverified outcome in that bound.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import clarabel
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from policy_audit import PolicyAudit, policy_vertices, simplex_qp, json_ready
from solver_joint import simplex_projection
from run_policy_study import audit_probabilities, load_cohort

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extensions/ambiguity"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(json_ready(obj), indent=2, allow_nan=False) + "\n")


def repair_reference(source, model, proposed):
    """Produce explicit simplex rows with a strict box-feasibility margin."""
    support, audit = source.support, source.audit
    x = np.vstack([simplex_projection(z) for z in np.asarray(proposed).reshape(support.H, audit.C)]).ravel()
    A, b = model["A_ub"], model["b_ub"]
    margin = 1e-9 * (1 + float(np.abs(b).max(initial=0)))
    if float(np.min(b - A @ x)) > 2 * margin:
        return x, {"valid": True, "mixing": 0.0, "minimum_slack": float(np.min(b-A@x)), "margin": margin}
    matrix = sparse.hstack([A, np.ones((len(b), 1))], format="csr")
    equalities = sparse.hstack([model["E"], np.zeros((support.H, 1))], format="csr")
    fit = linprog(np.r_[np.zeros(len(x)), -1.0], A_ub=matrix, b_ub=b,
        A_eq=equalities, b_eq=np.ones(support.H),
        bounds=[(0.0, 1.0)]*len(x)+[(0.0, None)], method="highs",
        options={"time_limit": 60, "primal_feasibility_tolerance": 1e-9,
                 "dual_feasibility_tolerance": 1e-9})
    if not fit.success:
        return None, {"valid": False, "status": str(fit.message), "margin": margin}
    centre = np.vstack([simplex_projection(z) for z in fit.x[:-1].reshape(support.H, audit.C)]).ravel()
    slack = b-A@centre
    if float(slack.min()) <= 4*margin:
        return None, {"valid": False, "status": "no_strict_interior", "margin": margin}
    residual = A@x-b
    active = residual > -3*margin
    ratio = (residual[active]+3*margin)/(residual[active]+slack[active])
    mixing = min(1.0, max(0.0, float(ratio.max(initial=0)))+1e-7)
    x = (1-mixing)*x+mixing*centre
    slack = b-A@x
    equality_error = float(np.max(np.abs(model["E"]@x-1)))
    valid = bool(float(slack.min())>margin and x.min()>=0 and equality_error<1e-12)
    return (x if valid else None), {"valid": valid, "mixing": mixing,
        "minimum_slack": float(slack.min()), "equality_residual": equality_error, "margin": margin}


def robust_bracket(source, breadth=1.0):
    """Return independently evaluated bounds and an explicit reference witness."""
    started = time.perf_counter()
    a, box, sup = source.audit, source.parent.box, source.support
    V = policy_vertices(a.incumbent, source.removed, breadth)
    if sup.H == 0:
        g = box.observed_moments[source.target, :-1]
        opt = simplex_qp(V@source.A@V.T, V@(source.b+source.T.T@g), source.c+source.d0@g)
        r = opt["weights"]@V
        return {"lower": opt["lower"], "upper": source.point(r)["upper"],
                "reference_valid": True, "reference": np.empty((0,a.C)),
                "policy": r, "status": "census", "seconds": time.perf_counter()-started}
    model = sup._build_lp(source.target)
    ids = model["ids"]
    obs = box.observed_moments[ids].ravel()
    lo, up = box.lower[ids].ravel(), box.upper[ids].ravel()
    dim, nv, nh = len(obs), len(V), sup.H
    local_target = int(np.flatnonzero(ids == source.target)[0])
    direction = np.zeros((dim, nv)); offset = np.zeros(dim)
    row = slice(local_target*a.K, local_target*a.K+a.K-1)
    direction[row] = source.T@V.T; offset[row] = source.d0
    Q = V@source.A@V.T
    q = np.r_[V@source.b+direction.T@obs, up-obs, obs-lo, np.ones(nh)]
    nvars = nv+2*dim+nh
    P = sparse.block_diag((sparse.csc_matrix(2*Q), sparse.csc_matrix((nvars-nv,nvars-nv))), format="csc")
    eq = sparse.csc_matrix((np.ones(nv), (np.zeros(nv,int), np.arange(nv))), shape=(1,nvars))
    nonneg = sparse.hstack((-sparse.eye(nv+2*dim), sparse.csc_matrix((nv+2*dim,nh))), format="csc")
    Erepeat = sparse.kron(sparse.eye(nh),np.ones((a.C,1)),format="csc")
    At = model["A"].T.tocsc()
    epi = sparse.hstack((At@sparse.csc_matrix(direction),-At,At,-Erepeat),format="csc")
    matrix = sparse.vstack((eq,nonneg,epi),format="csc")
    rhs = np.r_[1.0,np.zeros(nv+2*dim),-(At@offset)]
    settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_iter=250
    settings.max_threads=1;settings.time_limit=60.0
    settings.tol_gap_abs=settings.tol_gap_rel=settings.tol_feas=1e-9
    fit=clarabel.DefaultSolver(sparse.triu(P).tocsc(),q,matrix,rhs,
        [clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(len(rhs)-1)],settings).solve()
    answer={"status":str(fit.status),"reference_valid":False,"lower":None,
            "upper":None,"policy":None,"optimizer_value":float(fit.obj_val+source.c+offset@obs)}
    if fit.x is not None and np.isfinite(fit.x[:nv]).all():
        r=simplex_projection(np.asarray(fit.x[:nv]))@V
        answer.update(policy=r,upper=source.point(r)["upper"])
    if fit.z is not None and np.isfinite(fit.z[-nh*a.C:]).all():
        mu,validation=repair_reference(source,model,np.asarray(fit.z[-nh*a.C:]))
        answer["reference_validation"]=validation
        if mu is not None:
            theta=obs+model["A"]@mu
            g=theta[row]
            opt=simplex_qp(V@source.A@V.T,V@(source.b+source.T.T@g),source.c+source.d0@g)
            allowance=1e-9*(1+np.linalg.norm(theta,1)+np.abs(source.T).sum()+np.abs(source.d0).sum())
            lower=float(opt["lower"]-allowance)
            if answer["upper"] is not None and lower<=answer["upper"]:
                answer.update(lower=lower,reference_valid=True,reference=mu.reshape(nh,a.C),
                    reference_moment=theta,reference_minimizer=opt["weights"]@V,
                    reference_qp_gap=opt["gap"],arithmetic_allowance=allowance)
    answer["seconds"]=time.perf_counter()-started
    return answer


def one(row):
    dataset, seed, m, fraction, mask_seed = str(row["dataset"]),int(row["seed"]),int(row["source"]),float(row["fraction"]),int(row["mask_seed"])
    name=f"{dataset}_{seed}_{mask_seed}_{m}"
    dest=OUT/"cases"/(name+".json")
    if dest.exists():return str(dest)
    with threadpool_limits(1):
        p,y,w,names=load_cohort(dataset,seed)
        pi=audit_probabilities(p,fraction)
        mask=np.random.default_rng(mask_seed).random(len(y))<pi
        observed=np.full_like(y,np.nan);observed[mask]=y[mask]
        parent=PolicyAudit(p,w,observed,mask,pi,alpha=.05)
        result=robust_bracket(parent.source(m))
        witness=result.pop("reference",None)
        if witness is not None:
            wp=OUT/"witnesses"/(name+".npz");wp.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(wp,hidden_indices=np.flatnonzero(~mask),reference=witness)
            result["witness_path"]=str(wp.relative_to(ROOT));result["witness_sha256"]=sha(wp)
        result.update(dataset=dataset,seed=seed,source=m,source_name=names[m],
            fraction=fraction,mask_seed=mask_seed,n=len(y),n_verified=int(mask.sum()),
            primary_L_lower=float(row["lower_all_policy"]),primary_L_upper=float(row["lower_global_upper_bracket"]),
            primary_replacement_upper=float(row["replacement_upper"]),
            no_uniform_replacement=bool(result["lower"] is not None and result["lower"]>1e-8),
            primary_source_was_unresolved=True)
        dump(dest,result)
    return str(dest)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--limit",type=int);args=parser.parse_args()
    primary=ROOT/"results/recorded_results.csv"
    frame=pd.read_csv(primary);selected=frame[frame.unresolved].copy()
    protocol={"status":"additional computational diagnostic specified after the primary evaluation",
        "date":"2026-12-27","selection":"all primary unresolved source cases, without filtering on hidden outcomes",
        "expected_cases":len(selected),"threshold":0.0,"reference_feasibility_margin":1e-9,
        "method":"feasible epigraph-dual reference repaired in K; convex policy tangent lower bound",
        "interpretation":"positive lower bound rules out robust replacement within K; it is not necessity",
        "primary_csv_sha256":sha(primary),"core_sha256":sha(ROOT/"research/policy_audit.py")}
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/"protocol.json").exists():dump(OUT/"protocol.json",protocol)
    assert json.loads((OUT/"protocol.json").read_text())==protocol
    tasks=selected.to_dict("records")
    if args.limit is not None:tasks=tasks[:args.limit]
    if args.workers==1:
        for task in tasks:one(task)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending=[pool.submit(one,task) for task in tasks]
            for i,future in enumerate(as_completed(pending),1):
                future.result()
                if i%50==0:print(f"Completed {i}/{len(tasks)} ambiguity diagnostics",flush=True)
    outputs=[json.loads(p.read_text()) for p in sorted((OUT/"cases").glob("*.json"))]
    scalar=[{k:v for k,v in x.items() if not isinstance(v,(list,dict))} for x in outputs]
    table=pd.DataFrame(scalar);table.to_csv(OUT/"results.csv",index=False)
    complete=len(table)==len(selected)
    summary={"complete":complete,"cases":len(table),"expected_cases":len(selected),
        "feasible_reference_certificates":int(table.reference_valid.sum()),
        "no_uniform_replacement":int(table.no_uniform_replacement.sum()),
        "reference_model_ambiguity":int(((table.primary_L_upper < -1e-8)&table.no_uniform_replacement).sum()),
        "new_replacement_certificates":int((table.upper < -1e-8).sum()),
        "max_robust_bracket_gap":(float((table.upper-table.lower).max()) if table.lower.notna().any() else None),
        "code_sha256":sha(__file__),"core_sha256":sha(ROOT/"research/policy_audit.py")}
    dump(OUT/"summary.json",summary);print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
