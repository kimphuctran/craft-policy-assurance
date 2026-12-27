"""Source-removal certificates for frozen prediction mixtures.

The outcome audit and the admissible redistribution family are separate inputs.
Only observed outcomes enter the certificate. Complete outcomes may be passed
to ``census_extrema`` for retrospective evaluation, never to a partial audit.
"""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

from solver_joint import MomentAudit, JointSupport, simplex_projection


SIGN_TOL = 1e-8


def simplex_qp(A, b, c=0.0, start=None):
    """Minimise a convex quadratic and independently bound its minimum.

    The returned lower bound uses the first-order inequality on the simplex.
    It remains a lower bound when the numerical optimizer stops early.
    """
    A = np.asarray(A, float)
    A = (A + A.T) / 2
    b = np.asarray(b, float)
    n = len(b)
    x0 = np.full(n, 1 / n) if start is None else simplex_projection(start)
    f = lambda x: float(x @ A @ x + b @ x + c)
    grad = lambda x: 2 * A @ x + b
    if n == 1:
        x, success, message = np.ones(1), True, "singleton"
    else:
        result = minimize(f, x0, jac=grad, method="SLSQP",
                          bounds=[(0.0, 1.0)] * n,
                          constraints={"type": "eq", "fun": lambda x: x.sum() - 1,
                                       "jac": lambda x: np.ones(n)},
                          options={"ftol": 1e-13, "maxiter": 300})
        x = simplex_projection(result.x)
        success, message = bool(result.success), str(result.message)
    value, g = f(x), grad(x)
    curvature_allowance = max(0.0, -float(np.linalg.eigvalsh(A).min())) * 2
    allowance = 1e-11 * (1 + np.abs(A).sum() + np.abs(b).sum() + abs(c))
    lower = value + float(g.min() - g @ x) - curvature_allowance - allowance
    return {"weights": x, "value": value, "lower": lower,
            "gap": max(0.0, value - lower), "success": success,
            "status": message, "arithmetic_allowance": allowance + curvature_allowance}


def removal_weights(current, removed, redistribution):
    w = np.asarray(current, float)
    remaining = np.delete(np.arange(len(w)), removed)
    r = np.asarray(redistribution, float)
    if r.shape != (len(remaining),) or r.min() < -1e-12 or not np.isclose(r.sum(), 1):
        raise ValueError("Redistribution must be a survivor-simplex point")
    answer = w.copy()
    answer[removed] = 0.0
    answer[remaining] += w[removed] * r
    return answer


def conventional_policies(current, removed):
    w = np.asarray(current, float)
    remaining = np.delete(np.arange(len(w)), removed)
    uniform = np.full(len(remaining), 1 / len(remaining))
    total = w[remaining].sum()
    proportional = w[remaining] / total if total > 0 else uniform.copy()
    return {"uniform": uniform, "proportional": proportional}


def policy_vertices(current, removed, breadth=1.0):
    """Homothetic family around proportional redistribution.

    Breadth zero fixes that policy. Breadth one permits every redistribution
    of the removed weight while retaining all existing survivor weights.
    """
    if not 0 <= breadth <= 1:
        raise ValueError("Policy breadth must be in [0,1]")
    r0 = conventional_policies(current, removed)["proportional"]
    if breadth == 0:
        return r0[None, :]
    return (1 - breadth) * r0[None, :] + breadth * np.eye(len(r0))


def policy_quadratic(audit, removed, target=0):
    """Known curvature for the removal contrast at the incumbent anchor."""
    mass = float(audit.incumbent[removed])
    survivors = np.delete(np.arange(audit.K), removed)
    T = mass * np.eye(audit.K)[:, survivors][1:, :]
    d0 = -mass * np.eye(audit.K)[removed, 1:]
    G = audit.gram[target]
    A = T.T @ G @ T
    b = 2 * T.T @ G @ d0
    c = float(d0 @ G @ d0)
    return A, b, c, T, d0


def census_extrema(predictions, labels, current, removed, target_weights=None,
                   breadth=1.0):
    p = np.asarray(predictions, float)
    y = np.asarray(labels, float)
    if y.ndim == 1:
        y = np.eye(p.shape[-1])[y.astype(int)]
    omega = np.full(len(p), 1 / len(p)) if target_weights is None else np.asarray(target_weights, float)
    a = MomentAudit(p, current, omega[None, :], categorical=True)
    A, b, c, T, d0 = policy_quadratic(a, removed)
    g = a.moments(y)[0, :-1]
    b = b + T.T @ g
    c = c + float(d0 @ g)
    V = policy_vertices(current, removed, breadth)
    qp = simplex_qp(V @ A @ V.T, V @ b, c)
    r = qp["weights"] @ V
    vertex_values = np.einsum("ik,kl,il->i", V, A, V) + V @ b + c
    policies = conventional_policies(current, removed)
    fixed = {name: float(rr @ A @ rr + b @ rr + c) for name, rr in policies.items()}
    return {"minimum": qp["value"], "minimum_lower": qp["lower"],
            "minimum_gap": qp["gap"], "maximum": float(vertex_values.max()),
            "minimising_policy": r, "vertex_values": vertex_values,
            "fixed": fixed, "risk": float(a.true_risks(current, y)[0]),
            "policy_dependent_sign": bool(qp["value"] < -SIGN_TOL and vertex_values.max() > SIGN_TOL),
            "all_policy_positive": bool(qp["lower"] > SIGN_TOL),
            "fixed_both_positive": bool(min(fixed.values()) > SIGN_TOL),
            "vertices_all_positive": bool(vertex_values.min() > SIGN_TOL)}


@dataclass
class Cell:
    vertices: np.ndarray
    lower_values: np.ndarray
    lower: float
    candidate: np.ndarray
    depth: int


class PolicyAudit:
    def __init__(self, predictions, current, observed_labels, mask,
                 probabilities, alpha=0.05, target_weights=None, mode="joint"):
        p = np.asarray(predictions, float)
        weights = (np.full((1, len(p)), 1 / len(p)) if target_weights is None
                   else np.atleast_2d(np.asarray(target_weights, float)))
        self.audit = MomentAudit(p, current, weights, categorical=True)
        self.box = self.audit.box(observed_labels, mask, probabilities, alpha=alpha)
        self.support = JointSupport(self.audit, self.box, mode=mode,
                                    verify_primal=True, time_limit=60)
        self.alpha = alpha

    def source(self, removed, target=0):
        return SourcePolicyAudit(self, int(removed), int(target))


class SourcePolicyAudit:
    def __init__(self, parent, removed, target):
        self.parent, self.removed, self.target = parent, removed, target
        self.audit, self.support = parent.audit, parent.support
        self.A, self.b, self.c, self.T, self.d0 = policy_quadratic(self.audit, removed, target)
        self.cache = {}
        self.invalid_evidence = not parent.box.valid

    def quadratic(self, r):
        return float(r @ self.A @ r + self.b @ r + self.c)

    def point(self, r):
        r = simplex_projection(np.asarray(r, float))
        key = tuple(np.round(r, 14))
        if key in self.cache:
            return self.cache[key]
        d = self.T @ r + self.d0
        q = self.quadratic(r)
        neg = self.support.support(self.target, -d, 0.0)
        pos = self.support.support(self.target, d, 0.0)
        if any(str(s["solver_status"]).startswith("2:") for s in (neg, pos)):
            self.invalid_evidence = True
        lower = q - neg["upper"]
        upper = q + pos["upper"]
        # A feasible lower support bracket yields a pointwise upper bound on
        # the minimum over reference states; the raw primal objective is unused.
        minimum_upper = q - neg["lower"] if neg["lower"] is not None else upper
        result = {"policy": r, "lower": float(lower), "upper": float(upper),
                  "minimum_upper": float(minimum_upper),
                  "minimum_upper_from_feasible_bracket": neg["lower"] is not None,
                  "negative_status": neg["solver_status"],
                  "positive_status": pos["solver_status"]}
        self.cache[key] = result
        return result

    def _cell(self, vertices, lower_values, depth=0, inherited=-np.inf):
        V = np.asarray(vertices, float)
        qv = np.array([self.quadratic(v) for v in V])
        A = V @ self.A @ V.T
        b = V @ self.b + np.asarray(lower_values) - qv
        result = simplex_qp(A, b, self.c)
        return Cell(V, np.asarray(lower_values), max(inherited, result["lower"]),
                    result["weights"] @ V, depth)

    def necessity(self, breadth=1.0, max_splits=32, gap_tolerance=1e-6,
                  stop_on_sign=True):
        """Bound min_policy min_reference contrast by simplicial refinement."""
        started = time.perf_counter()
        V = policy_vertices(self.audit.incumbent, self.removed, breadth)
        vals = np.array([self.point(v)["lower"] for v in V])
        initial = self._cell(V, vals)
        queue, serial = [(initial.lower, 0, initial)], 0
        point = self.point(initial.candidate)
        best_upper, best_r = point["minimum_upper"], initial.candidate.copy()
        history = [{"splits": 0, "lower": initial.lower, "upper": best_upper}]
        reason = "budget"
        for step in range(max_splits + 1):
            lower = queue[0][0]
            if self.invalid_evidence:
                reason = "inconsistent_evidence"
                break
            if lower > SIGN_TOL and stop_on_sign:
                reason = "positive_lower_certificate"
                break
            if best_upper < -SIGN_TOL and stop_on_sign:
                reason = "negative_minimum_witness"
                break
            if best_upper - lower <= gap_tolerance:
                reason = "gap_tolerance"
                break
            if step == max_splits or len(V) == 1:
                break
            _, _, cell = heapq.heappop(queue)
            distances = np.sum((cell.vertices[:, None, :] - cell.vertices[None, :, :]) ** 2, axis=2)
            ia, ib = np.unravel_index(np.argmax(distances), distances.shape)
            if distances[ia, ib] <= 1e-26:
                heapq.heappush(queue, (cell.lower, serial, cell))
                reason = "policy_resolution"
                break
            midpoint = (cell.vertices[ia] + cell.vertices[ib]) / 2
            inherited_value = (cell.lower_values[ia] + cell.lower_values[ib]) / 2
            inherited_value += self.quadratic(midpoint)
            inherited_value -= (self.quadratic(cell.vertices[ia]) + self.quadratic(cell.vertices[ib])) / 2
            new_lower = max(self.point(midpoint)["lower"], inherited_value)
            for replaced in (ia, ib):
                child_v, child_l = cell.vertices.copy(), cell.lower_values.copy()
                child_v[replaced], child_l[replaced] = midpoint, new_lower
                child = self._cell(child_v, child_l, cell.depth + 1, cell.lower)
                serial += 1
                heapq.heappush(queue, (child.lower, serial, child))
                report = self.point(child.candidate)
                if report["minimum_upper"] < best_upper:
                    best_upper, best_r = report["minimum_upper"], child.candidate.copy()
            history.append({"splits": step + 1, "lower": queue[0][0], "upper": best_upper})
        lower = float(queue[0][0])
        if self.invalid_evidence:
            lower, best_upper = -np.inf, np.inf
        return {"lower": lower, "upper": float(best_upper),
                "gap": max(0.0, float(best_upper - lower)),
                "all_policy_positive": bool(lower > SIGN_TOL),
                "candidate_policy": best_r, "status": reason,
                "splits": len(history) - 1, "history": history,
                "seconds": time.perf_counter() - started,
                "point_queries": len(self.cache)}

    def replacement(self, breadth=1.0):
        """Find one redistribution and independently certify its upper risk.

        The convex robust program is expressed through the LP support dual.
        The optimizer supplies a candidate; ``point`` evaluates its certificate.
        """
        started = time.perf_counter()
        V = policy_vertices(self.audit.incumbent, self.removed, breadth)
        conventional = conventional_policies(self.audit.incumbent, self.removed)
        candidate_rs = [v for v in V] + [V.mean(axis=0), conventional["proportional"]]
        status, optimizer_objective, residual = "not_run", None, None
        if self.support.H == 0:
            g = self.parent.box.observed_moments[self.target, :-1]
            b, c = self.b + self.T.T @ g, self.c + float(self.d0 @ g)
            qp = simplex_qp(V @ self.A @ V.T, V @ b, c)
            candidate_rs.append(qp["weights"] @ V)
            status, optimizer_objective, residual = "census_qp", qp["value"], qp["gap"]
        elif self.parent.box.valid:
            try:
                import clarabel
                model = self.support._build_lp(self.target)
                a, box = self.audit, self.parent.box
                ids = model["ids"]
                obs = box.observed_moments[ids].ravel()
                lo, up = box.lower[ids].ravel(), box.upper[ids].ravel()
                dim, nv, nh = len(obs), len(V), self.support.H
                local_target = int(np.flatnonzero(ids == self.target)[0])
                direction = np.zeros((dim, nv))
                offset = np.zeros(dim)
                row = slice(local_target * a.K, local_target * a.K + a.K - 1)
                direction[row] = self.T @ V.T
                offset[row] = self.d0
                Q = V @ self.A @ V.T
                q = np.r_[V @ self.b + direction.T @ obs, up - obs, obs - lo, np.ones(nh)]
                nvars = nv + 2 * dim + nh
                P = sparse.block_diag((sparse.csc_matrix(2 * Q), sparse.csc_matrix((nvars - nv, nvars - nv))), format="csc")
                eq = sparse.csc_matrix((np.ones(nv), (np.zeros(nv, int), np.arange(nv))), shape=(1, nvars))
                nonneg = sparse.hstack((-sparse.eye(nv + 2 * dim), sparse.csc_matrix((nv + 2 * dim, nh))), format="csc")
                Erepeat = sparse.kron(sparse.eye(nh), np.ones((a.C, 1)), format="csc")
                At = model["A"].T.tocsc()
                epigraph = sparse.hstack((At @ sparse.csc_matrix(direction), -At, At, -Erepeat), format="csc")
                C = sparse.vstack((eq, nonneg, epigraph), format="csc")
                rhs = np.r_[1.0, np.zeros(nv + 2 * dim), -(At @ offset)]
                settings = clarabel.DefaultSettings()
                settings.verbose = False
                settings.max_iter = 250
                settings.time_limit = 60.0
                settings.tol_gap_abs = 1e-9
                settings.tol_gap_rel = 1e-9
                settings.tol_feas = 1e-9
                solver = clarabel.DefaultSolver(sparse.triu(P).tocsc(), q, C, rhs,
                    [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(len(rhs) - 1)], settings)
                fit = solver.solve()
                status = str(fit.status)
                if fit.x is not None and np.all(np.isfinite(fit.x[:nv])):
                    rr = simplex_projection(np.asarray(fit.x[:nv])) @ V
                    candidate_rs.append(rr)
                    optimizer_objective = float(fit.obj_val + self.c + offset @ obs)
                    residual = float(fit.r_prim)
            except (ImportError, ValueError, RuntimeError, ArithmeticError) as exc:
                status = type(exc).__name__ + ":" + str(exc)
        reports = [self.point(r) for r in candidate_rs]
        best = min(reports, key=lambda x: x["upper"])
        upper = best["upper"] if not self.invalid_evidence else np.inf
        return {"policy": best["policy"], "lower": best["lower"], "upper": float(upper),
                "certified_nonincrease": bool(upper <= -SIGN_TOL),
                "optimizer_status": status, "optimizer_objective": optimizer_objective,
                "optimizer_primal_residual": residual,
                "seconds": time.perf_counter() - started}


def json_ready(value):
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value
