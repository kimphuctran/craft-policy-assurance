"""Shared-unit support optimisation for finite-cohort fusion audits.

The statistical construction assumes independent Bernoulli audit indicators
with probabilities fixed before the audit. Prediction arrays and target weights
are fixed. Labels at unaudited positions are never used. Categorical labels use
a sparse linear programme; unrestricted simplex labels use a second-order cone
programme. Numerical optimisation supplies multipliers, whose support bound is
then evaluated independently and intersected with the original bounds.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
import warnings
from typing import Optional

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize_scalar


@dataclass
class AuditBox:
    lower: np.ndarray
    upper: np.ndarray
    estimate: np.ndarray
    radius: np.ndarray
    observed_moments: np.ndarray
    mask: np.ndarray
    observed_labels: np.ndarray
    probabilities: np.ndarray
    alpha: float
    valid: bool
    method: str

    def as_dict(self):
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in self.__dict__.items()}


def simplex_projection(x):
    """Euclidean projection onto a probability simplex."""
    x = np.asarray(x, dtype=float)
    u = np.sort(x)[::-1]
    cssv = np.cumsum(u) - 1.
    positive = u - cssv / np.arange(1, len(u) + 1) > 0
    rho = np.flatnonzero(positive)[-1]
    theta = cssv[rho] / (rho + 1)
    z = np.maximum(x - theta, 0.)
    z /= z.sum()
    return z


def _endpoint_radius(h, pi, level, bernstein):
    use = (h > 0) & (pi < 1)
    if not np.any(use):
        return 0.
    h, pi = h[use], pi[use]
    pos = h * (1. / pi - 1.)
    scale = max(float(np.max(h * np.maximum(1., 1. / pi - 1.))),
                float(np.sqrt(np.sum(h * h * (1. / pi - 1.)))), 1e-30)
    lp, lq = np.log(pi), np.log1p(-pi)

    def bound(logtheta):
        lam = np.exp(logtheta) / scale
        psi = np.maximum(np.logaddexp(lp + lam * pos, lq - lam * h),
                         np.logaddexp(lp - lam * pos, lq + lam * h))
        return float((level + np.maximum(psi, 0).sum()) / lam)

    variance = np.sum(h * h * (1. / pi - 1.))
    b = np.max(h * np.maximum(1., 1. / pi - 1.))
    lam = np.sqrt(2 * level) / (np.sqrt(variance) + b * np.sqrt(2 * level) / 3)
    candidates = [float(bernstein), bound(np.log(lam * scale))]
    fit = minimize_scalar(bound, bounds=(-12., np.log(1e4)), method='bounded',
                          options={'xatol': 1e-8, 'maxiter': 100})
    if fit.success and np.isfinite(fit.fun):
        candidates.append(float(fit.fun))
    result = min(v for v in candidates if np.isfinite(v))
    return result + 1e-12 * (1 + abs(result))


class MomentAudit:
    """Frozen predictions, anchor and normalised finite-cohort targets.

    ``predictions`` has shape (units, experts, classes). ``target_weights`` has
    shape (targets, units), with every row nonnegative and summing to one.
    The first expert is the coordinate origin, and the last K-1 fusion weights
    form reduced coordinates. All losses are one-half squared Euclidean loss.
    """

    def __init__(self, predictions, incumbent, target_weights, categorical=True,
                 target_names=None):
        self.predictions = np.asarray(predictions, dtype=float)
        if self.predictions.ndim != 3:
            raise ValueError('predictions must have shape (n,K,C)')
        self.n, self.K, self.C = self.predictions.shape
        if self.K < 2 or self.C < 2:
            raise ValueError('At least two experts and two classes are required')
        if np.any(~np.isfinite(self.predictions)) or np.min(self.predictions) < -1e-12:
            raise ValueError('Predictions must be finite probabilities')
        if not np.allclose(self.predictions.sum(axis=2), 1., atol=1e-10):
            raise ValueError('Every expert prediction must sum to one')
        self.incumbent = np.asarray(incumbent, dtype=float)
        if self.incumbent.shape != (self.K,) or np.min(self.incumbent) < 0 or not np.isclose(self.incumbent.sum(), 1.):
            raise ValueError('incumbent must belong to the expert simplex')
        self.target_weights = np.asarray(target_weights, dtype=float)
        if self.target_weights.ndim != 2 or self.target_weights.shape[1] != self.n:
            raise ValueError('target_weights must have shape (J,n)')
        if np.min(self.target_weights) < 0 or not np.allclose(self.target_weights.sum(axis=1), 1.):
            raise ValueError('Each target must be a nonnegative normalised weight row')
        self.J = self.target_weights.shape[0]
        self.categorical = bool(categorical)
        self.target_names = list(target_names) if target_names is not None else [f'target_{j}' for j in range(self.J)]
        self.anchor_predictions = np.einsum('nkc,k->nc', self.predictions, self.incumbent)
        self.differences = self.predictions[:, 1:, :] - self.predictions[:, :1, :]
        dp = np.einsum('ndc,nc->nd', self.differences, self.anchor_predictions)
        slopes = dp[:, None, :] - self.differences.transpose(0, 2, 1)
        vertex_loss = .5 * (np.sum(self.anchor_predictions**2, axis=1)[:, None] + 1. - 2. * self.anchor_predictions)
        self.vertex_moments = np.concatenate((slopes, vertex_loss[:, :, None]), axis=2)
        self.item_lower = self.vertex_moments.min(axis=1)
        self.item_upper = self.vertex_moments.max(axis=1)
        if not self.categorical:
            self.item_lower[:, -1] = 0.
        self.gram = .5 * np.einsum('jn,ndc,nec->jde', self.target_weights,
                                  self.differences, self.differences, optimize=True)
        self._radius_cache = {}

    @classmethod
    def from_scalar(cls, predictions, incumbent, target_weights, target_names=None):
        """Embed bounded scalar predictions in a two-class simplex.

        A scalar predictionz is represented by(z,1-z). One-half squared
        Euclidean loss in this embedding equals the ordinary scalar squared
        loss(z-y)^2. Scalar targets use the unrestricted simplex cone model.
        """
        values=np.asarray(predictions,dtype=float)
        if values.ndim!=2 or np.any(~np.isfinite(values)) or np.any((values<0)|(values>1)):
            raise ValueError('Scalar predictions must have shape(n,K) and lie in[0,1]')
        return cls(np.stack((values,1-values),axis=-1),incumbent,target_weights,
                   categorical=False,target_names=target_names)

    @staticmethod
    def labels_from_scalar(values):
        values=np.asarray(values,dtype=float)
        finite=np.isfinite(values)
        if values.ndim!=1 or np.any((values[finite]<0)|(values[finite]>1)):
            raise ValueError('Scalar labels must be a vector with observed values in[0,1]')
        return np.column_stack((values,1-values))

    def item_moments(self, labels):
        labels = np.asarray(labels, dtype=float)
        if labels.shape != (self.n, self.C):
            raise ValueError('labels must have shape (n,C)')
        residual = self.anchor_predictions - labels
        return np.column_stack((np.einsum('ndc,nc->nd', self.differences, residual),
                                .5 * np.sum(residual**2, axis=1)))

    def moments(self, labels):
        return self.target_weights @ self.item_moments(labels)

    def true_risks(self, weights, labels):
        weights = np.asarray(weights, dtype=float)
        prediction = np.einsum('nkc,k->nc', self.predictions, weights)
        return self.target_weights @ (.5 * np.sum((prediction - labels)**2, axis=1))

    def radii(self, probabilities, alpha=.05, method='endpoint_mgf'):
        pi = np.asarray(probabilities, dtype=float)
        if pi.shape != (self.n,) or np.any(pi <= 0) or np.any(pi > 1):
            raise ValueError('Audit probabilities must lie in (0,1]')
        if not 0 < alpha < 1:
            raise ValueError('alpha must lie in (0,1)')
        key = (pi.tobytes(), float(alpha), method)
        if key in self._radius_cache:
            return self._radius_cache[key].copy()
        halfwidth = self.target_weights[:, :, None] * (self.item_upper - self.item_lower)[None, :, :] / 2
        flat = halfwidth.transpose(0, 2, 1).reshape(self.J * self.K, self.n)
        levels = np.full((self.J, self.K), np.log(2 * self.J * self.K / alpha))
        levels[:, -1] = np.log(self.J * self.K / alpha)
        levels = levels.ravel()
        variance = (flat * flat) @ (1. / pi - 1.)
        factor = np.where(pi == 1, 0., np.maximum(1., 1. / pi - 1.))
        b = np.max(flat * factor, axis=1)
        bern = b * levels / 3 + np.sqrt(2 * variance * levels + (b * levels / 3)**2)
        if method == 'bernstein':
            radius = bern
        elif method == 'endpoint_mgf':
            radius = np.array([_endpoint_radius(h, pi, x, r) for h, x, r in zip(flat, levels, bern)])
        else:
            raise ValueError('Unknown concentration method')
        radius = radius.reshape(self.J, self.K)
        self._radius_cache[key] = radius.copy()
        return radius

    def box(self, observed_labels, mask, probabilities, alpha=.05,
            method='endpoint_mgf', precomputed_radius=None):
        mask = np.asarray(mask, dtype=bool)
        pi = np.asarray(probabilities, dtype=float)
        labels = np.asarray(observed_labels, dtype=float)
        if mask.shape != (self.n,) or labels.shape != (self.n, self.C):
            raise ValueError('Incorrect label or mask shape')
        if np.any((pi == 1) & ~mask):
            raise ValueError('A probability-one unit must be audited')
        if np.any(~np.isfinite(labels[mask])) or np.min(labels[mask], initial=0.) < -1e-12:
            raise ValueError('Observed labels must be finite simplex vectors')
        if not np.allclose(labels[mask].sum(axis=1), 1., atol=1e-10):
            raise ValueError('Observed labels must sum to one')
        if self.categorical and np.any(np.max(labels[mask], axis=1) < 1 - 1e-10):
            raise ValueError('Categorical observations must be one-hot')
        clean_labels = np.zeros_like(labels)
        clean_labels[mask] = labels[mask]
        item = np.zeros((self.n, self.K))
        residual = self.anchor_predictions[mask] - labels[mask]
        item[mask, :-1] = np.einsum('ndc,nc->nd', self.differences[mask], residual)
        item[mask, -1] = .5 * np.sum(residual**2, axis=1)
        observed = self.target_weights @ item
        midpoint = (self.item_lower + self.item_upper) / 2
        estimate = self.target_weights @ midpoint
        estimate += self.target_weights[:, mask] @ ((item[mask] - midpoint[mask]) / pi[mask, None])
        dlo = observed + self.target_weights[:, ~mask] @ self.item_lower[~mask]
        dhi = observed + self.target_weights[:, ~mask] @ self.item_upper[~mask]
        radius = self.radii(pi, alpha, method) if precomputed_radius is None else np.asarray(precomputed_radius)
        lower, upper = np.maximum(estimate - radius, dlo), np.minimum(estimate + radius, dhi)
        lower[:, -1] = dlo[:, -1]
        if mask.all():
            lower, upper, estimate = observed.copy(), observed.copy(), observed.copy()
        # Outward rounding preserves an enclosure at deterministic equalities.
        lower = np.nextafter(lower, -np.inf)
        upper = np.nextafter(upper, np.inf)
        valid = bool(np.all(lower <= upper))
        return AuditBox(lower, upper, estimate, radius, observed, mask.copy(),
                        clean_labels, pi.copy(), float(alpha), valid, method)


class JointSupport:
    """Reusable optimisation model for one fixed audit.

    Modes are ``joint`` (one hidden label variable shared by every target),
    ``targetwise`` (each queried target independently), and ``box``.
    The returned ``upper`` is the minimum of the independently evaluated dual,
    coordinate-box and deterministic domain upper bounds. ``primal_objective``
    and ``primal_residual`` are numerical diagnostics, not lower certificates.
    A finite ``lower`` is returned only after a strict feasibility repair.
    """

    def __init__(self, audit: MomentAudit, box: AuditBox, observed_labels=None,
                 mask=None, mode='joint', solver='CLARABEL', time_limit=120.,
                 verify_primal=False):
        if mode not in ('joint', 'targetwise', 'box'):
            raise ValueError('mode must be joint, targetwise or box')
        self.audit, self.box, self.mode = audit, box, mode
        self.solver, self.time_limit = solver, float(time_limit)
        self.verify_primal = bool(verify_primal)
        if mask is not None and not np.array_equal(mask, box.mask):
            raise ValueError('Support mask differs from audited mask')
        self.hidden = np.flatnonzero(~box.mask)
        self.H = len(self.hidden)
        self._models = {}
        self._centres = {}
        self._cache = {}
        self.build_seconds = 0.
        self.matrix_bytes = 0

    def _model_key(self, target):
        return -1 if self.mode == 'joint' else int(target)

    def _target_ids(self, target):
        return np.arange(self.audit.J) if self.mode == 'joint' else np.array([target])

    def _build_lp(self, target):
        key = self._model_key(target)
        if key in self._models:
            return self._models[key]
        start = time.perf_counter()
        a, b = self.audit, self.box
        ids = self._target_ids(target)
        omega = a.target_weights[ids][:, self.hidden]
        # Row order is target, reduced slope coordinates, incumbent loss.
        block = np.einsum('ji,ick->jkic', omega, a.vertex_moments[self.hidden], optimize=True)
        A = sparse.csr_matrix(block.reshape(len(ids) * a.K, self.H * a.C))
        del block
        lower = (b.lower[ids] - b.observed_moments[ids]).ravel()
        upper = (b.upper[ids] - b.observed_moments[ids]).ravel()
        A_ub = sparse.vstack([A, -A], format='csr')
        b_ub = np.r_[upper, -lower]
        E = sparse.kron(sparse.eye(self.H, format='csr'), np.ones((1, a.C)), format='csr')
        model = dict(A=A, A_ub=A_ub, b_ub=b_ub, E=E, ids=ids,
                     lower=lower, upper=upper)
        self._models[key] = model
        self.build_seconds += time.perf_counter() - start
        self.matrix_bytes += sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes for m in (A, A_ub, E))
        return model

    def _build_socp(self, target):
        key = self._model_key(target)
        if key in self._models:
            return self._models[key]
        import cvxpy as cp
        start = time.perf_counter()
        a, b = self.audit, self.box
        ids = self._target_ids(target)
        mu = cp.Variable((self.H, a.C))
        loss = cp.Variable(self.H)
        p = a.anchor_predictions[self.hidden]
        D = a.differences[self.hidden]
        slope = cp.hstack([cp.sum(cp.multiply(D[:, k, :], p - mu), axis=1)[:, None]
                           for k in range(a.K - 1)])
        item = cp.hstack([slope, loss[:, None]])
        moments = a.target_weights[ids][:, self.hidden] @ item + b.observed_moments[ids]
        lower_constraint = moments >= b.lower[ids]
        upper_constraint = moments <= b.upper[ids]
        constraints = [mu >= 0, cp.sum(mu, axis=1) == 1,
                       .5 * cp.sum(cp.square(p - mu), axis=1) <= loss,
                       loss <= .5 * np.sum(p * p, axis=1) + .5 - cp.sum(cp.multiply(p, mu), axis=1),
                       lower_constraint, upper_constraint]
        direction = cp.Parameter((self.H, a.K))
        problem = cp.Problem(cp.Maximize(cp.sum(cp.multiply(direction, item))), constraints)
        model = dict(problem=problem, direction=direction, mu=mu, loss=loss,
                     lower_constraint=lower_constraint, upper_constraint=upper_constraint, ids=ids)
        self._models[key] = model
        self.build_seconds += time.perf_counter() - start
        self.matrix_bytes += int(a.differences[self.hidden].nbytes + a.target_weights[ids][:, self.hidden].nbytes)
        return model

    def _unit_support(self, unit_directions):
        """Conservative support sum over hidden unit moment bodies."""
        a = self.audit
        directions = np.asarray(unit_directions)
        if self.H == 0:
            return 0., 0.
        values = np.einsum('ick,ik->ic', a.vertex_moments[self.hidden], directions)
        maxima = values.max(axis=1)
        if not a.categorical:
            for i in np.flatnonzero(directions[:, -1] < 0):
                real_i = self.hidden[i]
                slope, beta = directions[i, :-1], directions[i, -1]
                p, D = a.anchor_predictions[real_i], a.differences[real_i]
                Da = slope @ D
                if abs(beta) < 1e-13 * max(1., float(np.max(np.abs(Da)))):
                    # Dropping the negative quadratic term is conservative.
                    maxima[i] = float((slope @ a.vertex_moments[real_i, :, :-1].T).max())
                    continue
                mu = simplex_projection(p + Da / beta)
                residual = p - mu
                value = float(slope @ (D @ residual) + .5 * beta * np.dot(residual, residual))
                gradient = -Da - beta * residual
                gap = max(0., float(gradient.max() - gradient @ mu))
                maxima[i] = value + gap
        total = math.fsum(map(float, maxima))
        magnitude = float(np.sum(np.abs(values).max(axis=1)) + np.sum(np.abs(directions)))
        allowance = 64 * np.finfo(float).eps * (a.K + a.C + a.J + 4) * (1 + magnitude)
        return total + allowance, allowance

    def direct_support(self, target, slope_direction, loss_coefficient=0.):
        vec = np.r_[np.asarray(slope_direction, dtype=float), float(loss_coefficient)]
        const = float(self.box.observed_moments[target] @ vec)
        units = self.audit.target_weights[target, self.hidden, None] * vec[None, :]
        value, allowance = self._unit_support(units)
        return const + value, 2 * allowance

    def box_support(self, target, slope_direction, loss_coefficient=0.):
        vec = np.r_[np.asarray(slope_direction, dtype=float), float(loss_coefficient)]
        value = float(np.where(vec >= 0, vec * self.box.upper[target], vec * self.box.lower[target]).sum())
        return value + 16 * np.finfo(float).eps * (1 + abs(value))

    def _dual_upper(self, target, vec, ids, lp, lm):
        """Evaluate Lagrange weak duality using nonnegative box multipliers."""
        a, b = self.audit, self.box
        lp, lm = np.maximum(np.asarray(lp), 0.), np.maximum(np.asarray(lm), 0.)
        all_direction = np.zeros((a.J, a.K))
        all_direction[target] = vec
        all_direction[ids] += lm - lp
        unit_direction = a.target_weights[:, self.hidden].T @ all_direction
        support, unit_allowance = self._unit_support(unit_direction)
        terms = np.r_[(lp * b.upper[ids]).ravel(), -(lm * b.lower[ids]).ravel(),
                      (all_direction * b.observed_moments).ravel()]
        constant = math.fsum(map(float, terms))
        magnitude = float(np.abs(terms).sum() + np.abs(all_direction).sum())
        # Conservative arithmetic allowance under the usual IEEE floating-point
        # error model. It is recorded separately from the statistical radius.
        allowance = unit_allowance + 128 * np.finfo(float).eps * (a.J * a.K + a.K + a.C + 4) * (1 + magnitude + abs(support))
        return constant + support + allowance, 2 * allowance

    def _repair_primal(self, model, x, objective, observed_const):
        """Strictly interior repair for a lower support bracket.

        A maximum-slack interior point is computed once. An approximate
        optimum is mixed with that interior point until all moment inequalities
        have a positive numerical margin. Degenerate boxes yield no lower
        bracket; a raw objective is never silently treated as a certificate.
        """
        a = self.audit
        x = np.vstack([simplex_projection(z) for z in np.asarray(x).reshape(self.H, a.C)]).ravel()
        A, b = model['A_ub'], model['b_ub']
        margin = 1e-10 * (1 + np.max(np.abs(b), initial=0.))
        violation = float(np.max(A @ x - b, initial=0.))
        if np.max(A @ x - b, initial=-np.inf) <= -margin:
            return float(objective @ x + observed_const) - margin, violation, True
        key = self._model_key(int(model['ids'][0]))
        if key not in self._centres:
            centre_A = sparse.hstack([A, np.ones((A.shape[0], 1))], format='csr')
            centre_E = sparse.hstack([model['E'], np.zeros((self.H, 1))], format='csr')
            centre_fit = linprog(np.r_[np.zeros(self.H * a.C), -1.], A_ub=centre_A, b_ub=b,
                                 A_eq=centre_E, b_eq=np.ones(self.H),
                                 bounds=[(0, 1)] * (self.H * a.C) + [(0, None)], method='highs',
                                 options={'time_limit': self.time_limit, 'primal_feasibility_tolerance': 1e-9,
                                          'dual_feasibility_tolerance': 1e-9})
            if centre_fit.success:
                centre = np.vstack([simplex_projection(z) for z in centre_fit.x[:-1].reshape(self.H, a.C)]).ravel()
                if np.min(b - A @ centre) > margin:
                    self._centres[key] = centre
                else:
                    self._centres[key] = None
            else:
                self._centres[key] = None
        centre = self._centres[key]
        if centre is None:
            return None, violation, False
        slack = b - A @ centre
        residual = A @ x - b
        active = residual > -2 * margin
        mixing = max(0., float(np.max((residual[active] + 2 * margin) / (residual[active] + slack[active]), initial=0.)))
        mixing = min(1., mixing + 1e-8)
        repaired = (1 - mixing) * x + mixing * centre
        if np.min(b - A @ repaired) <= margin:
            return None, violation, False
        lower = float(objective @ repaired + observed_const) - margin * (1 + np.linalg.norm(objective, 1))
        return lower, violation, True

    def support(self, target, slope_direction, loss_coefficient=0.):
        target = int(target)
        slope = np.asarray(slope_direction, dtype=float)
        if not 0 <= target < self.audit.J or slope.shape != (self.audit.K - 1,):
            raise ValueError('Incorrect target or reduced direction shape')
        vec = np.r_[slope, float(loss_coefficient)]
        key = (target, tuple(vec))
        if key in self._cache:
            return dict(self._cache[key], cache_hit=True)
        start = time.perf_counter()
        box_upper = self.box_support(target, slope, loss_coefficient)
        direct_upper, direct_allowance = self.direct_support(target, slope, loss_coefficient)
        fallback_upper = min(box_upper, direct_upper)
        result = dict(upper=fallback_upper, lower=None, gap=None,
                      box_upper=box_upper, direct_upper=direct_upper,
                      dual_upper=None, arithmetic_allowance=direct_allowance,
                      primal_objective=None, primal_residual=None,
                      primal_validated=False, fallback=True, solver_status='not_run',
                      seconds=0., mode=self.mode, cache_hit=False)
        if not self.box.valid:
            result.update(upper=float('inf'), solver_status='invalid_statistical_box')
        elif np.all(vec == 0):
            result.update(upper=0., lower=None, gap=None, fallback=False, solver_status='zero_direction',
                          primal_validated=False, primal_residual=None)
        elif self.H == 0:
            exact = float(self.box.observed_moments[target] @ vec)
            result.update(upper=exact + 1e-12, lower=exact - 1e-12, gap=2e-12,
                          fallback=False, solver_status='census', primal_validated=True, primal_residual=0.)
        elif self.mode != 'box':
            a = self.audit
            observed_const = float(self.box.observed_moments[target] @ vec)
            try:
                if a.categorical:
                    model = self._build_lp(target)
                    q = np.einsum('i,ick,k->ic', a.target_weights[target, self.hidden],
                                  a.vertex_moments[self.hidden], vec).ravel()
                    direct_x = np.zeros((self.H, a.C))
                    direct_x[np.arange(self.H), q.reshape(self.H, a.C).argmax(axis=1)] = 1.
                    direct_x = direct_x.ravel()
                    direct_residual = float(np.max(model['A_ub'] @ direct_x - model['b_ub'], initial=-np.inf))
                    if direct_residual < -1e-10:
                        primal = float(q @ direct_x + observed_const)
                        lower = primal - 1e-10 * (1 + abs(primal))
                        result.update(upper=fallback_upper, lower=lower, gap=max(0., fallback_upper-lower),
                                      primal_objective=primal, primal_residual=0., primal_validated=True,
                                      fallback=False, solver_status='direct_maximiser_feasible',
                                      diagnostic_gap=max(0., fallback_upper-primal),
                                      seconds=time.perf_counter()-start)
                        self._cache[key] = result.copy()
                        return result
                    fit = linprog(-q, A_ub=model['A_ub'], b_ub=model['b_ub'],
                                  A_eq=model['E'], b_eq=np.ones(self.H), bounds=(0, 1), method='highs',
                                  options={'time_limit': self.time_limit, 'primal_feasibility_tolerance': 1e-9,
                                           'dual_feasibility_tolerance': 1e-9})
                    result['solver_status'] = str(fit.status) + ':' + fit.message
                    if fit.success:
                        nr = len(model['ids']) * a.K
                        lp = -fit.ineqlin.marginals[:nr].reshape(-1, a.K)
                        lm = -fit.ineqlin.marginals[nr:].reshape(-1, a.K)
                        dual, allowance = self._dual_upper(target, vec, model['ids'], lp, lm)
                        residual = max(float(np.max(model['A_ub'] @ fit.x - model['b_ub'], initial=0.)),
                                       float(np.max(np.abs(model['E'] @ fit.x - 1), initial=0.)),
                                       float(np.max(-fit.x, initial=0.)))
                        primal = float(q @ fit.x + observed_const)
                        result.update(upper=min(fallback_upper, dual), dual_upper=dual,
                                      arithmetic_allowance=allowance, primal_objective=primal,
                                      primal_residual=residual, fallback=False)
                        if self.verify_primal:
                            lower, _, validated = self._repair_primal(model, fit.x, q, observed_const)
                            result.update(lower=lower, primal_validated=validated)
                            if lower is not None:
                                result['gap'] = max(0., result['upper'] - lower)
                else:
                    model = self._build_socp(target)
                    model['direction'].value = a.target_weights[target, self.hidden, None] * vec
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', UserWarning)
                        model['problem'].solve(solver=self.solver, warm_start=True,
                                               tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9,
                                               max_iter=500)
                    result['solver_status'] = str(model['problem'].status)
                    if model['problem'].status in ('optimal', 'optimal_inaccurate'):
                        lp, lm = model['upper_constraint'].dual_value, model['lower_constraint'].dual_value
                        dual, allowance = self._dual_upper(target, vec, model['ids'], lp, lm)
                        mu, loss = model['mu'].value, model['loss'].value
                        residual_vec = a.anchor_predictions[self.hidden] - mu
                        item = np.column_stack((np.einsum('ndc,nc->nd', a.differences[self.hidden], residual_vec), loss))
                        theta = a.target_weights[model['ids']][:, self.hidden] @ item + self.box.observed_moments[model['ids']]
                        cone_lower = .5 * np.sum(residual_vec**2, axis=1)
                        cone_upper = .5 * np.sum(a.anchor_predictions[self.hidden]**2, axis=1) + .5 - np.sum(a.anchor_predictions[self.hidden] * mu, axis=1)
                        residual = max(float(np.max(self.box.lower[model['ids']] - theta, initial=0.)),
                                       float(np.max(theta - self.box.upper[model['ids']], initial=0.)),
                                       float(np.max(cone_lower - loss, initial=0.)),
                                       float(np.max(loss - cone_upper, initial=0.)),
                                       float(np.max(-mu, initial=0.)),
                                       float(np.max(np.abs(mu.sum(axis=1) - 1), initial=0.)))
                        primal = float(model['problem'].value + observed_const)
                        result.update(upper=min(fallback_upper, dual), dual_upper=dual,
                                      arithmetic_allowance=allowance, primal_objective=primal,
                                      primal_residual=residual, fallback=False)
            except (ValueError, RuntimeError, ArithmeticError, ImportError) as exc:
                result['solver_status'] = type(exc).__name__ + ':' + str(exc)
        if result['lower'] is not None and result['lower'] > result['upper']:
            result.update(lower=None, gap=None, primal_validated=False, bracket_warning='inconsistent_primal_dual_bracket')
        if result['primal_objective'] is not None:
            result['diagnostic_gap'] = max(0., result['upper'] - result['primal_objective'])
        else:
            result['diagnostic_gap'] = None
        result['seconds'] = time.perf_counter() - start
        self._cache[key] = result.copy()
        return result

    def interval(self, target, slope_direction, loss_coefficient=0.):
        positive = self.support(target, slope_direction, loss_coefficient)
        negative = self.support(target, -np.asarray(slope_direction), -loss_coefficient)
        return dict(lower=-negative['upper'], upper=positive['upper'],
                    width=positive['upper'] + negative['upper'],
                    positive=positive, negative=negative)

    def risk_bounds(self, weights):
        w = np.asarray(weights, dtype=float)
        if w.shape != (self.audit.K,):
            raise ValueError('Incorrect fusion weight shape')
        x = w[1:] - self.audit.incumbent[1:]
        known = np.einsum('d,jde,e->j', x, self.audit.gram, x)
        reports = [self.support(j, x, 1.) for j in range(self.audit.J)]
        return dict(upper=known + np.array([r['upper'] for r in reports]), reports=reports)

    def contrast_bounds(self, weights, comparator):
        w, u = np.asarray(weights), np.asarray(comparator)
        x, y = w[1:] - self.audit.incumbent[1:], u[1:] - self.audit.incumbent[1:]
        known = np.einsum('d,jde,e->j', x, self.audit.gram, x) - np.einsum('d,jde,e->j', y, self.audit.gram, y)
        reports = [self.support(j, w[1:] - u[1:], 0.) for j in range(self.audit.J)]
        return dict(upper=known + np.array([r['upper'] for r in reports]), reports=reports)

    def contrast_intervals(self, weights, comparator):
        pos = self.contrast_bounds(weights, comparator)
        neg = self.contrast_bounds(comparator, weights)
        return dict(lower=-neg['upper'], upper=pos['upper'], width=pos['upper'] + neg['upper'],
                    positive=pos['reports'], negative=neg['reports'])

    def statistics(self):
        reports = list(self._cache.values())
        gaps = [r['gap'] for r in reports if r['gap'] is not None]
        residuals = [r['primal_residual'] for r in reports if r['primal_residual'] is not None]
        return dict(support_calls=len(reports), fallback_calls=sum(r['fallback'] for r in reports),
                    total_support_seconds=sum(r['seconds'] for r in reports), build_seconds=self.build_seconds,
                    sparse_matrix_bytes=self.matrix_bytes, max_validated_gap=max(gaps, default=None),
                    validated_brackets=len(gaps), max_primal_residual=max(residuals, default=None))
