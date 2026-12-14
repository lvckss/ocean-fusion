"""The same convex simplex objective for ensembles larger than eight branches.

No feature/model pruning or outer-score selection. Small ensembles retain
their historical exact enumerator; this solver removes its exponential-size
implementation restriction for the eventual flat research ensemble.
"""
import numpy as np
from scipy.optimize import minimize


def simplex_least_squares_large(gram, cross):
    Q = np.asarray(gram, dtype=np.float64)
    c = np.asarray(cross, dtype=np.float64)
    n = len(c)
    if n < 1 or Q.shape != (n, n) or not np.isfinite(Q).all() or not np.isfinite(c).all():
        raise ValueError('Expected finite square Gram and matching cross vector')
    if not np.allclose(Q, Q.T, atol=1e-12, rtol=1e-10):
        raise ValueError('Expected symmetric Gram')
    Q = (Q + Q.T) / 2
    initial = np.zeros(n); initial[0] = 1.

    def objective(w):
        return float(w @ Q @ w - 2 * c @ w)

    def gradient(w):
        return 2 * (Q @ w - c)

    solution = minimize(objective, initial, jac=gradient, method='SLSQP',
        bounds=[(0., 1.)] * n,
        constraints={'type': 'eq', 'fun': lambda w: float(w.sum() - 1),
                     'jac': lambda w: np.ones(n)},
        options={'ftol': 1e-14, 'maxiter': max(1000, 20 * n)})
    if not np.isfinite(solution.x).all() or solution.x.min() < -1e-9 or not np.isclose(solution.x.sum(), 1, atol=1e-9):
        raise ArithmeticError('No feasible simplex solution from SLSQP')
    weights = np.maximum(solution.x, 0); weights /= weights.sum()
    # Polish the positive support with the exact equality-constrained optimum.
    # This changes neither the candidate set nor the objective. Zero weights
    # remain outcomes of the constrained fit, not model-discard decisions.
    active = np.flatnonzero(weights > 1e-10)
    block = Q[np.ix_(active, active)]
    kkt = np.block([[block, np.ones((len(active), 1))],
                    [np.ones((1, len(active))), np.zeros((1, 1))]])
    rhs = np.r_[c[active], 1.]
    polished = np.linalg.lstsq(kkt, rhs, rcond=1e-12)[0][:-1]
    if polished.min() >= -1e-9 and np.isclose(polished.sum(), 1, atol=1e-8):
        candidate = np.zeros(n); candidate[active] = np.maximum(polished, 0)
        candidate /= candidate.sum()
        if objective(candidate) <= objective(weights) + 1e-14:
            weights = candidate
    grad = gradient(weights)
    violation = float(max(0., -np.min(grad - grad @ weights)))
    if violation > 1e-7:
        raise ArithmeticError(f'Simplex optimality check failed: {violation}; {solution.message}')
    return weights, {'objective_without_constant': objective(weights),
                     'kkt_violation': violation, 'iterations': int(solution.nit),
                     'solver': 'SLSQP on all branches plus equality-support polish'}
