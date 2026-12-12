"""Regularized probit regression with a separate demand slope for missing signals."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr
from sklearn.preprocessing import StandardScaler

from model import BUDGET, CORE, PRICE, TRAILER, WISH, prepare
from src.demand_model import DemandModel


class ProbitDemand(DemandModel):
    def __init__(self, penalty=15):
        super().__init__(knots=3)
        self.penalty = penalty

    def _matrix(self, raw, fit=False):
        design = self._design(raw, fit=fit)
        cleaned = prepare(raw, CORE + [BUDGET])
        idx = [cleaned.select_dtypes("number").columns.get_loc(col) for col in (WISH, TRAILER)]
        demand = design[:, idx]
        extras = [demand * cleaned[[col]].isna().to_numpy() for col in (WISH, TRAILER)]
        # Similar demand can imply different conversion at different price points.
        extras.append(demand * np.log1p(cleaned[[PRICE]].fillna(self.medians[PRICE]).to_numpy()))
        matrix = np.column_stack([design, *extras])
        if fit:
            self.scaler = StandardScaler().fit(matrix)
        return np.column_stack([np.ones(len(raw)), self.scaler.transform(matrix)])

    def fit(self, raw, y):
        matrix = self._matrix(raw, fit=True)
        signed = matrix * (2 * np.asarray(y, dtype=float)[:, None] - 1)
        def objective(beta):
            margin = np.einsum("ij,j->i", signed, beta)
            log_prob = log_ndtr(margin)
            ratio = np.exp(-0.5 * margin**2 - 0.5 * np.log(2 * np.pi) - log_prob)
            gradient = -np.einsum("ij,i->j", signed, ratio)
            gradient[1:] += self.penalty * beta[1:]
            return -log_prob.sum() + self.penalty * np.sum(beta[1:]**2) / 2, gradient
        result = minimize(objective, np.zeros(matrix.shape[1]), method="L-BFGS-B",
                          jac=True, options={"maxiter": 500, "ftol": 1e-10})
        if not result.success:
            raise RuntimeError(result.message)
        self.beta = result.x
        return self

    def predict_proba(self, raw):
        p = ndtr(np.einsum("ij,j->i", self._matrix(raw), self.beta))
        return np.column_stack([1-p, p])
