"""Small regularized models designed for the available signals."""
import numpy as np
from sklearn.preprocessing import StandardScaler

from model import BUDGET, CATEGORIES, CORE, PRICE, TEAM, TRAILER, WISH, YEAR, prepare
from src.probit import ProbitDemand


class RankModel(ProbitDemand):
    def __init__(self, variant, penalty):
        super().__init__(penalty)
        self.variant = variant

    def _matrix(self, raw, fit=False):
        frame = prepare(raw, CORE + [BUDGET])
        self.knots = 3 if self.variant == "smooth" else 0
        base = self._design(raw, fit=fit)
        numeric = frame.drop(columns=CATEGORIES)
        positions = [numeric.columns.get_loc(c) for c in (WISH, TRAILER, PRICE)]
        wish, views, price = base[:, positions].T
        missing_wish, missing_views = frame[[WISH, TRAILER]].isna().to_numpy().T
        # The tails distinguish a genuine high-demand launch from an imputed value.
        extras = np.column_stack([wish * missing_wish, views * missing_views,
                                  wish * missing_views, views * missing_wish,
                                  np.log1p(price), wish * np.log1p(price)])
        if self.variant == "quadratic":
            extras = np.column_stack([extras, (wish - 2.5)**2, (views - 3.5)**2,
                                      (wish - 2.5)*(views - 3.5)])
        if fit:
            self.scaler = StandardScaler().fit(np.column_stack([base, extras]))
        design = self.scaler.transform(np.column_stack([base, extras]))
        # Shrink fields with little previous support, and stabilize time extrapolation.
        weak = [numeric.columns.get_loc(c) for c in (YEAR, BUDGET, TEAM, "Возрастное ограничение",
                "Размер игры (ГБ)", "Количество поддерживаемых языков")]
        design[:, weak] *= .35
        return np.column_stack([np.ones(len(raw)), design])
