"""Smooth demand model with training-fold-only regression imputation."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from model import BUDGET, CATEGORIES, CORE, PRICE, TEAM, TRAILER, WISH, prepare


class DemandModel:
    def __init__(self, knots=0, regularization=0.25):
        self.knots = knots
        self.regularization = regularization

    def _design(self, raw, fit=False):
        frame = prepare(raw, CORE + [BUDGET])
        cat = frame[CATEGORIES]
        numeric = frame.drop(columns=CATEGORIES)
        for col in (WISH, TRAILER, TEAM, BUDGET, "Размер игры (ГБ)"):
            numeric[col] = np.log1p(numeric[col])
        numeric["free"] = (numeric[PRICE] == 0).astype(float)
        if fit:
            self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cat)
            self.medians = numeric.median()
        categories = self.encoder.transform(cat)
        missing = numeric.isna().astype(float)
        values = numeric.fillna(self.medians).copy()
        if fit:
            self.imputers = {}
        # Predict each missing demand indicator from the other observed fields.
        for col in (WISH, TRAILER):
            predictors = np.column_stack([numeric.drop(columns=col).fillna(self.medians),
                                          missing.drop(columns=col), categories])
            observed = numeric[col].notna()
            if fit:
                self.imputers[col] = Ridge(alpha=5).fit(predictors[observed], numeric.loc[observed, col])
            if (~observed).any():
                values.loc[~observed, col] = self.imputers[col].predict(predictors[~observed])
        components = [values, categories, missing]
        if self.knots:
            smooth = values[[WISH, TRAILER, TEAM, PRICE, "Размер игры (ГБ)"]]
            if fit:
                self.spline = SplineTransformer(n_knots=self.knots, knots="quantile",
                                                degree=2, include_bias=False).fit(smooth)
            components.append(self.spline.transform(smooth))
        return np.column_stack(components)

    def fit(self, raw, y):
        matrix = self._design(raw, fit=True)
        self.scaler = StandardScaler().fit(matrix)
        self.estimator = LogisticRegression(C=self.regularization, solver="liblinear",
                                            max_iter=1000, random_state=42)
        self.estimator.fit(self.scaler.transform(matrix), y)
        return self

    def predict_proba(self, raw):
        return self.estimator.predict_proba(self.scaler.transform(self._design(raw)))
