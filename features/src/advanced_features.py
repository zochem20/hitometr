"""Opt-in transformations for experiments A01–A05."""

import json
import warnings

import numpy as np
import pandas as pd

from src.data import TRAILER, WISHLISTS
from src.features import GameFeatureEngineer

OUTLIER_DEFAULTS = {
    "wishlist": WISHLISTS,
    "views": TRAILER,
    "team_size": "Размер команды",
    "price": "Цена в долларах",
    "game_size": "Размер игры (ГБ)",
    "language_count": "Количество поддерживаемых языков",
}
OUTLIER_FEATURES = {role: f"{role}_above_p99" for role in OUTLIER_DEFAULTS}
ADVANCED_INPUTS = {
    "demand_availability": ("wishlist", "views", "indie"),
    "demand_residual": ("wishlist", "views"),
    "views_genre_relative": ("views", "genre"),
    "outlier_indicators": tuple(OUTLIER_DEFAULTS),
}
ADVANCED_FEATURE_BLOCKS = {
    "demand_availability": ("demand_availability", "demand_availability_indie"),
    "demand_residual": ("wishlist_log_residual",),
    "views_genre_relative": ("genre_views_median", "views_vs_genre", "views_genre_log_gap"),
    "outlier_indicators": tuple(OUTLIER_FEATURES.values()),
}
ADVANCED_EXPERIMENTS = dict(
    zip(("A01", "A02", "A03", "A04", "A05"), (*ADVANCED_FEATURE_BLOCKS, "outlier_clipping"))
)


def _fit_demand_residual(wishlist, views):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import HuberRegressor

    observed = np.isfinite(wishlist) & np.isfinite(views)
    if observed.sum() < 8:
        return None
    x = np.log1p(views[observed])
    y = np.log1p(wishlist[observed])
    fallback = 0.0, float(np.median(y))
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return fallback
    try:
        with warnings.catch_warnings(), np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            warnings.simplefilter("error", ConvergenceWarning)
            model = HuberRegressor(epsilon=1.35, max_iter=500).fit(x[:, None], y)
    except (ConvergenceWarning, ValueError, FloatingPointError):
        return fallback
    coefficients = float(model.coef_[0]), float(model.intercept_)
    return coefficients if np.isfinite((*coefficients, model.scale_)).all() else fallback


def _demand_residual(wishlist, views, coefficients):
    result = np.full(len(wishlist), np.nan)
    if coefficients is not None:
        slope, intercept = coefficients
        observed = np.isfinite(wishlist) & np.isfinite(views)
        with np.errstate(over="ignore", invalid="ignore"):
            residual = np.log1p(wishlist[observed]) - (
                intercept + slope * np.log1p(views[observed])
            )
        result[observed] = np.where(np.isfinite(residual), residual, np.nan)
    return result


def _percentile99(values):
    observed = values[np.isfinite(values)]
    return float(np.quantile(observed, 0.99)) if observed.size else np.nan


def input_columns(overrides=None):
    columns = {**OUTLIER_DEFAULTS, "genre": "Жанр", "indie": "Инди-игра"}
    overrides = overrides or {}
    return {role: overrides.get(f"{role}_column") or name for role, name in columns.items()}


class AdvancedFeatureEngineer:
    """Return one experimental block with the input row index."""

    def __init__(self, *, block, feature_kwargs=None):
        if block not in ADVANCED_INPUTS:
            raise ValueError(f"Unknown advanced feature block: {block!r}.")
        self.block = block
        self.feature_kwargs = feature_kwargs

    def fit(self, X, y=None):
        names = input_columns(self.feature_kwargs)
        columns = {role: names[role] for role in ADVANCED_INPUTS[self.block]}
        if len(set(columns.values())) != len(columns):
            raise ValueError(f"Block {self.block!r} requires distinct input columns.")
        data = GameFeatureEngineer._read_inputs(X, columns)
        stats = None
        if self.block == "demand_residual":
            stats = _fit_demand_residual(data["wishlist"], data["views"])
        elif self.block == "views_genre_relative":
            stats = GameFeatureEngineer._fit_medians(data["views"], data["genre"])
        elif self.block == "outlier_indicators":
            stats = {role: _percentile99(values) for role, values in data.items()}
        self._fitted = self.block, columns, stats
        return self

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def get_categorical_features(self):
        if not hasattr(self, "_fitted"):
            raise RuntimeError("Call fit before requesting categorical features.")
        return list(ADVANCED_FEATURE_BLOCKS["demand_availability"]) if self._fitted[0] == "demand_availability" else []

    def transform(self, X):
        if not hasattr(self, "_fitted"):
            raise RuntimeError("Call fit before transform.")
        block, columns, stats = self._fitted
        data = GameFeatureEngineer._read_inputs(X, columns)
        if block == "demand_availability":
            modes = np.array(["both", "wishlist_only", "views_only", "neither"], dtype=object)
            mode = modes[2 * np.isnan(data["wishlist"]).astype(np.intp) + np.isnan(data["views"])]
            interaction = [
                json.dumps([label, None if np.isnan(flag) else int(flag)], separators=(",", ":"))
                for label, flag in zip(mode, data["indie"])
            ]
            features = dict(demand_availability=mode, demand_availability_indie=pd.array(interaction, dtype=object))
        elif block == "demand_residual":
            features = {"wishlist_log_residual": _demand_residual(data["wishlist"], data["views"], stats)}
        elif block == "views_genre_relative":
            views = data["views"]
            median = GameFeatureEngineer._lookup_medians(stats, data["genre"])
            features = dict(
                genre_views_median=median,
                views_vs_genre=(views + 1) / (median + 1),
                views_genre_log_gap=np.log1p(views) - np.log1p(median),
            )
        else:
            features = {
                name: np.where(np.isfinite(data[role]) & np.isfinite(stats[role]),
                               data[role] > stats[role], np.nan)
                for role, name in OUTLIER_FEATURES.items()
            }
        collisions = X.columns.intersection(features)
        if len(collisions):
            raise ValueError(f"Generated feature names already exist in input: {collisions.tolist()!r}.")
        return pd.DataFrame(features, index=X.index)


class OutlierClipper:
    """Replace selected cleaned numeric values by min(value, training p99)."""

    def __init__(self, columns):
        self.columns = tuple(columns)

    def fit(self, X):
        self.thresholds_ = {
            column: _percentile99(GameFeatureEngineer._read_counts(X[column]))
            for column in self.columns
        }
        return self

    def transform(self, X):
        if not hasattr(self, "thresholds_"):
            raise RuntimeError("Call fit before clipping.")
        result = X.copy()
        for column, threshold in self.thresholds_.items():
            if np.isfinite(threshold):
                values = GameFeatureEngineer._read_counts(X[column])
                result[column] = np.minimum(values, threshold)
        return result
