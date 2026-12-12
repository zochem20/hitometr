"""Feature engineering for game metadata."""

from __future__ import annotations

from collections import Counter
import json
from numbers import Number

import numpy as np
import pandas as pd


# Iteration order defines the output schema, including when blocks are combined.
BLOCK_INPUTS = {
    "demand": ("wishlist", "views"),
    "B": ("wishlist", "genre"),
    "C": ("price", "genre", "indie"),
    "genre_relative": ("wishlist", "genre"),
    "price_relative": ("price", "genre", "indie"),
    "D1": ("wishlist", "early_access"),
    "D2": ("multiplayer", "genre"),
    "D3": ("language_count", "indie"),
    "early_access_interaction": ("wishlist", "early_access"),
    "multiplayer_genre": ("multiplayer", "genre"),
    "languages_indie": ("language_count", "indie"),
}
FEATURE_BLOCKS = {
    "demand": ("wishlist_log", "views_log", "demand_log_gap", "wishlist_missing", "views_missing"),
    "genre_relative": ("genre_wishlist_median", "wishlist_vs_genre", "wishlist_genre_log_gap"),
    "price_relative": (
        "genre_price_median", "indie_price_median", "genre_indie_price_median",
        "price_vs_genre", "price_vs_indie", "price_vs_genre_indie",
        "price_genre_indie_log_gap", "is_free", "price_missing",
    ),
    "early_access_interaction": (
        "wishlist_early_access", "wishlist_regular_release", "wishlist_vs_release_type",
    ),
    "multiplayer_genre": ("genre_multiplayer", "genre_multiplayer_frequency"),
    "languages_indie": ("languages_log", "languages_indie", "languages_non_indie", "languages_vs_indie"),
}
LEGACY_FEATURE_BLOCKS = {
    "B": ("wishlist_to_genre_median",),
    "C": ("price_to_genre_indie_median", "is_free"),
    "D1": ("wishlist_log_x_early_access",),
    "D3": ("language_count_x_indie",),
}


class GameFeatureEngineer:
    """Return selected feature blocks as a new DataFrame aligned to the input."""

    def __init__(
        self,
        *,
        wishlist_column: str | None = None,
        views_column: str | None = None,
        genre_column: str | None = None,
        price_column: str | None = None,
        indie_column: str | None = None,
        early_access_column: str | None = None,
        multiplayer_column: str | None = None,
        language_count_column: str | None = None,
        blocks: tuple[str, ...] = ("demand",),
    ):
        self.wishlist_column = wishlist_column
        self.views_column = views_column
        self.genre_column = genre_column
        self.price_column = price_column
        self.indie_column = indie_column
        self.early_access_column = early_access_column
        self.multiplayer_column = multiplayer_column
        self.language_count_column = language_count_column
        self.blocks = blocks

    def fit(self, X: pd.DataFrame, y=None) -> "GameFeatureEngineer":
        requested = tuple(self.blocks)
        unknown = [block for block in requested if block not in BLOCK_INPUTS]
        if unknown:
            raise ValueError(f"Unknown feature blocks: {unknown!r}.")
        if len(set(requested)) != len(requested):
            raise ValueError("Feature blocks must be unique.")

        blocks = tuple(block for block in BLOCK_INPUTS if block in requested)
        defaults = {
            "genre": "Жанр", "price": "Цена в долларах", "indie": "Инди-игра",
            "early_access": "Ранний доступ", "multiplayer": "Многопользовательский режим",
            "language_count": "Количество поддерживаемых языков",
        }
        needs_wishlist = self.wishlist_column is None and any(
            "wishlist" in BLOCK_INPUTS[block] for block in blocks
        )
        if needs_wishlist or ("demand" in blocks and self.views_column is None):
            from src.data import TRAILER, WISHLISTS

            defaults.update(wishlist=WISHLISTS, views=TRAILER)
        columns = {}
        for block in blocks:
            roles = BLOCK_INPUTS[block]
            names = tuple(getattr(self, f"{role}_column") for role in roles)
            names = tuple(
                defaults.get(role) if name is None else name
                for role, name in zip(roles, names)
            )
            if any(not isinstance(name, str) or not name for name in names):
                arguments = " and ".join(f"{role}_column" for role in roles)
                raise ValueError(f"The {block} block requires {arguments}.")
            if len(set(names)) != len(names):
                raise ValueError(f"The {block} block requires distinct input columns.")
            columns.update(zip(roles, names))

        data = self._read_inputs(X, columns)
        medians = {}
        if "B" in blocks or "genre_relative" in blocks:
            medians["B"] = self._fit_medians(data["wishlist"], data["genre"])
        if "C" in blocks or "price_relative" in blocks:
            medians["C"] = self._fit_medians(data["price"], data["genre"], data["indie"])
        if "price_relative" in blocks:
            medians["price_by_genre"] = self._fit_medians(data["price"], data["genre"])
            medians["price_by_indie"] = self._fit_medians(data["price"], data["indie"])
        if "early_access_interaction" in blocks:
            medians["release_type"] = self._fit_medians(data["wishlist"], data["early_access"])
        if "languages_indie" in blocks:
            medians["languages_by_indie"] = self._fit_medians(data["language_count"], data["indie"])
        if "multiplayer_genre" in blocks:
            categories = self._multiplayer_categories(data["genre"], data["multiplayer"])
            medians["multiplayer_frequency"] = {
                category: count / len(categories) for category, count in Counter(categories).items()
            }
        genres = ()
        if "D2" in blocks:
            genres = tuple(sorted(set(data["genre"]) - {None}))

        self._fitted_config = (blocks, columns, medians, genres)
        return self

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def get_feature_blocks(self) -> dict[str, tuple[str, ...]]:
        """Return the fitted output schema by block."""
        if not hasattr(self, "_fitted_config"):
            raise RuntimeError("Call fit before requesting the feature schema.")
        blocks, _, _, genres = self._fitted_config
        registry = {**FEATURE_BLOCKS, **LEGACY_FEATURE_BLOCKS}
        registry["D2"] = (
            *(f"multiplayer_x_genre_{position}" for position in range(len(genres))),
            "multiplayer_x_genre_unknown",
        )
        return {block: registry[block] for block in blocks}

    def get_categorical_features(self) -> list[str]:
        """Return generated CatBoost categorical column names in output order."""
        return ["genre_multiplayer"] if "multiplayer_genre" in self.get_feature_blocks() else []

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "_fitted_config"):
            raise RuntimeError("Call fit before transform.")
        blocks, columns, medians, genres = self._fitted_config
        data = self._read_inputs(X, columns)
        features = {}
        if "demand" in blocks:
            wishlist, views = data["wishlist"], data["views"]
            wishlist_log, views_log = np.log1p(wishlist), np.log1p(views)
            features.update(
                wishlist_log=wishlist_log,
                views_log=views_log,
                demand_log_gap=wishlist_log - views_log,
                wishlist_missing=np.isnan(wishlist).astype(np.uint8),
                views_missing=np.isnan(views).astype(np.uint8),
            )
        if "B" in blocks:
            features["wishlist_to_genre_median"] = self._median_ratio(
                data["wishlist"], medians["B"], data["genre"]
            )
        if "C" in blocks:
            price = data["price"]
            features["price_to_genre_indie_median"] = self._median_ratio(
                price, medians["C"], data["genre"], data["indie"]
            )
            features["is_free"] = np.where(np.isnan(price), np.nan, price == 0)
        if "genre_relative" in blocks:
            wishlist = data["wishlist"]
            median = self._lookup_medians(medians["B"], data["genre"])
            features.update(
                genre_wishlist_median=median,
                wishlist_vs_genre=(wishlist + 1) / (median + 1),
                wishlist_genre_log_gap=np.log1p(wishlist) - np.log1p(median),
            )
        if "price_relative" in blocks:
            price, genre, indie = data["price"], data["genre"], data["indie"]
            by_genre = self._lookup_medians(medians["price_by_genre"], genre)
            by_indie = self._lookup_medians(medians["price_by_indie"], indie)
            joint = self._lookup_medians(medians["C"], genre, indie)
            features.update(
                genre_price_median=by_genre,
                indie_price_median=by_indie,
                genre_indie_price_median=joint,
                price_vs_genre=(price + 1) / (by_genre + 1),
                price_vs_indie=(price + 1) / (by_indie + 1),
                price_vs_genre_indie=(price + 1) / (joint + 1),
                price_genre_indie_log_gap=np.log1p(price) - np.log1p(joint),
                is_free=np.where(np.isnan(price), np.nan, price == 0),
                price_missing=np.isnan(price).astype(np.uint8),
            )
        if "D1" in blocks:
            features["wishlist_log_x_early_access"] = (
                np.log1p(data["wishlist"]) * data["early_access"]
            )
        if "D2" in blocks:
            genre, multiplayer = data["genre"], data["multiplayer"]
            missing_genre = pd.isna(genre)
            for position, known_genre in enumerate(genres):
                features[f"multiplayer_x_genre_{position}"] = np.where(
                    missing_genre, np.nan, multiplayer * (genre == known_genre)
                )
            features["multiplayer_x_genre_unknown"] = np.where(
                missing_genre, np.nan, multiplayer * ~np.isin(genre, genres)
            )
        if "D3" in blocks:
            features["language_count_x_indie"] = data["language_count"] * data["indie"]
        if "early_access_interaction" in blocks:
            wishlist, early = data["wishlist"], data["early_access"]
            wishlist_log = np.log1p(wishlist)
            median = self._lookup_medians(medians["release_type"], early)
            features.update(
                wishlist_early_access=wishlist_log * early,
                wishlist_regular_release=wishlist_log * (1 - early),
                wishlist_vs_release_type=(wishlist + 1) / (median + 1),
            )
        if "multiplayer_genre" in blocks:
            categories = self._multiplayer_categories(data["genre"], data["multiplayer"])
            frequencies = medians["multiplayer_frequency"]
            features["genre_multiplayer"] = pd.array(categories, dtype=object)
            features["genre_multiplayer_frequency"] = np.fromiter(
                (frequencies.get(category, 0.0) for category in categories), dtype=float,
                count=len(categories),
            )
        if "languages_indie" in blocks:
            languages, indie = data["language_count"], data["indie"]
            median = self._lookup_medians(medians["languages_by_indie"], indie)
            features.update(
                languages_log=np.log1p(languages),
                languages_indie=languages * indie,
                languages_non_indie=languages * (1 - indie),
                languages_vs_indie=(languages + 1) / (median + 1),
            )
        collisions = X.columns.intersection(features)
        if len(collisions):
            raise ValueError(f"Generated feature names already exist in input: {collisions.tolist()!r}.")
        return pd.DataFrame(features, index=X.index)

    @staticmethod
    def _multiplayer_categories(genres, multiplayer):
        return [
            json.dumps([genre, None if np.isnan(flag) else int(flag)],
                       ensure_ascii=False, separators=(",", ":"))
            for genre, flag in zip(genres, multiplayer)
        ]

    @classmethod
    def _read_inputs(cls, X, columns):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        data = {}
        for role, name in columns.items():
            if name not in X.columns:
                raise ValueError(f"Missing input column {name!r}.")
            values = X[name]
            if not isinstance(values, pd.Series):
                raise ValueError(f"Ambiguous input column {name!r}.")
            if role == "genre":
                data[role] = cls._read_genres(values)
            elif role in ("indie", "early_access", "multiplayer"):
                data[role] = cls._read_flags(values)
            else:
                data[role] = cls._read_counts(values)
        return data

    @staticmethod
    def _read_genres(values):
        present = values.dropna()
        if not present.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"Column {values.name!r} requires non-empty genre labels.")
        return values.astype(object).where(values.notna(), None).to_numpy()

    @staticmethod
    def _read_flags(values):
        present = values.dropna()
        valid = present.map(
            lambda value: isinstance(value, (Number, np.bool_))
            and not isinstance(value, (complex, np.complexfloating))
            and value in (0, 1)
        )
        if not valid.all():
            raise ValueError(f"Column {values.name!r} requires boolean or numeric 0/1 flags.")
        return values.to_numpy(dtype=np.float64, na_value=np.nan)

    @staticmethod
    def _fit_medians(values, *categories):
        valid_values = values[~np.isnan(values)]
        # Scaling avoids overflow when median averages two very large observations.
        scale = 2 if valid_values.size and valid_values.max() > np.finfo(float).max / 2 else 1
        fallback = float(np.median(valid_values / scale) * scale) if valid_values.size else np.nan
        group_columns = list(range(len(categories)))
        frame = pd.DataFrame(dict(zip(group_columns, categories)))
        frame["value"] = values / scale
        # Drop missing values first so a category with no observations uses the fallback.
        groups = frame.dropna(subset=["value"]).groupby(group_columns)["value"].median()
        return (groups * scale).to_dict(), fallback

    @staticmethod
    def _lookup_medians(fitted, *categories):
        groups, fallback = fitted
        keys = zip(*categories) if len(categories) > 1 else categories[0]
        return np.fromiter(
            (groups.get(key, fallback) for key in keys),
            dtype=np.float64,
            count=len(categories[0]),
        )

    @classmethod
    def _median_ratio(cls, values, fitted, *categories):
        denominators = cls._lookup_medians(fitted, *categories)
        return np.divide(
            values,
            denominators,
            out=np.full(len(values), np.nan),
            where=denominators > 0,
        )

    @staticmethod
    def _read_counts(values: pd.Series) -> np.ndarray:
        missing = values.isna().to_numpy()
        if values.dtype.kind in "iuf":
            numeric = values.to_numpy(dtype=np.float64, na_value=np.nan)
        else:
            raw = values.astype(object)
            unsupported = raw.map(
                lambda value: not isinstance(value, (Number, str))
                or isinstance(value, (bool, np.bool_, complex, np.complexfloating))
            ).to_numpy(dtype=bool)
            numeric = pd.to_numeric(raw.mask(unsupported), errors="coerce").to_numpy(
                dtype=np.float64, na_value=np.nan
            )
        invalid = ~missing & (~np.isfinite(numeric) | (numeric < 0))
        if invalid.any():
            positions = np.flatnonzero(invalid)[:5].tolist()
            raise ValueError(
                f"Column {values.name!r} contains invalid demand values at "
                f"zero-based row positions {positions}. Expected finite non-negative "
                "numbers or missing values."
            )
        return numeric
