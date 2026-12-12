import csv
import pickle
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from src.advanced_features import (
    ADVANCED_FEATURE_BLOCKS, OUTLIER_DEFAULTS, AdvancedFeatureEngineer, OutlierClipper,
)
from src.data import TRAILER, WISHLISTS, clean_games, training_csv
from src.features import FEATURE_BLOCKS
from src.run_advanced import _advanced_matrices, run_advanced


def test_availability_categories_keep_zero_and_missing_distinct():
    X = pd.DataFrame({
        WISHLISTS: [0, 3, np.nan, np.nan],
        TRAILER: [0, np.nan, 2, np.nan],
        "Инди-игра": [1, np.nan, 0, np.nan],
    }, index=[7, 7, 2, 1])
    model = AdvancedFeatureEngineer(block="demand_availability")
    before = X.copy(deep=True)
    result = model.fit_transform(X, y=[1, 0, 0, 1])
    assert result.index.equals(X.index)
    assert result["demand_availability"].tolist() == ["both", "wishlist_only", "views_only", "neither"]
    assert result["demand_availability_indie"].tolist() == [
        '["both",1]', '["wishlist_only",null]', '["views_only",0]', '["neither",null]'
    ]
    assert model.get_categorical_features() == list(result.columns)
    pd.testing.assert_frame_equal(X, before)


def test_huber_residual_and_validation_extremes():
    logs = np.linspace(0, 4, 25)
    train = pd.DataFrame({WISHLISTS: np.expm1(0.3 + 0.8*logs), TRAILER: np.expm1(logs)})
    train.loc[12, WISHLISTS] = 1e15
    model = AdvancedFeatureEngineer(block="demand_residual").fit(train)
    valid = pd.DataFrame({WISHLISTS: [np.expm1(2.4), 1e300, np.nan, 0, 0],
                          TRAILER: [np.expm1(2), 1e300, 3, np.nan, 0]},
                         index=[3, 5, 6, 9, 10])
    probe = model.transform(valid.iloc[[0]])
    assert probe.iloc[0, 0] == pytest.approx(0.5, abs=0.01)
    fitted = pickle.dumps(model)
    result = model.transform(valid)
    pd.testing.assert_frame_equal(probe, result.iloc[[0]])
    assert np.isfinite(result.iloc[[0, 1, 4], 0]).all()
    assert result.iloc[[2, 3], 0].isna().all()
    assert pickle.dumps(model) == fitted
    pd.testing.assert_frame_equal(result, pickle.loads(fitted).transform(valid))
    assert model.get_categorical_features() == []


@pytest.mark.parametrize("case", ["insufficient", "constant_views", "constant_wishlist", "failed_fit"])
def test_huber_edge_cases(case):
    train = pd.DataFrame({WISHLISTS: np.arange(10), TRAILER: np.arange(10)})
    if case == "insufficient":
        train.loc[7:, TRAILER] = np.nan
    elif case == "constant_views":
        train[TRAILER] = 0
    elif case == "constant_wishlist":
        train[WISHLISTS] = 0

    def warn(*args, **kwargs):
        warnings.warn("failed after iteration limit", ConvergenceWarning)

    model = AdvancedFeatureEngineer(block="demand_residual")
    if case == "failed_fit":
        with patch("sklearn.linear_model.HuberRegressor.fit", side_effect=warn):
            model.fit(train)
    else:
        model.fit(train)
    result = model.transform(pd.DataFrame({WISHLISTS: [0], TRAILER: [3]})).iloc[0, 0]
    if case == "insufficient":
        assert np.isnan(result)
    else:
        assert result == pytest.approx(-np.median(np.log1p(train[WISHLISTS])))


def test_views_group_and_global_medians():
    train = pd.DataFrame({TRAILER: [0, 10, 30, np.nan], "Жанр": ["A", "A", "B", "C"]})
    valid = pd.DataFrame({TRAILER: [0, 20, 1e300, 0, np.nan], "Жанр": ["A", "X", "B", "C", None]})
    model = AdvancedFeatureEngineer(block="views_genre_relative").fit(train)
    result = model.transform(valid)
    np.testing.assert_allclose(result["genre_views_median"], [5, 10, 30, 10, 10])
    np.testing.assert_allclose(result["views_vs_genre"], [1/6, 21/11, 1e300/31, 1/11, np.nan])
    np.testing.assert_allclose(result["views_genre_log_gap"], np.log(result["views_vs_genre"]))
    model.fit(train.assign(**{TRAILER: np.nan}))
    assert model.transform(valid).isna().all().all()


def test_p99_indicators_and_clipping_are_separate_and_fold_local():
    X = pd.DataFrame({col: [0, 10, 100, np.nan] for col in OUTLIER_DEFAULTS.values()})
    train, valid = X.iloc[:2], X.iloc[2:]
    original = X.copy(deep=True)
    indicator = AdvancedFeatureEngineer(block="outlier_indicators").fit(train)
    flags = indicator.transform(valid)
    assert flags.iloc[0].eq(1).all()
    assert flags.iloc[1].isna().all()
    assert indicator.transform(train).iloc[0].eq(0).all()
    clipper = OutlierClipper(X.columns).fit(train)
    clipped = clipper.transform(valid)
    assert clipped.iloc[0].eq(9.9).all()
    assert clipped.iloc[1].isna().all()
    assert clipped.index.equals(valid.index)
    pd.testing.assert_frame_equal(X, original)
    pd.testing.assert_frame_equal(clipped, pickle.loads(pickle.dumps(clipper)).transform(valid))
    empty = train.assign(**{WISHLISTS: np.nan})
    assert AdvancedFeatureEngineer(block="outlier_indicators").fit(empty).transform(X)["wishlist_above_p99"].isna().all()
    pd.testing.assert_series_equal(OutlierClipper([WISHLISTS]).fit(empty).transform(X)[WISHLISTS], X[WISHLISTS])


def test_real_train_blocks_and_catboost_smoke():
    from catboost import CatBoostClassifier

    raw = pd.read_csv(training_csv())
    X = clean_games(raw.drop(columns=["target"]))
    train, valid = X.iloc[:5000], X.iloc[5000:]
    assert len(FEATURE_BLOCKS) == 6 and sum(map(len, FEATURE_BLOCKS.values())) == 26
    for block, names in ADVANCED_FEATURE_BLOCKS.items():
        eng = AdvancedFeatureEngineer(block=block).fit(train)
        result = eng.transform(valid)
        assert tuple(result.columns) == names
        assert result.index.equals(valid.index)
        assert result.columns.intersection(X.columns).empty
        assert not np.isinf(result.select_dtypes(include="number").to_numpy()).any()
        pd.testing.assert_frame_equal(result, pickle.loads(pickle.dumps(eng)).transform(valid))
    # Exercise the real CatBoost categorical route without recording metrics.
    head = X.iloc[:96]
    train_matrix, valid_matrix, categories = _advanced_matrices(
        head.iloc[:72], head.iloc[72:], "A01", (TRAILER,), {}, None
    )
    model = CatBoostClassifier(iterations=2, verbose=False, allow_writing_files=False,
                               thread_count=1, cat_features=categories)
    model.fit(train_matrix, raw["target"].iloc[:72])
    assert model.predict_proba(valid_matrix).shape == (24, 2)


def test_advanced_runner_controls_categories_and_schema(tmp_path):
    X = pd.DataFrame({col: np.arange(16) for col in OUTLIER_DEFAULTS.values()})
    X["Инди-игра"] = np.arange(16) % 2
    X["Жанр"] = ["A", "B"] * 8
    seen = []

    class Classifier:
        classes_ = [0, 1]

        def __init__(self, **params):
            self.params = params

        def fit(self, X, y):
            seen.append((tuple(X.columns), self.params.get("cat_features"), self.params["random_seed"]))
            assert len(X) == 8

        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

    settings = dict(folds=[(range(8), range(8, 16))], base_columns=[TRAILER],
                    catboost_params={"iterations": 2}, random_seed=42, feature_kwargs={},
                    report_dir=tmp_path)
    y = X["Инди-игра"]
    with patch("catboost.CatBoostClassifier", Classifier):
        assert run_advanced(X, y, **settings, validate_only=True) == []
        assert not seen and not list(tmp_path.iterdir())
        rows = run_advanced(X, y, **settings)
    assert [row["experiment"] for row in rows] == ["E00", "A01", "A02", "A03", "A04", "A05"]
    assert [row["control"] for row in rows] == [None] + ["E00"] * 5
    assert [row["feature_count_by_fold"][0] for row in rows] == [1, 3, 2, 4, 7, 1]
    assert seen[1][1] == list(ADVANCED_FEATURE_BLOCKS["demand_availability"])
    assert seen[5][0] == seen[0][0]
    clipped_train, clipped_valid, categories = _advanced_matrices(
        X.iloc[:8], X.iloc[8:], "A05", (TRAILER,), {}, None
    )
    assert clipped_train[TRAILER].max() == pytest.approx(6.93)
    assert clipped_valid[TRAILER].eq(clipped_train[TRAILER].max()).all()
    assert categories == []
    with (tmp_path / "ablation.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 6
