import numpy as np
import pandas as pd
import pytest

from src.data import TRAILER, WISHLISTS, clean_games, training_csv
from src.features import GameFeatureEngineer


@pytest.fixture
def engineer():
    # Fixture headers exercise explicit mapping independently of the dataset.
    return GameFeatureEngineer(wishlist_column="a", views_column="b")


def test_zero_demand(engineer):
    X = pd.DataFrame({"a": [0, "0", 3], "b": [0, 3, 0]})
    result = engineer.fit(X).transform(X)
    np.testing.assert_allclose(result["wishlist_log"], [0, 0, np.log(4)])
    np.testing.assert_allclose(result["views_log"], [0, np.log(4), 0])
    np.testing.assert_allclose(result["demand_log_gap"], [0, -np.log(4), np.log(4)])
    assert result[["wishlist_missing", "views_missing"]].eq(0).all().all()


def test_missing_demand(engineer):
    X = pd.DataFrame(
        {"a": pd.array([pd.NA, 0, pd.NA], dtype="Int64"), "b": [0, None, np.nan]}
    )
    result = engineer.fit(X).transform(X)
    assert result["wishlist_missing"].tolist() == [1, 0, 1]
    assert result["views_missing"].tolist() == [0, 1, 1]
    assert result["wishlist_log"].iloc[1] == result["views_log"].iloc[0] == 0
    assert result["demand_log_gap"].isna().all()


@pytest.mark.parametrize("value", [-1, "-0.5", "bad", "", "NaN", np.inf, True])
@pytest.mark.parametrize("column", ["a", "b"])
def test_invalid_values_raise_during_fit_and_transform(engineer, column, value):
    valid = pd.DataFrame({"a": [1], "b": [1]})
    invalid = valid.astype(object)
    invalid.loc[0, column] = value
    message = rf"Column '{column}'.*positions \[0\]"
    with pytest.raises(ValueError, match=message):
        engineer.fit(invalid)
    with pytest.raises(ValueError, match=message):
        engineer.fit(valid).transform(invalid)


def test_preserves_rows_and_input(engineer):
    X = pd.DataFrame({"a": [1, 9, 0], "b": [0, 1, 2]}, index=[4, 4, 2])
    original = X.copy(deep=True)
    result = engineer.fit(X).transform(X)
    pd.testing.assert_frame_equal(X, original)
    pd.testing.assert_index_equal(result.index, X.index)
    np.testing.assert_allclose(result["wishlist_log"], np.log1p([1, 9, 0]))


def test_stable_column_order(engineer):
    X = pd.DataFrame({"a": [1], "b": [2], "extra": [3]})
    expected = [
        "wishlist_log",
        "views_log",
        "demand_log_gap",
        "wishlist_missing",
        "views_missing",
    ]
    engineer.fit(X)
    assert engineer.transform(X).columns.tolist() == expected
    assert engineer.transform(X[["extra", "b", "a"]]).columns.tolist() == expected
    assert engineer.transform(X.iloc[:0]).columns.tolist() == expected


def test_demand_block_can_be_disabled():
    X = pd.DataFrame(index=[3, 1])
    result = GameFeatureEngineer(blocks=()).fit(X).transform(X)
    pd.testing.assert_frame_equal(result, X)


def test_demand_block_requires_explicit_source_columns():
    with pytest.raises(ValueError, match="requires wishlist_column and views_column"):
        GameFeatureEngineer(wishlist_column="", views_column="b").fit(pd.DataFrame())


def test_named_blocks_and_fit_transform():
    X = pd.DataFrame({"n": [2, 4], "i": [1, 0]})
    result = GameFeatureEngineer(
        blocks=("D3",), language_count_column="n", indie_column="i"
    ).fit_transform(X)
    assert result["language_count_x_indie"].tolist() == [2, 0]


def test_real_train_cleaning_and_demand():
    path = training_csv()
    assert path.is_file(), f"Training CSV not found: {path}"

    raw = pd.read_csv(path, encoding="utf-8-sig", dtype={"id": str})
    cleaned = clean_games(raw)
    pd.testing.assert_index_equal(cleaned.index, raw.index)
    pd.testing.assert_index_equal(cleaned.columns, raw.columns)
    pd.testing.assert_frame_equal(cleaned[["id", "target"]], raw[["id", "target"]])
    assert len(cleaned) == len(raw)
    for column in (WISHLISTS, TRAILER):
        assert cleaned.loc[raw[column].lt(0), column].isna().all()
        assert not cleaned[column].lt(0).any()

    original = cleaned.copy(deep=True)
    engineer = GameFeatureEngineer()
    result = engineer.fit_transform(cleaned, cleaned["target"])
    expected = [np.log1p(cleaned[column]) for column in (WISHLISTS, TRAILER)]
    assert result.columns.tolist() == [
        "wishlist_log", "views_log", "demand_log_gap", "wishlist_missing", "views_missing"
    ]
    assert not np.isinf(result.to_numpy()).any()
    pd.testing.assert_index_equal(result.index, cleaned.index)
    pd.testing.assert_frame_equal(cleaned, original)
    np.testing.assert_allclose(result["wishlist_log"], expected[0])
    np.testing.assert_allclose(result["views_log"], expected[1])
    np.testing.assert_allclose(result["demand_log_gap"], expected[0] - expected[1])
    np.testing.assert_array_equal(result["wishlist_missing"], cleaned[WISHLISTS].isna())
    np.testing.assert_array_equal(result["views_missing"], cleaned[TRAILER].isna())
    pd.testing.assert_frame_equal(result, engineer.transform(cleaned[cleaned.columns[::-1]]))


@pytest.fixture
def block_data():
    return pd.DataFrame(
        {
            "a": [0, 20, 100, 0],
            "g": ["Action", "Action", "Puzzle", "Zero"],
            "p": [0, 20, 30, 0],
            "i": [1, 1, 0, 0],
            "e": [0, 1, 1, 0],
            "m": [1, 0, 1, 0],
            "l": [3, 5, 2, 0],
        },
        index=[5, 5, 8, 2],
    )


@pytest.mark.parametrize(
    ("block", "mapping", "expected"),
    [
        ("B", {"wishlist_column": "a", "genre_column": "g"},
         {"wishlist_to_genre_median": [0, 2, 1, np.nan]}),
        ("C", {"price_column": "p", "genre_column": "g", "indie_column": "i"},
         {"price_to_genre_indie_median": [0, 2, 1, np.nan], "is_free": [1, 0, 0, 1]}),
        ("D1", {"wishlist_column": "a", "early_access_column": "e"},
         {"wishlist_log_x_early_access": [0, np.log1p(20), np.log1p(100), 0]}),
        ("D2", {"genre_column": "g", "multiplayer_column": "m"},
         {"multiplayer_x_genre_0": [1, 0, 0, 0], "multiplayer_x_genre_1": [0, 0, 1, 0],
          "multiplayer_x_genre_2": [0, 0, 0, 0], "multiplayer_x_genre_unknown": [0, 0, 0, 0]}),
        ("D3", {"language_count_column": "l", "indie_column": "i"},
         {"language_count_x_indie": [3, 5, 0, 0]}),
    ],
)
def test_blocks_run_independently(block_data, block, mapping, expected):
    X = block_data[list(mapping.values())]
    original = X.copy(deep=True)
    result = GameFeatureEngineer(blocks=(block,), **mapping).fit(X).transform(X)
    pd.testing.assert_frame_equal(
        result, pd.DataFrame(expected, index=X.index, dtype=float)
    )
    pd.testing.assert_frame_equal(X, original)


@pytest.fixture
def all_blocks():
    return GameFeatureEngineer(
        blocks=("D3", "D2", "D1", "C", "B", "demand"),
        wishlist_column="a", views_column="v", genre_column="g",
        price_column="p", indie_column="i", early_access_column="e",
        multiplayer_column="m", language_count_column="l",
    )


def test_validation_never_changes_medians_or_genre_vocabulary(all_blocks, block_data):
    train = block_data.assign(v=12)
    all_blocks.fit(train)
    validation = pd.DataFrame(
        {
            "a": [40, 40, 40, 40, 1_000_000],
            "g": ["Action", "New", None, "Action", "Action"],
            "p": [40, 40, 40, 40, 1_000_000],
            "i": [1, 1, 1, 0, 1],
            "e": [1, 0, 1, None, 1],
            "m": [1, 1, 1, 1, None],
            "l": [2, 2, None, 2, 2],
            "v": [1, 1, 1, 1, 1],
        }
    )
    result = all_blocks.transform(validation)
    np.testing.assert_allclose(result["wishlist_to_genre_median"], [4, 4, 4, 4, 100_000])
    np.testing.assert_allclose(result["price_to_genre_indie_median"], [4, 4, 4, 4, 100_000])
    np.testing.assert_allclose(result["multiplayer_x_genre_unknown"], [0, 1, np.nan, 0, np.nan])
    assert np.isnan(result["wishlist_log_x_early_access"].iloc[3])
    assert np.isnan(result["language_count_x_indie"].iloc[2])
    pd.testing.assert_frame_equal(result.iloc[:1], all_blocks.transform(validation.iloc[:1]))
    assert result.columns[:5].tolist() == [
        "wishlist_log", "views_log", "demand_log_gap", "wishlist_missing", "views_missing"
    ]


def test_empty_medians_and_genre_vocabulary(all_blocks, block_data):
    X = block_data.assign(v=1)
    result = all_blocks.fit(X.iloc[:0]).transform(X)
    assert result["wishlist_to_genre_median"].isna().all()
    assert result["price_to_genre_indie_median"].isna().all()
    assert result["is_free"].tolist() == [1, 0, 0, 1]
    assert result.filter(like="multiplayer_x_genre_").columns.tolist() == [
        "multiplayer_x_genre_unknown"
    ]
    assert result["multiplayer_x_genre_unknown"].tolist() == [1, 0, 1, 0]

    missing = X.assign(a=np.nan, p=np.nan)
    result = all_blocks.fit(missing).transform(missing)
    assert result[["wishlist_to_genre_median", "price_to_genre_indie_median", "is_free"]].isna().all().all()


def test_category_with_no_values_uses_fold_median(block_data):
    X = block_data.assign(a=[None, None, 100, 0], p=[None, None, 30, 0])
    engineer = GameFeatureEngineer(
        blocks=("B", "C"), wishlist_column="a", price_column="p",
        genre_column="g", indie_column="i",
    ).fit(X)
    result = engineer.transform(block_data.iloc[[1]])
    assert result["wishlist_to_genre_median"].iloc[0] == 0.4
    assert result["price_to_genre_indie_median"].iloc[0] == pytest.approx(20 / 15)


def test_pickle_round_trip(all_blocks, block_data, tmp_path):
    import pickle

    X = block_data.assign(v=12)
    all_blocks.fit(X)
    validation = X.assign(g=["New", "Puzzle", None, "Zero"])
    path = tmp_path / "model_artifact.pkl"
    with path.open("wb") as stream:
        pickle.dump({"features": all_blocks}, stream)
    with path.open("rb") as stream:
        restored = pickle.load(stream)["features"]
    pd.testing.assert_frame_equal(
        restored.transform(validation), all_blocks.transform(validation), check_exact=True
    )


@pytest.fixture
def relative_engineer():
    return GameFeatureEngineer(
        blocks=("genre_relative", "price_relative"),
        wishlist_column="a", genre_column="g", price_column="p", indie_column="i",
    )


def test_relative_medians_and_formulas(relative_engineer, block_data):
    result = relative_engineer.fit_transform(block_data)
    np.testing.assert_allclose(result["genre_wishlist_median"], [10, 10, 100, 0])
    np.testing.assert_allclose(result["wishlist_vs_genre"], [1 / 11, 21 / 11, 1, 1])
    np.testing.assert_allclose(result["wishlist_genre_log_gap"], np.log([1 / 11, 21 / 11, 1, 1]))
    np.testing.assert_allclose(result["genre_price_median"], [10, 10, 30, 0])
    np.testing.assert_allclose(result["indie_price_median"], [10, 10, 15, 15])
    np.testing.assert_allclose(result["genre_indie_price_median"], [10, 10, 30, 0])
    np.testing.assert_allclose(result["price_vs_genre"], [1 / 11, 21 / 11, 1, 1])
    np.testing.assert_allclose(result["price_vs_indie"], [1 / 11, 21 / 11, 31 / 16, 1 / 16])
    np.testing.assert_allclose(result["price_vs_genre_indie"], [1 / 11, 21 / 11, 1, 1])
    np.testing.assert_allclose(result["price_genre_indie_log_gap"], np.log([1 / 11, 21 / 11, 1, 1]))
    assert result["is_free"].tolist() == [1, 0, 0, 1]
    assert result["price_missing"].tolist() == [0] * 4
    assert not np.isinf(result.to_numpy()).any()


def test_relative_fallbacks_and_missing_values(relative_engineer, block_data):
    X = pd.DataFrame({
        "a": [1, 1, None, 1], "g": ["New", None, "Action", "Puzzle"],
        "p": [0, 1, None, 2], "i": [1, 0, 0, None],
    })
    result = relative_engineer.fit(block_data).transform(X)
    assert result["genre_wishlist_median"].tolist() == [10, 10, 10, 100]
    assert result["genre_price_median"].tolist() == [10, 10, 10, 30]
    assert result["indie_price_median"].tolist() == [10, 15, 15, 10]
    assert result["genre_indie_price_median"].tolist() == [10] * 4
    assert result["price_missing"].tolist() == [0, 0, 1, 0]
    assert result["is_free"].iloc[0] == 1
    assert result.loc[2, [
        "wishlist_vs_genre", "wishlist_genre_log_gap", "price_vs_genre", "price_vs_indie",
        "price_vs_genre_indie", "price_genre_indie_log_gap", "is_free",
    ]].isna().all()


@pytest.mark.parametrize("empty", [True, False])
def test_relative_empty_statistics(relative_engineer, block_data, empty):
    train = block_data.iloc[:0] if empty else block_data.assign(a=np.nan, p=np.nan)
    result = relative_engineer.fit(train).transform(block_data)
    assert result.drop(columns=["is_free", "price_missing"]).isna().all().all()
    assert result["is_free"].tolist() == [1, 0, 0, 1]


def test_relative_extreme_validation_does_not_change_fitted_medians(relative_engineer, block_data):
    import pickle

    engine = relative_engineer.fit(block_data)
    before = engine.transform(block_data)
    validation = block_data.assign(a=1e300, p=1e300)
    result = engine.transform(validation)
    for column in before.filter(like="_median"):
        pd.testing.assert_series_equal(before[column], result[column])
    assert np.isfinite(result.to_numpy()).all()
    pd.testing.assert_frame_equal(before, engine.transform(block_data), check_exact=True)
    restored = pickle.loads(pickle.dumps(engine))
    pd.testing.assert_frame_equal(result, restored.transform(validation), check_exact=True)
    engine.fit(validation)
    assert (engine.transform(block_data).filter(like="_median") == 1e300).all().all()


def test_relative_independence_order_and_input_immutability(block_data):
    X = block_data.assign(v=12, target=1, id="excluded", **{"Название игры": "excluded"})
    original = X.copy(deep=True)
    params = dict(wishlist_column="a", views_column="v", genre_column="g",
                  price_column="p", indie_column="i")
    blocks = ("demand", "genre_relative", "price_relative")
    separate = [GameFeatureEngineer(blocks=(block,), **params).fit_transform(X) for block in blocks]
    combined = GameFeatureEngineer(blocks=blocks[::-1], **params).fit_transform(X[X.columns[::-1]])
    pd.testing.assert_frame_equal(combined, pd.concat(separate, axis=1))
    pd.testing.assert_index_equal(combined.index, X.index)
    pd.testing.assert_frame_equal(X, original)
    assert not {"target", "id", "Название игры"} & set(combined)


def test_relative_transform_before_fit(relative_engineer, block_data):
    with pytest.raises(RuntimeError, match="Call fit before transform"):
        relative_engineer.transform(block_data)


def test_relative_medians_do_not_overflow(relative_engineer, block_data):
    maximum = np.finfo(float).max
    X = block_data.assign(a=maximum, p=maximum)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        result = relative_engineer.fit_transform(X)
    assert (result.filter(like="_median") == maximum).all().all()
    assert np.isfinite(result.to_numpy()).all()


def test_relative_real_train():
    path = training_csv()
    assert path.is_file(), f"Training CSV not found: {path}"

    columns = ["Жанр", "Инди-игра", "Цена в долларах", WISHLISTS]
    X = clean_games(pd.read_csv(path, usecols=columns))
    train, valid = X.iloc[:5000], X.iloc[5000:]
    engine = GameFeatureEngineer(blocks=("genre_relative", "price_relative")).fit(train)
    result = engine.transform(valid)
    pd.testing.assert_index_equal(result.index, valid.index)
    assert result.shape[1] == 12
    assert not np.isinf(result.to_numpy()).any()
    assert int(result["is_free"].sum()) == int(valid["Цена в долларах"].eq(0).sum())
    for output, value, keys in (
        ("genre_wishlist_median", WISHLISTS, ["Жанр"]),
        ("genre_price_median", "Цена в долларах", ["Жанр"]),
        ("indie_price_median", "Цена в долларах", ["Инди-игра"]),
        ("genre_indie_price_median", "Цена в долларах", ["Жанр", "Инди-игра"]),
    ):
        medians = train.groupby(keys)[value].median()
        expected = valid.join(medians.rename("_median"), on=keys)["_median"]
        np.testing.assert_allclose(result[output], expected.fillna(train[value].median()))


@pytest.fixture
def interactions():
    return GameFeatureEngineer(
        blocks=("early_access_interaction", "multiplayer_genre", "languages_indie"),
        wishlist_column="a", early_access_column="e", genre_column="g",
        multiplayer_column="m", language_count_column="l", indie_column="i",
    )


def test_interaction_formulas(interactions, block_data):
    result = interactions.fit_transform(block_data)
    np.testing.assert_allclose(result["wishlist_early_access"], np.log1p([0, 20, 100, 0]))
    np.testing.assert_allclose(result["wishlist_regular_release"], [0] * 4)
    np.testing.assert_allclose(result["wishlist_vs_release_type"], [1, 21 / 61, 101 / 61, 1])
    np.testing.assert_allclose(result["languages_log"], np.log1p([3, 5, 2, 0]))
    assert result["languages_indie"].tolist() == [3, 5, 0, 0]
    assert result["languages_non_indie"].tolist() == [0, 0, 2, 0]
    np.testing.assert_allclose(result["languages_vs_indie"], [4 / 5, 6 / 5, 3 / 2, 1 / 2])
    assert result["genre_multiplayer"].tolist() == [
        '["Action",1]', '["Action",0]', '["Puzzle",1]', '["Zero",0]'
    ]
    assert result["genre_multiplayer_frequency"].tolist() == [0.25] * 4
    assert interactions.get_categorical_features() == ["genre_multiplayer"]


def test_interaction_missing_unseen_and_empty(interactions, block_data):
    train = block_data.assign(g=['x",0', "Action", "Puzzle", None], m=[1, 0, 1, None])
    X = pd.DataFrame({
        "a": [0, 10, np.nan, 0], "e": [None, 0, 1, 0],
        "g": [None, 'x",0', 'x",0', "null"], "m": [None, 1, 0, None],
        "l": [0, np.nan, 3, 0], "i": [None, 0, 1, 0],
    })
    result = interactions.fit(train).transform(X)
    assert result["genre_multiplayer"].is_unique
    assert result["genre_multiplayer_frequency"].tolist() == [0.25, 0.25, 0, 0]
    assert result["wishlist_early_access"].iloc[:1].isna().all()
    assert pd.isna(result["wishlist_regular_release"].iloc[2])
    assert result["wishlist_regular_release"].iloc[1] == pytest.approx(np.log1p(10))
    assert result["wishlist_vs_release_type"].iloc[0] == pytest.approx(1 / 11)
    assert result["languages_vs_indie"].iloc[0] == pytest.approx(1 / 3.5)
    assert result.loc[0, ["languages_indie", "languages_non_indie"]].isna().all()
    assert result.loc[1, ["languages_log", "languages_vs_indie"]].isna().all()
    empty = interactions.fit(train.iloc[:0]).transform(X)
    assert empty[["wishlist_vs_release_type", "languages_vs_indie"]].isna().all().all()
    assert empty["genre_multiplayer_frequency"].eq(0).all()


def test_interaction_fold_state_round_trip_and_refit(interactions, block_data):
    import pickle

    model = interactions.fit(block_data)
    baseline = model.transform(block_data)
    extreme = block_data.assign(a=1e300, l=1e300, e=0, i=0, g="Action", m=1)
    result = model.transform(extreme)
    assert result["genre_multiplayer_frequency"].eq(0.25).all()
    assert result["wishlist_vs_release_type"].eq(1e300).all()
    assert result["languages_vs_indie"].eq(5e299).all()
    pd.testing.assert_frame_equal(baseline, model.transform(block_data), check_exact=True)
    pd.testing.assert_frame_equal(result, pickle.loads(pickle.dumps(model)).transform(extreme))
    refitted = model.fit_transform(extreme)
    assert (refitted[["genre_multiplayer_frequency", "wishlist_vs_release_type",
                      "languages_vs_indie"]] == 1).all().all()


def test_interaction_all_blocks_schema_independence_and_collisions(block_data):
    from src.features import FEATURE_BLOCKS

    X = block_data.assign(v=12, id="excluded", target=0)
    original = X.copy(deep=True)
    mapping = dict(wishlist_column="a", views_column="v", genre_column="g",
                   price_column="p", indie_column="i", early_access_column="e",
                   multiplayer_column="m", language_count_column="l")
    engine = GameFeatureEngineer(blocks=tuple(reversed(FEATURE_BLOCKS)), **mapping)
    combined = engine.fit_transform(X)
    assert combined.shape == (len(X), 26)
    assert combined.index.equals(X.index)
    assert engine.get_feature_blocks() == FEATURE_BLOCKS
    assert combined.columns.tolist() == [col for cols in FEATURE_BLOCKS.values() for col in cols]
    assert combined.columns.intersection(X.columns).empty
    for block, columns in FEATURE_BLOCKS.items():
        separate = GameFeatureEngineer(blocks=(block,), **mapping)
        pd.testing.assert_frame_equal(combined[list(columns)], separate.fit_transform(X))
        assert separate.get_categorical_features() == (
            ["genre_multiplayer"] if block == "multiplayer_genre" else []
        )
    pd.testing.assert_frame_equal(combined, engine.transform(X[X.columns[::-1]]))
    pd.testing.assert_frame_equal(X, original)
    with pytest.raises(ValueError, match="already exist"):
        engine.transform(X.assign(languages_log=0))


def test_real_train_all_26_features():
    path = training_csv()
    assert path.is_file(), f"Training CSV not found: {path}"
    from src.features import FEATURE_BLOCKS

    X = clean_games(pd.read_csv(path))
    engine = GameFeatureEngineer(blocks=tuple(FEATURE_BLOCKS)).fit(X.iloc[:5000])
    result = engine.transform(X)
    assert result.shape == (len(X), 26)
    assert result.index.equals(X.index)
    assert result.columns.intersection(X.columns).empty
    cat = engine.get_categorical_features()
    assert result[cat[0]].map(lambda value: isinstance(value, str)).all()
    assert not np.isinf(result.drop(columns=cat).to_numpy()).any()


def test_catboost_interaction_smoke(block_data):
    catboost = pytest.importorskip("catboost")
    engine = GameFeatureEngineer(
        blocks=("multiplayer_genre",), genre_column="g", multiplayer_column="m"
    )
    X = engine.fit_transform(block_data)
    model = catboost.CatBoostClassifier(
        iterations=2, verbose=False, allow_writing_files=False, thread_count=1,
        cat_features=engine.get_categorical_features(),
    )
    model.fit(X, [0, 1, 0, 1])
    assert model.predict_proba(X).shape == (4, 2)
