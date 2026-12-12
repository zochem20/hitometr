import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dashboard_data import MISSING, PRICE, TRAILER, WISH, WISH_LABELS, market_summary, model_value, wishlists_chart


@pytest.mark.parametrize(("name", "raw", "expected"), [
    (WISH, 12500, 12.5),
    (TRAILER, 50000, 50.0),
    (WISH, 1, .001),
    (WISH, 0, 0.0),
    (TRAILER, None, None),
    (PRICE, 0, 0.0),
    (PRICE, None, None),
    ("Инди-игра", None, None),
    ("Инди-игра", 0, 0),
    ("Жанр", "RPG", "RPG"),
])
def test_model_input(name, raw, expected):
    assert model_value(name, raw) == expected


@pytest.mark.parametrize("value", [-1, 2.5, 100000001])
def test_invalid_absolute_count(value):
    with pytest.raises(ValueError):
        model_value(WISH, value)


def test_wishlist_bands_and_missing():
    train = pd.DataFrame({
        WISH: [0, 4.999, 5, 9.999, 10, 20, 40, 80, 160, 999, None, -1, float("inf")],
        "target": [1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0],
    })
    result = wishlists_chart(train)
    assert result.group.tolist() == [*WISH_LABELS, MISSING]
    assert result.games.tolist() == [2, 2, 1, 1, 1, 1, 2, 3]
    assert result.games.sum() == len(train)
    assert result.hits.sum() == train.target.sum()
    assert result.share.tolist() == [.5, 0, 1, 1, 0, 1, .5, 1 / 3]


def test_empty_group_has_no_share():
    result = wishlists_chart(pd.DataFrame({WISH: [0], "target": [0]}))
    assert result.iloc[0].share == 0
    assert result.iloc[1:].share.isna().all()


def test_analytics_treats_model_outliers_as_missing():
    train = pd.DataFrame({
        WISH: [25, 1_000_000],
        TRAILER: [80, 9_999_999],
        PRICE: [19.99, 9_999.99],
        "Жанр": ["RPG", "RPG"],
        "Инди-игра": [1, 1],
        "Год выпуска": [2024, 2025],
        "target": [1, 0],
    })
    market = market_summary(train)
    for name in ("wishlist", "trailer", "price"):
        groups = market[name].set_index("group")
        assert groups.loc[MISSING, "games"] == 1
        assert groups.loc[MISSING, "hits"] == 0
        assert groups.games.sum() == 2
