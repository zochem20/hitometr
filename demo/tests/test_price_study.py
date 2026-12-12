from pathlib import Path

import pytest


def test_published_price_study_values(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from price_study import hit_share_differences, price_summary, rpg_sensitivity

    assert price_summary() == {
        "train_price_max_usd": 62.99, "median_hit_price_usd": 20.01, "median_other_price_usd": 10.41,
    }
    assert [round(value * 100, 2) for _, value in hit_share_differences()] == [9.5, -1.43, -0.71]
    low, high, contributions, curves = rpg_sensitivity()
    assert [round(value * 100, 2) for value in (low, high, high - low)] == [59.20, 67.55, 8.35]
    assert [round(value * 100, 2) for _, value in contributions] == [5.11, 3.16, 0.08]
    assert sum(value for _, value in contributions) == pytest.approx(high - low, abs=1e-12)
    assert curves.groupby("model").size().tolist() == [106] * 4
    assert curves.usd.min() == 0 and curves.usd.max() == 100
