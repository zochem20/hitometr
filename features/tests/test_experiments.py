import csv
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import experiments


def _inputs(tmp_path):
    X = pd.DataFrame({"base": [0] * 8, "a": [1, 4] * 4, "g": ["Action"] * 8})
    return X, [0, 1] * 4, dict(
        folds=[([0, 1], [2, 3]), ([2, 3], [0, 1])],
        temporal_split=([0, 1, 2, 3], [6, 7]),
        base_columns=["base"],
        catboost_params={"iterations": 1},
        random_seed=42,
        feature_kwargs=dict(wishlist_column="a", genre_column="g"),
        candidate_blocks=("B",),
        release_dates=pd.date_range("2020-01-01", periods=len(X)),
        report_dir=tmp_path,
    )


def test_ablation_controls_and_fold_local_fit(tmp_path, monkeypatch):
    fitted = []
    seed_calls = []

    class RecordingEngineer(experiments.GameFeatureEngineer):
        def fit(self, X, y=None):
            fitted.append((self, X.index.tolist()))
            return super().fit(X, y)

    class FakeClassifier:
        classes_ = [0, 1]

        def __init__(self, **params):
            seed_calls.append(params["random_seed"])

        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            column = "wishlist_to_genre_median"
            scores = X[column].to_numpy() / 2 if column in X else np.full(len(X), 0.5)
            return np.column_stack([1 - scores, scores])

    monkeypatch.setattr(experiments, "GameFeatureEngineer", RecordingEngineer)
    monkeypatch.setitem(sys.modules, "catboost", SimpleNamespace(CatBoostClassifier=FakeClassifier))
    X, y, kwargs = _inputs(tmp_path)
    rows = {row["experiment"]: row for row in experiments.run_ablation(X, y, **kwargs)}

    assert rows["baseline"]["fold_roc_auc"] == [0.5, 0.5]
    assert rows["single_B"]["fold_roc_auc"] == [1, 1]
    assert rows["single_B"]["delta_roc_auc"] == 0.5
    assert rows["add_B"]["decision"] == "include"
    assert rows["remove_B"]["control"] == "add_B"
    assert rows["remove_B"]["delta_roc_auc"] == -0.5
    assert rows["temporal_B"]["control"] == "temporal_baseline"
    assert rows["temporal_B"]["feature_count_by_fold"] == [2]
    assert [index for _, index in fitted] == [[0, 1], [2, 3]] * 2 + [[0, 1, 2, 3]] * 2
    assert len({id(engineer) for engineer, _ in fitted}) == len(fitted)
    assert seed_calls == [42] * len(fitted)
    with (tmp_path / "ablation.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == len(rows)
    assert "Выбранная по CV конфигурация: `B`" in (tmp_path / "features_report.md").read_text()


def test_rejects_reuse_of_temporal_validation_rows(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "catboost", SimpleNamespace(CatBoostClassifier=object))
    X, y, kwargs = _inputs(tmp_path)
    kwargs["folds"] = [([0, 1], [6, 7])]
    with pytest.raises(ValueError, match="held out"):
        experiments.run_ablation(X, y, **kwargs)


def test_ablation_passes_generated_catboost_categories(tmp_path, monkeypatch):
    seen = []

    class FakeClassifier:
        classes_ = [0, 1]

        def __init__(self, **params):
            self.categories = params["cat_features"]

        def fit(self, X, y):
            seen.append(self.categories)
            assert all(column in X for column in self.categories)

        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

    monkeypatch.setitem(sys.modules, "catboost", SimpleNamespace(CatBoostClassifier=FakeClassifier))
    X, y, kwargs = _inputs(tmp_path)
    X = X.assign(base="category", multiplayer=[0, 1] * 4)
    kwargs["catboost_params"]["cat_features"] = ["base"]
    kwargs["candidate_blocks"] = ("multiplayer_genre",)
    kwargs["feature_kwargs"]["multiplayer_column"] = "multiplayer"

    experiments.run_ablation(X, y, **kwargs)
    assert seen.count(["base"]) == 3
    assert seen.count(["base", "genre_multiplayer"]) == 3
    assert kwargs["catboost_params"]["cat_features"] == ["base"]
