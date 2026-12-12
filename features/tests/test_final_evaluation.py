import json

import numpy as np
import pandas as pd
import pytest

from src.data import PROJECT_ROOT, YEAR, WISHLISTS, TRAILER, training_csv
from src.final_evaluation import (
    BEST, Candidate, _assert_matching, _eligible, _matrices, _official_model,
    _saved_metrics, _split_from_ids,
)


def test_handoff_saved_scores_and_independent_temporal_protocol():
    directory = PROJECT_ROOT / "participant2"
    if not directory.is_dir():
        pytest.skip("Optional participant 2 handoff is not installed.")
    raw = pd.read_csv(training_csv(), dtype={"id": str})
    fold_config = json.loads((directory / "folds.json").read_text())
    timed_config = json.loads((directory / "temporal_split.json").read_text())
    folds, timed = _split_from_ids(raw, fold_config, timed_config, YEAR)
    assert sum(np.isin(valid, timed[1]).sum() for _, valid in folds) == len(timed[1]) == 1245
    results, _, _ = _saved_metrics(directory, raw, folds, timed)
    assert len(results) == 14
    assert results["baseline"]["oof_auc"] == pytest.approx(0.8857229614257813, abs=1e-14)
    fold_config["folds"][0]["train_ids"].reverse()
    with pytest.raises(ValueError, match="order"):
        _split_from_ids(raw, fold_config, timed_config, YEAR)


def test_official_prepare_then_clip_and_dynamic_categories():
    directory = PROJECT_ROOT / "participant2"
    if not directory.is_dir():
        pytest.skip("Optional participant 2 handoff is not installed.")
    model = _official_model(directory)
    raw = pd.read_csv(training_csv()).iloc[:24].copy()
    raw.loc[0, WISHLISTS] = 100_001
    raw.loc[1, "Жанр"] = None
    prepared = model.prepare(raw, model.CORE)
    assert pd.isna(prepared.loc[0, WISHLISTS])
    train, valid = prepared.iloc[:12], prepared.iloc[12:]
    standard = _matrices(train, valid, Candidate("BEST", BEST), model.CORE)
    enlarged = _matrices(
        train, valid, Candidate("BEST+A01", BEST, ("demand_availability",)), model.CORE
    )
    assert enlarged[2] == ["genre_multiplayer", "demand_availability", "demand_availability_indie"]
    pd.testing.assert_frame_equal(standard[0], enlarged[0][standard[0].columns])
    assert enlarged[0].at[1, "genre_multiplayer"].startswith("[null,")
    assert enlarged[0].at[1, "Жанр"] == "__missing__"
    clipped = _matrices(train, valid, Candidate("BEST+A05", BEST, clip=True), model.CORE)
    assert clipped[0].columns.equals(standard[0].columns)
    assert pd.isna(clipped[0].at[0, WISHLISTS])
    assert clipped[0][TRAILER].max() == pytest.approx(train[TRAILER].quantile(.99))
    assert clipped[1][TRAILER].dropna().le(train[TRAILER].quantile(.99)).all()
    assert pd.isna(prepared.loc[0, WISHLISTS])


def test_reproduction_gate_and_stability_criteria():
    baseline = {"mean_auc": .88, "oof_auc": .88, "temporal_auc": .87,
                **{f"fold_{k}": .88 for k in range(1, 6)}}
    tiny = {key: value+1e-6 for key, value in baseline.items()}
    with pytest.raises(ValueError, match="reproduction gate"):
        _assert_matching(tiny, baseline, "E00")
    assert not _eligible(tiny, baseline, 5)
    assert _eligible({key: value+.001 for key, value in baseline.items()}, baseline, 5)
