"""Evaluate smooth demand models and blends on the team's fixed splits."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from inference_artifacts import load_artifact
from model import YEAR, predict_proba
from src.demand_model import DemandModel


def predict_improved(raw, directory):
    directory = Path(directory)
    config = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    weight = config["demand_weight"]
    positive = np.zeros(len(raw))
    if weight:
        model = load_artifact(joblib.load, directory / "demand.joblib")
        positive += weight * model.predict_proba(raw)[:, 1]
    if weight < 1:
        positive += (1 - weight) * predict_proba(raw, directory.parent / "results_features")[:, 1]
    return np.column_stack([1 - positive, positive])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sample", default="sample_submission_05.csv")
    args = parser.parse_args()
    previous = Path("results_features")
    output = Path("results_improved")
    output.mkdir(exist_ok=True)
    train = pd.read_csv(args.data / "train.csv").set_index("id", verify_integrity=True)
    old = pd.read_csv(previous / "oof_predictions.csv").set_index("id", verify_integrity=True).loc[train.index]
    temporal_old = pd.read_csv(previous / "temporal_predictions.csv").set_index("id", verify_integrity=True)
    reference = json.loads((previous / "model_config.json").read_text(encoding="utf-8"))["experiment"]
    y = train.target
    folds = old.fold
    oof = old[["fold", "target"]].copy()
    held = train[YEAR].between(2024, 2025)
    temporal = train.loc[held, ["target"]].copy()
    assert y.equals(old.target) and temporal.target.equals(temporal_old.target.loc[temporal.index])
    oof["previous"] = old[reference]
    temporal["previous"] = temporal_old[reference]
    rows = []

    def score(name, knots, weight):
        scores = [roc_auc_score(y[folds == k], oof.loc[folds == k, name]) for k in range(1, 6)]
        rows.append(dict(name=name, knots=knots, demand_weight=weight,
                         mean_auc=np.mean(scores), temporal_auc=roc_auc_score(temporal.target, temporal[name]),
                         **{f"fold_{k}": value for k, value in enumerate(scores, 1)}))

    score("previous", 0, 0)
    for knots in (0, 3, 5, 8):
        pred = pd.Series(index=train.index, dtype=float)
        for fold in range(1, 6):
            valid = folds == fold
            model = DemandModel(knots).fit(train[~valid], y[~valid])
            pred.loc[valid] = model.predict_proba(train[valid])[:, 1]
        fit = train[YEAR].between(2012, 2023)
        model = DemandModel(knots).fit(train[fit], y[fit])
        time_pred = model.predict_proba(train[held])[:, 1]
        for weight in (0.25, 0.5, 0.75, 1.0):
            name = f"demand_{knots}_weight_{weight}"
            oof[name] = weight * pred + (1 - weight) * oof.previous
            temporal[name] = weight * time_pred + (1 - weight) * temporal.previous
            score(name, knots, weight)
    results = pd.DataFrame(rows)
    results.to_csv(output / "experiments.csv", index=False)
    winner = results[results.temporal_auc >= rows[0]["temporal_auc"]].sort_values("mean_auc", ascending=False).iloc[0]
    name = winner["name"]
    config = dict(experiment=name, knots=int(winner.knots), demand_weight=float(winner.demand_weight))
    (output / "selection.json").write_text(json.dumps(config, indent=2))
    if winner.demand_weight:
        joblib.dump(DemandModel(config["knots"]).fit(train, y), output / "demand.joblib")
    oof[["target", "fold", "previous", name]].loc[:, lambda d: ~d.columns.duplicated()].to_csv(output / "oof_predictions.csv")
    temporal[["target", "previous", name]].loc[:, lambda d: ~d.columns.duplicated()].to_csv(output / "temporal_predictions.csv")
    sample = pd.read_csv(args.data / args.sample)
    test = pd.read_csv(args.data / "test.csv").set_index("id", verify_integrity=True)
    assert list(sample) == ["id","target"] and sample.id.is_unique and set(test.index) == set(sample.id)
    pred = predict_improved(test.loc[sample.id], output)[:, 1]
    assert np.isfinite(pred).all() and ((0 <= pred) & (pred <= 1)).all()
    sample.assign(target=pred).to_csv(output / "submission.csv", index=False)
    print(results.sort_values("mean_auc", ascending=False).head().to_string(index=False))
    print(config)


if __name__ == "__main__":
    main()
