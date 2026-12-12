"""Train a shortlist on labeled games and export the strongest new ensemble."""
import argparse
import json
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from inference_artifacts import load_artifact
from feature_ablation import fit_candidate
from improve import predict_improved
from model import YEAR, prepare, transform_features
from src.demand_model import DemandModel
from src.rank_model import RankModel


def predict(raw, directory):
    directory = Path(directory)
    settings = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    candidates = load_artifact(joblib.load, directory / "models.joblib")
    prior = predict_improved(raw, directory.parent / "results_improved")[:, 1]
    result = settings["baseline_weight"] * prior
    for model, weight in zip(candidates, settings["weights"], strict=True):
        result += weight * model.predict_proba(raw)[:, 1]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    train = pd.read_csv(args.data / "train.csv").set_index("id", verify_integrity=True)
    ref = pd.read_csv("results_improved/oof_predictions.csv").set_index("id").loc[train.index]
    temporal = pd.read_csv("results_improved/temporal_predictions.csv").set_index("id")
    confirm = pd.read_csv("results_market/oof_117.csv").set_index("id").loc[train.index]
    assert train.target.equals(ref.target) and train.target.equals(confirm.target)
    assert train.loc[temporal.index, "target"].equals(temporal.target)
    candidates = list(product(["linear", "quadratic", "smooth"], [5, 25, 100]))
    config = json.loads(Path("results_features/model_config.json").read_text(encoding="utf-8"))
    columns = config["base_features"]
    splits = []
    for k in range(1, 6):
        valid = ref.fold == k
        splits.append(("cv", k, train[~valid], train[valid], ref.iloc[:, -1][valid]))
        valid = confirm.fold == k
        fit_data, held = train[~valid], train[valid]
        cat, engineer = fit_candidate(prepare(fit_data, columns), fit_data.target,
                                      columns, config["parameters"], config["feature_blocks"])
        cat_pred = cat.predict_proba(transform_features(prepare(held, columns), columns, engineer))[:, 1]
        demand_pred = DemandModel(3).fit(fit_data, fit_data.target).predict_proba(held)[:, 1]
        splits.append(("confirm", k, fit_data, held, .75*demand_pred + .25*cat_pred))
    splits.append(("time", 1, train[train[YEAR].between(2012, 2023)],
                   train.loc[temporal.index], temporal.iloc[:, -1]))
    rows = []
    for stage, fold, fit, valid, prior in splits:
        probabilities = [RankModel(*spec).fit(fit, fit.target).predict_proba(valid)[:, 1]
                         for spec in candidates]
        mixtures = [("baseline", prior)]
        for spec, pred in zip(candidates, probabilities, strict=True):
            for weight in (.35, .7, 1.):
                mixtures.append((f"{spec[0]}_{spec[1]}_{weight}",
                                 weight * pred + (1 - weight) * prior))
        for weight in (.5, .8, 1.):
            mixtures.append((f"all_{weight}", weight * np.mean(probabilities, axis=0)
                             + (1-weight) * prior))
        for name, pred in mixtures:
            rows.append(dict(stage=stage, fold=fold, candidate=name,
                             auc=roc_auc_score(valid.target, pred)))
    out = Path("results_maximum")
    out.mkdir(exist_ok=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "experiments.csv", index=False)
    summary = scores.groupby(["candidate", "stage"]).auc.mean().unstack()
    comparison = summary.subtract(summary.loc["baseline"])
    ranking = comparison[["cv", "time"]].mean(axis=1).drop("baseline")
    best = ranking.idxmax()
    print(summary.assign(objective=ranking).sort_values("objective", ascending=False).head(8))
    print("Selected:", best, "\n", comparison.loc[best])
    model_name, weight = best.rsplit("_", 1)
    weight = float(weight)
    selected = candidates if model_name == "all" else [
        spec for spec in candidates if f"{spec[0]}_{spec[1]}" == model_name
    ]
    models = [RankModel(*spec).fit(train, train.target) for spec in selected]
    joblib.dump(models, out / "models.joblib")
    (out / "selection.json").write_text(json.dumps(dict(candidate=best,
        specs=selected, baseline_weight=1-weight, weights=[weight/len(models)]*len(models)), indent=2))
    sample = pd.read_csv(args.data / "sample_submission_05.csv")
    test = pd.read_csv(args.data / "test.csv").set_index("id", verify_integrity=True)
    assert list(sample) == ["id", "target"] and sample.id.is_unique and set(test.index)==set(sample.id)
    pred = predict(test.loc[sample.id], out)
    assert np.isfinite(pred).all() and ((0 <= pred) & (pred <= 1)).all()
    sample.assign(target=pred).to_csv(out / "submission.csv", index=False)


if __name__ == "__main__":
    main()
