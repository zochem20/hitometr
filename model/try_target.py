"""Evaluate distinct rankers against the current submission with fixed train-only splits."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from maximize import predict
from model import YEAR
from src.challenger import Challenger
from src.rank_model import RankModel


SPECS = [("rbf", .4), ("rbf", 3), ("hist", 10), ("mlp", 8)]


def combine(prior, score, weight):
    if weight == 0:
        return np.asarray(prior)
    return ((1 - weight) * rankdata(prior) + weight * rankdata(score)) / (len(prior) + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    train = pd.read_csv(args.data / "train.csv").set_index("id", verify_integrity=True)
    ref = pd.read_csv("results_improved/oof_predictions.csv").set_index("id").loc[train.index]
    temporal = pd.read_csv("results_improved/temporal_predictions.csv").set_index("id")
    splits = []
    for k in range(1, 6):
        holdout = ref.fold == k
        splits.append((f"fold_{k}", train[~holdout], train[holdout], ref.iloc[:, -1][holdout]))
    splits.append(("time", train[train[YEAR].between(2012, 2023)], train.loc[temporal.index], temporal.iloc[:, -1]))
    rows = []
    for name, fit, valid, previous in splits:
        prior = .65 * previous + .35 * RankModel("quadratic", 5).fit(fit, fit.target).predict_proba(valid)[:,1]
        rows.append(dict(split=name, model="baseline", weight=0, auc=roc_auc_score(valid.target,prior)))
        for kind, penalty in SPECS:
            score = Challenger(kind, penalty).fit(fit, fit.target).score(valid)
            for weight in (.1,.25,.5,1.):
                rows.append(dict(split=name, model=f"{kind}_{penalty}", weight=weight,
                                 auc=roc_auc_score(valid.target,combine(prior,score,weight))))
        print(name, flush=True)
    out = Path("results_target")
    out.mkdir(exist_ok=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(out/"experiments.csv",index=False)
    summary = scores.pivot(index=["model","weight"], columns="split",values="auc")
    summary["cv"] = summary.filter(like="fold_").mean(axis=1)
    summary["objective"] = (summary.cv + summary.time)/2
    print(summary[["cv","time","objective"]].sort_values("objective",ascending=False).to_string())
    baseline = summary.loc[("baseline",0)]
    eligible = summary[(summary.cv > baseline.cv) & (summary.time > baseline.time)]
    if eligible.empty:
        return
    name, weight = eligible.objective.idxmax()
    kind, penalty = next(spec for spec in SPECS if f"{spec[0]}_{spec[1]}" == name)
    challenger = Challenger(kind,penalty).fit(train,train.target)
    joblib.dump(challenger,out/"challenger.joblib")
    (out/"selection.json").write_text(json.dumps(dict(model=name,weight=weight), indent=2))
    sample = pd.read_csv(args.data/"sample_submission_05.csv")
    test = pd.read_csv(args.data/"test.csv").set_index("id",verify_integrity=True)
    assert sample.id.is_unique and set(test.index)==set(sample.id)
    test = test.loc[sample.id]
    proba = combine(predict(test,"results_maximum"),challenger.score(test),weight)
    assert np.isfinite(proba).all() and ((0<=proba)&(proba<=1)).all()
    sample.assign(target=proba).to_csv(out/"submission.csv",index=False)

if __name__ == "__main__":
    main()
