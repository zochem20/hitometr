"""Evaluate and integrate Feature Engineer v1 blocks on the existing splits."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from model import TRAILER, WISH, YEAR, create_model, prepare, predict_proba, transform_features
from src.features import FEATURE_BLOCKS, GameFeatureEngineer


PRIMARY = ("demand", "genre_relative", "price_relative")


def fit_candidate(fit, y, columns, parameters, blocks):
    engineer = None
    if blocks:
        engineer = GameFeatureEngineer(
            blocks=blocks, wishlist_column=WISH, views_column=TRAILER,
        ).fit(fit.replace({"Жанр": {"__missing__": None}}))
    matrix = transform_features(fit, columns, engineer)
    estimator = create_model("catboost", matrix.columns, parameters).fit(matrix, y)
    return estimator, engineer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "test", "sample"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results_features"))
    args = parser.parse_args()
    train, test, sample = [pd.read_csv(p, dtype={"id": str})
                           for p in (args.train, args.test, args.sample)]
    for frame in (train, test, sample):
        if frame.id.isna().any() or not frame.id.is_unique:
            raise ValueError("Expected unique and nonempty game IDs")
    if (list(sample.columns) != ["id", "target"] or set(sample.id) != set(test.id)
            or set(train.id) & set(test.id)):
        raise ValueError("Incompatible template or overlapping train/test IDs")

    config = json.loads((args.baseline / "model_config.json").read_text(encoding="utf-8"))
    columns, parameters = config["features"], config["parameters"]
    x, y = prepare(train, columns), train.target
    folds = pd.read_csv(args.baseline / "folds.csv", dtype={"id": str}).set_index("id").fold
    if not folds.index.is_unique or set(folds.index) != set(train.id) or set(folds) != set(range(1, 6)):
        raise ValueError("Saved folds must assign every training ID exactly once to folds 1–5")
    fold = folds.loc[train.id].to_numpy()
    temporal_fit = train[YEAR].between(2012, 2023)
    temporal_valid = train[YEAR].between(2024, 2025)
    oof = train[["id", "target"]].assign(fold=fold)
    timed = train.loc[temporal_valid, ["id", "target"]].copy()

    rows = []

    def evaluate(blocks):
        name = "+".join(blocks) or "baseline"
        fold_scores = []
        probabilities = np.empty(len(train))
        for number in range(1, 6):
            fit, valid = fold != number, fold == number
            model, engineer = fit_candidate(x.loc[fit], y[fit], columns, parameters, blocks)
            pred = model.predict_proba(transform_features(x.loc[valid], columns, engineer))[:, 1]
            probabilities[valid] = pred
            fold_scores.append(roc_auc_score(y[valid], pred))
        oof[name] = probabilities
        model, engineer = fit_candidate(x.loc[temporal_fit], y[temporal_fit],
                                        columns, parameters, blocks)
        timed[name] = model.predict_proba(
            transform_features(x.loc[temporal_valid], columns, engineer)
        )[:, 1]
        scores = {
            "experiment": name, "added_features": len(model.feature_names_) - len(columns),
            **{f"fold_{i}": value for i, value in enumerate(fold_scores, 1)},
            "mean_auc": np.mean(fold_scores), "std_auc": np.std(fold_scores, ddof=1),
            "oof_auc": roc_auc_score(y, probabilities),
            "temporal_auc": roc_auc_score(timed.target, timed[name]),
        }
        baseline = rows[0] if rows else scores
        scores["delta_cv"] = scores["mean_auc"] - baseline["mean_auc"]
        scores["delta_temporal"] = scores["temporal_auc"] - baseline["temporal_auc"]
        for i in range(1, 6):
            key = f"fold_{i}"
            scores[f"delta_{key}"] = scores[key] - baseline[key]
        rows.append(scores)
        print(f"{name}: CV {scores['mean_auc']:.6f} ({scores['delta_cv']:+.6f}), "
              f"time {scores['temporal_auc']:.6f} ({scores['delta_temporal']:+.6f})", flush=True)

    evaluate(())
    for block in FEATURE_BLOCKS:
        evaluate((block,))
    for size in (2, 3):
        for blocks in combinations(PRIMARY, size):
            evaluate(blocks)

    def select():
        return max((row for row in rows if row["delta_cv"] >= 0 and row["delta_temporal"] >= 0),
                   key=lambda row: row["mean_auc"])["experiment"]

    best = select()
    for block in FEATURE_BLOCKS:
        if block in PRIMARY:
            continue
        if best != "baseline" and block not in best.split("+"):
            evaluate((*best.split("+"), block))
    selected = select()
    blocks = () if selected == "baseline" else tuple(selected.split("+"))

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).assign(selected=lambda r: r.experiment == selected).to_csv(
        output / "ablation.csv", index=False,
    )
    oof.to_csv(output / "oof_predictions.csv", index=False)
    timed.to_csv(output / "temporal_predictions.csv", index=False)
    model, engineer = fit_candidate(x, y, columns, parameters, blocks)
    model.save_model(str(output / "model.cbm"))
    if engineer is not None:
        joblib.dump(engineer, output / "feature_engineer.joblib")
    (output / "model_config.json").write_text(json.dumps({
        **config, "experiment": selected, "features": model.feature_names_,
        "base_features": columns, "feature_blocks": blocks,
    }, ensure_ascii=False, indent=2) + "\n")

    ordered_test = test.set_index("id").loc[sample.id]
    probability = predict_proba(ordered_test, output)[:, 1]
    if not (np.isfinite(probability) & (probability >= 0) & (probability <= 1)).all():
        raise ValueError("Invalid submission probabilities")
    sample.assign(target=probability).to_csv(output / "submission.csv", index=False)


if __name__ == "__main__":
    main()
