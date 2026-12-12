import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from team_service import DATA_ARCHIVE, NAMES, ROOT, TEAM, explain_games, score_games
from feature_ablation import fit_candidate
from model import YEAR, prepare, transform_features
from src.demand_model import DemandModel
from src.rank_model import RankModel


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(frame):
    raw = frame[NAMES].astype(object)
    return raw.where(raw.notna(), None).to_dict(orient="records")


def wishlists_chart(train):
    wishlists = train[NAMES[0]].where(train[NAMES[0]].ge(0))
    labels = ["Менее 10", "10–<25", "25–<50", "50–<100", "100 и более"]
    groups = pd.cut(wishlists, [0, 10, 25, 50, 100, np.inf], labels=labels, right=False)
    groups = groups.cat.add_categories(["Пропуск"]).fillna("Пропуск")
    summary = train.groupby(groups, observed=True).target.agg(games="size", hit_share="mean")
    return summary.rename_axis("group").reset_index().to_dict(orient="records")


def temporal_predictions(fit, held, maximum):
    cat = read_json(TEAM / "results_features/model_config.json")
    improved = read_json(TEAM / "results_improved/selection.json")
    columns = cat["base_features"]
    classifier, engineer = fit_candidate(
        prepare(fit, columns), fit.target, columns, cat["parameters"], cat["feature_blocks"],
    )
    transformed = transform_features(prepare(held, columns), columns, engineer)[cat["features"]]
    cat_probability = classifier.predict_proba(transformed)[:, 1]
    demand_probability = DemandModel(improved["knots"]).fit(fit, fit.target).predict_proba(held)[:, 1]
    ratio = improved["demand_weight"]
    prediction = maximum["baseline_weight"] * (ratio * demand_probability + (1 - ratio) * cat_probability)
    for specification, weight in zip(maximum["specs"], maximum["weights"], strict=True):
        prediction += weight * RankModel(*specification).fit(fit, fit.target).predict_proba(held)[:, 1]
    return prediction


def main():
    with ZipFile(DATA_ARCHIVE) as archive, archive.open("train.csv") as data:
        train = pd.read_csv(data)
    selection = read_json(TEAM / "results_maximum/selection.json")
    experiments = pd.read_csv(TEAM / "results_maximum/experiments.csv")
    metrics = experiments[experiments.candidate == selection["candidate"]].groupby("stage").auc.mean()
    fit = train[train[YEAR].between(2012, 2023)]
    held = train[train[YEAR].between(2024, 2025)]
    held_predictions = temporal_predictions(fit, held, selection)
    reproduced_auc = roc_auc_score(held.target, held_predictions)
    wrong_index = int(np.argmax(np.abs(held_predictions - held.target.to_numpy())))
    wrong = held.iloc[wrong_index]

    background = records(train.sample(24, random_state=42))
    sample = records(train.sample(48, random_state=117))
    example = read_json(TEAM / "example.json")
    base, contributions = explain_games([example, *sample], background)
    probability = float(score_games([example])[0])
    assert np.isclose(base[0] + contributions[0].sum(), probability, atol=1e-10)
    report = {
        "name": "Ансамбль CatBoost, логистической и пробит-регрессии",
        "cv": float(metrics["cv"]),
        "confirm": float(metrics["confirm"]),
        "temporal": float(metrics["time"]),
        "temporal_reproduced": float(reproduced_auc),
        "temporal_train": len(fit),
        "temporal_validation": len(held),
        "wishlists": wishlists_chart(train),
        "categories": {name: sorted(train[name].dropna().unique()) for name in ("Жанр", "Игровой движок")},
        "example": example,
        "example_probability": probability,
        "example_base": float(base[0]),
        "example_shap": dict(zip(NAMES, contributions[0], strict=True)),
        "background": background,
        "mean_abs_shap": dict(zip(NAMES, np.abs(contributions[1:]).mean(axis=0), strict=True)),
        "shap_sample": len(sample),
        "mistake": {
            "id": wrong.id,
            "target": int(wrong.target),
            "year": int(wrong[YEAR]),
            "probability": float(held_predictions[wrong_index]),
            "row": records(held.iloc[[wrong_index]])[0],
        },
    }
    (ROOT / "team_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                          encoding="utf-8")
    print(f"Temporal rerun: {reproduced_auc:.8f}, report: {metrics['time']:.8f}, example: {probability:.8f}")


if __name__ == "__main__":
    main()
