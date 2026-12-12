"""Fit and evaluate the hit classifier. Run with --help for CLI arguments."""

import argparse
import json
from pathlib import Path

from catboost import CatBoostClassifier
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from inference_artifacts import load_artifact


SEED = 42
YEAR = "Год выпуска"
WISH = "Добавления в список желаемого (тыс.)"
TRAILER = "Просмотры трейлера (тыс.)"
PRICE = "Цена в долларах"
TEAM = "Размер команды"
BUDGET = "Бюджет издателя (тыс.)"
CATEGORIES = ["Жанр", "Игровой движок"]
INTEREST = [WISH, TRAILER]
PRODUCT = [YEAR, "Многопользовательский режим", "Ранний доступ",
           "Поддержка контроллеров", "Количество поддерживаемых языков",
           "Размер игры (ГБ)", "Возрастное ограничение", *CATEGORIES]
BUSINESS = ["Инди-игра", TEAM, PRICE]
CORE = INTEREST + PRODUCT + BUSINESS
LIMITS = {WISH: 100_000, TRAILER: 100_000, PRICE: 1_000, TEAM: 10_000,
          "Количество поддерживаемых языков": 100, "Размер игры (ГБ)": 2_000}
EXTRA = ["log_wishlist_to_trailer", "log_trailer_and_wishlist"]


def prepare(raw, columns):
    features = raw.reindex(columns=[*CORE, BUDGET]).copy()
    for col in features:
        if col in CATEGORIES:
            features[col] = features[col].astype("string").fillna("__missing__").astype(str)
            continue
        values = pd.to_numeric(features[col], errors="coerce")
        if col == YEAR:
            features[col] = values.where(values.between(2012, 2025))
        else:
            features[col] = values.where(values.between(0, LIMITS.get(col, np.inf)) &
                                         np.isfinite(values))
    log_wish = np.log1p(features[WISH])
    log_trailer = np.log1p(features[TRAILER])
    features[EXTRA[0]] = log_wish - log_trailer
    features[EXTRA[1]] = log_wish + log_trailer
    return features[columns]


def _load_catboost(path):
    return CatBoostClassifier().load_model(str(path))


def load_model(directory):
    """Return a fitted classifier and its feature names."""
    directory = Path(directory)
    config = json.loads((directory / "model_config.json").read_text(encoding="utf-8"))
    if config["algorithm"] == "catboost":
        classifier = load_artifact(_load_catboost, directory / "model.cbm")
    else:
        classifier = load_artifact(joblib.load, directory / "model.joblib")
    return classifier, config["features"]


def transform_features(base, columns, engineer):
    """Append engineered features using the fitted fold or final transformer."""
    if engineer is None:
        return base[columns]
    inputs = base.replace({"Жанр": {"__missing__": None}})
    engineered = engineer.transform(inputs)
    return pd.concat([base[columns], engineered], axis=1, verify_integrity=True)


def prepare_for_model(raw, directory):
    """Return the input matrix for an existing model, including for SHAP."""
    directory = Path(directory)
    config = json.loads((directory / "model_config.json").read_text(encoding="utf-8"))
    columns = config.get("base_features", config["features"])
    engineer = (load_artifact(joblib.load, directory / "feature_engineer.joblib")
                if config.get("feature_blocks") else None)
    return transform_features(prepare(raw, columns), columns, engineer)[config["features"]]


def predict_proba(raw, directory):
    """Return an n × 2 array for classes 0 and 1 from an original CSV frame."""
    classifier, _ = load_model(directory)
    return classifier.predict_proba(prepare_for_model(raw, directory))

def create_model(algorithm, columns, params):
    categorical = [col for col in [*CATEGORIES, "genre_multiplayer"] if col in columns]
    if algorithm == "catboost":
        return CatBoostClassifier(
            loss_function="Logloss", random_seed=SEED, thread_count=4,
            verbose=False, allow_writing_files=False, cat_features=categorical,
            **params,
        )
    numeric = [col for col in columns if col not in categorical]
    transformer = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return make_pipeline(transformer, LogisticRegression(max_iter=2_000))


def experiments():
    base = dict(depth=4, iterations=400, learning_rate=0.035, l2_leaf_reg=6)
    return [
        ("cat_interest", "catboost", INTEREST, base),
        ("cat_interest_product", "catboost", INTEREST + PRODUCT, base),
        ("cat_interest_business", "catboost", INTEREST + BUSINESS, base),
        ("cat_core", "catboost", CORE, base),
        ("cat_budget", "catboost", CORE + [BUDGET], base),
        ("cat_interest_transforms", "catboost", CORE + EXTRA, base),
        ("cat_shallow", "catboost", CORE, dict(base, depth=2, iterations=600)),
        ("cat_deep", "catboost", CORE, dict(base, depth=6, iterations=300)),
        ("cat_short", "catboost", CORE, dict(base, iterations=150)),
        ("logistic", "logistic", CORE, {}),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    train, test, sample = [pd.read_csv(p, dtype={"id": str})
                           for p in (args.train, args.test, args.sample)]
    for frame in (train, test, sample):
        if frame["id"].isna().any() or not frame["id"].is_unique:
            raise ValueError("Expected unique, nonempty IDs")
    if (list(sample.columns) != ["id", "target"] or set(sample.id) != set(test.id)
            or set(train.id) & set(test.id)):
        raise ValueError("Incompatible submission template or overlapping train/test IDs")
    y = train["target"]
    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(train, y))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    assignments = train[["id", "target"]].copy()
    for fold, (_, valid) in enumerate(splits, 1):
        assignments.loc[valid, "fold"] = fold
    assignments["fold"] = assignments["fold"].astype(int)
    assignments[["id", "fold"]].to_csv(output / "folds.csv", index=False)

    temporal_train = train[YEAR].between(2012, 2023)
    temporal_valid = train[YEAR].between(2024, 2025)
    timed = train.loc[temporal_valid, ["id", "target"]].copy()
    rows = []
    configs = {spec[0]: spec[1:] for spec in experiments()}
    for name, (algorithm, columns, params) in configs.items():
        x = prepare(train, columns)
        scores = []
        probabilities = np.empty(len(train))
        for fit, valid in splits:
            estimator = create_model(algorithm, columns, params).fit(x.iloc[fit], y.iloc[fit])
            pred = estimator.predict_proba(x.iloc[valid])[:, 1]
            probabilities[valid] = pred
            scores.append(roc_auc_score(y.iloc[valid], pred))
        assignments[name] = probabilities
        estimator = create_model(algorithm, columns, params).fit(x[temporal_train], y[temporal_train])
        timed[name] = estimator.predict_proba(x[temporal_valid])[:, 1]
        rows.append({
            "experiment": name, "algorithm": algorithm,
            "features": json.dumps(columns, ensure_ascii=False),
            "parameters": json.dumps(estimator.get_all_params() if algorithm == "catboost"
                                     else {"C": 1.0, "max_iter": 2000}),
            **{f"fold_{i}": score for i, score in enumerate(scores, 1)},
            "mean_auc": np.mean(scores), "std_auc": np.std(scores, ddof=1),
            "oof_auc": roc_auc_score(y, probabilities),
            "temporal_auc": roc_auc_score(timed.target, timed[name]),
        })
        print(name, f"CV={rows[-1]['mean_auc']:.6f}", f"time={rows[-1]['temporal_auc']:.6f}", flush=True)

    scores = pd.DataFrame(rows).sort_values("mean_auc", ascending=False)
    scores.to_csv(output / "experiments.csv", index=False)
    assignments.to_csv(output / "oof_predictions.csv", index=False)
    timed.to_csv(output / "temporal_predictions.csv", index=False)

    # Select the best CatBoost by mean CV AUC. The time split is a separate check.
    selected = scores.loc[scores.algorithm == "catboost", "experiment"].iloc[0]
    algorithm, columns, params = configs[selected]
    x = prepare(train, columns)
    estimator = create_model(algorithm, columns, params).fit(x[temporal_train], y[temporal_train])
    importance = permutation_importance(estimator, x[temporal_valid], y[temporal_valid],
                                        scoring="roc_auc", n_repeats=8, random_state=SEED)
    pd.DataFrame({"feature": columns, "mean_auc_drop": importance.importances_mean,
                  "std_auc_drop": importance.importances_std}
                 ).sort_values("mean_auc_drop", ascending=False).to_csv(
                     output / "temporal_importance.csv", index=False)

    estimator.fit(x, y)
    if algorithm == "catboost":
        estimator.save_model(str(output / "model.cbm"))
    else:
        joblib.dump(estimator, output / "model.joblib")
    (output / "model_config.json").write_text(json.dumps({
        "experiment": selected, "algorithm": algorithm, "features": columns, "parameters": params,
    }, ensure_ascii=False, indent=2) + "\n")

    ordered_test = test.set_index("id").loc[sample.id]
    probability = predict_proba(ordered_test, output)[:, 1]
    if not (np.isfinite(probability) & (probability >= 0) & (probability <= 1)).all():
        raise ValueError("Invalid submission probabilities")
    sample.assign(target=probability).to_csv(output / "submission.csv", index=False)


if __name__ == "__main__":
    main()
