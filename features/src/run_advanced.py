"""Run independent comparisons A01–A05 on participant 2 inputs."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.advanced_features import (
    ADVANCED_EXPERIMENTS, OUTLIER_DEFAULTS, AdvancedFeatureEngineer,
    OutlierClipper, input_columns,
)
from src.data import PROJECT_ROOT
from src.experiments import _matrices, _roc_auc, _validate_split, write_reports
from src.run_official import prepare_inputs


def _advanced_matrices(train, valid, experiment, base_columns, feature_kwargs, baseline_factory):
    added = None
    if experiment == "A05":
        names = input_columns(feature_kwargs)
        eligible = {names[role] for role in OUTLIER_DEFAULTS}
        clipped_columns = [column for column in base_columns if column in eligible]
        if not clipped_columns:
            raise ValueError("A05 requires at least one of the six numeric outlier inputs in the baseline.")
        clipper = OutlierClipper(clipped_columns).fit(train)
        train, valid = clipper.transform(train), clipper.transform(valid)
    elif experiment != "E00":
        added = AdvancedFeatureEngineer(
            block=ADVANCED_EXPERIMENTS[experiment], feature_kwargs=feature_kwargs
        ).fit(train)

    train_matrix, valid_matrix, _ = _matrices(
        train, valid, (), base_columns, {}, baseline_factory
    )
    if added is None:
        return train_matrix, valid_matrix, []
    matrices = [
        pd.concat([base, added.transform(source)], axis=1)
        for base, source in ((train_matrix, train), (valid_matrix, valid))
    ]
    if not matrices[0].columns.is_unique or not matrices[1].columns.is_unique:
        raise ValueError("Experimental features collide with baseline preprocessing outputs.")
    return matrices[0], matrices[1], added.get_categorical_features()


def run_advanced(
    X, y, *, folds, base_columns, catboost_params, random_seed, feature_kwargs,
    experiments=tuple(ADVANCED_EXPERIMENTS), baseline_factory=None,
    report_dir=PROJECT_ROOT / "reports" / "official_advanced", validate_only=False,
):
    """Run an isolated E00 control and one change per requested experiment."""
    if isinstance(y, pd.Series) and not y.index.equals(X.index):
        raise ValueError("Target index must match the input table.")
    y = np.asarray(y)
    if y.shape != (len(X),) or not pd.Series(y).isin([0, 1]).all():
        raise ValueError("Provide one binary target (0/1) per training row.")
    y = y.astype(np.uint8)
    folds = tuple(_validate_split(split, y) for split in folds)
    if not folds:
        raise ValueError("Provide the shared CV folds.")
    base_columns = tuple(base_columns)
    if not base_columns or len(set(base_columns)) != len(base_columns):
        raise ValueError("Provide unique agreed baseline column names.")
    if {"id", "target", "Название игры"} & set(base_columns):
        raise ValueError("Baseline columns must exclude ID, target and title.")
    experiments = tuple(experiments)
    if not experiments or len(set(experiments)) != len(experiments):
        raise ValueError("Provide unique experiment IDs.")
    if any(experiment not in ADVANCED_EXPERIMENTS for experiment in experiments):
        raise ValueError("Unknown advanced experiment ID.")

    params = dict(catboost_params)
    for name in ("random_seed", "random_state"):
        if name in params and params.pop(name) != random_seed:
            raise ValueError("CatBoost random seed conflicts with the shared seed.")
    params["random_seed"] = random_seed
    params.setdefault("allow_writing_files", False)
    if params.get("use_best_model"):
        raise ValueError("use_best_model requires an inner eval set. Supply agreed fixed iterations.")
    if not validate_only:
        from catboost import CatBoostClassifier

    rows = []
    for experiment in ("E00", *experiments):
        scores, times, counts = [], [], []
        for train, valid in folds:
            train_matrix, valid_matrix, categories = _advanced_matrices(
                X.iloc[train], X.iloc[valid], experiment, base_columns, feature_kwargs, baseline_factory
            )
            if validate_only:
                continue
            fold_params = dict(params)
            if categories:
                baseline_categories = params.get("cat_features")
                fold_params["cat_features"] = [
                    *(baseline_categories if baseline_categories is not None else ()), *categories
                ]
            model = CatBoostClassifier(**fold_params)
            start = perf_counter()
            model.fit(train_matrix, y[train])
            times.append(perf_counter() - start)
            positive = list(model.classes_).index(1)
            scores.append(_roc_auc(y[valid], model.predict_proba(valid_matrix)[:, positive]))
            counts.append(train_matrix.shape[1])
        if validate_only:
            continue
        mean = float(np.mean(scores))
        is_control = experiment == "E00"
        rows.append(dict(
            experiment=experiment, stage="baseline" if is_control else "advanced",
            blocks=() if is_control else (ADVANCED_EXPERIMENTS[experiment],),
            control=None if is_control else "E00", fold_roc_auc=scores,
            mean_roc_auc=mean, std_roc_auc=float(np.std(scores)),
            delta_roc_auc=None if is_control else mean - rows[0]["mean_roc_auc"],
            fit_seconds_by_fold=times, fit_seconds_total=sum(times), feature_count_by_fold=counts,
            decision="reference" if is_control else "review",
        ))
    if not validate_only:
        write_reports(
            report_dir, rows,
            summary=f"Seed: `{random_seed}`. Общих фолдов: {len(folds)}. "
                    "Каждый эксперимент сравнивается отдельно с E00 на тех же фолдах.",
        )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "reports" / "official_advanced")
    parser.add_argument("--experiment", action="append", choices=tuple(ADVANCED_EXPERIMENTS),
                        help="Select one experiment. Repeat for several independent comparisons.")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        X, y, settings = prepare_inputs(args.config, args.folds)
        settings.pop("temporal_split")
        settings.pop("release_dates")
        rows = run_advanced(
            X, y, **settings, experiments=args.experiment or tuple(ADVANCED_EXPERIMENTS),
            report_dir=args.report_dir, validate_only=args.validate_only,
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    if args.validate_only:
        print(f"Inputs and feature matrices validated for {len(settings['folds'])} folds. No classifier fitted.")
    else:
        print(f"Saved {len(rows)} experiment rows in {args.report_dir}.")


if __name__ == "__main__":
    main()
