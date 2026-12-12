"""Fold-local feature ablations using the team's precomputed positional splits."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.features import BLOCK_INPUTS, FEATURE_BLOCKS, GameFeatureEngineer


RESULT_FIELDS = (
    "experiment", "stage", "blocks", "control", "fold_roc_auc", "mean_roc_auc",
    "std_roc_auc", "delta_roc_auc", "fit_seconds_by_fold", "fit_seconds_total",
    "feature_count_by_fold", "decision",
)


def _positions(indices, size):
    indices = np.asarray(indices)
    if indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices):
        raise ValueError("Splits require non-empty arrays of integer row positions.")
    if (indices < 0).any() or (indices >= size).any() or len(np.unique(indices)) != len(indices):
        raise ValueError("Split positions must be unique and within the training table.")
    return indices


def _validate_split(split, y):
    train, valid = (_positions(part, len(y)) for part in split)
    if np.intersect1d(train, valid).size:
        raise ValueError("Train and validation positions overlap.")
    for part in (train, valid):
        if len(np.unique(y[part])) != 2:
            raise ValueError("Each split partition must contain both target classes.")
    return train, valid


def _roc_auc(y, scores):
    scores = np.asarray(scores)
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("Expected one finite positive-class probability per row.")
    ranks = pd.Series(scores).rank().to_numpy()
    positives = int(y.sum())
    negatives = len(y) - positives
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2)
                 / (positives * negatives))


def _matrices(X_train, X_valid, blocks, base_columns, feature_kwargs, baseline_factory):
    if baseline_factory is None:
        base_train, base_valid = X_train[list(base_columns)], X_valid[list(base_columns)]
    else:
        preprocessing = baseline_factory()
        preprocessing.fit(X_train[list(base_columns)])
        base_train = preprocessing.transform(X_train[list(base_columns)])
        base_valid = preprocessing.transform(X_valid[list(base_columns)])

    engineer = GameFeatureEngineer(blocks=blocks, **feature_kwargs).fit(X_train)
    matrices = []
    for source, base in ((X_train, base_train), (X_valid, base_valid)):
        if not isinstance(base, pd.DataFrame) or not base.index.equals(source.index):
            raise ValueError("Baseline preprocessing must return a row-aligned DataFrame.")
        combined = pd.concat([base, engineer.transform(source)], axis=1)
        if not combined.columns.is_unique or combined.shape[1] == 0:
            raise ValueError("Model features must be non-empty and have unique names.")
        matrices.append(combined)
    if not matrices[0].columns.equals(matrices[1].columns):
        raise ValueError("Training and validation feature schemas differ within a fold.")
    return *matrices, engineer.get_categorical_features()


def run_ablation(
    X: pd.DataFrame,
    y,
    *,
    folds,
    temporal_split,
    base_columns,
    catboost_params,
    random_seed: int,
    feature_kwargs,
    candidate_blocks=tuple(FEATURE_BLOCKS),
    baseline_factory=None,
    release_dates=None,
    report_dir="reports",
    primary_only=False,
    validate_only=False,
):
    """Run on train data only. Split indices are positional, and y uses labels 0 and 1."""
    from catboost import CatBoostClassifier

    if isinstance(y, pd.Series) and not y.index.equals(X.index):
        raise ValueError("Target index must match the input table.")
    y = np.asarray(y)
    if y.shape != (len(X),) or not pd.Series(y).isin([0, 1]).all():
        raise ValueError("Provide one binary target (0/1) per training row.")
    y = y.astype(np.uint8)
    folds = tuple(_validate_split(split, y) for split in folds)
    if not folds:
        raise ValueError("Provide the shared CV folds.")
    temporal = None
    if temporal_split is not None:
        temporal = _validate_split(temporal_split, y)
    elif not primary_only:
        raise ValueError("Provide the independent temporal split for the full ablation.")
    if temporal is not None and any(
        np.intersect1d(part, temporal[1]).size for fold in folds for part in fold
    ):
        raise ValueError("Temporal validation rows must be held out of all CV folds.")
    if temporal is not None and release_dates is not None:
        dates = pd.Series(pd.to_datetime(release_dates, errors="raise", utc=True))
        if len(dates) != len(X):
            raise ValueError("Release dates must align with the training table.")
        train_dates, valid_dates = (dates.iloc[part] for part in temporal)
        if train_dates.isna().any() or valid_dates.isna().any():
            raise ValueError("Provide a date for each temporal split row.")
        if train_dates.max() >= valid_dates.min():
            raise ValueError("All temporal training dates must precede validation dates.")

    base_columns = tuple(base_columns)
    if not base_columns or len(set(base_columns)) != len(base_columns):
        raise ValueError("Provide unique agreed baseline column names.")
    if {"id", "target", "Название игры"} & set(base_columns):
        raise ValueError("Baseline columns must exclude ID, target and title.")
    missing_base = set(base_columns) - set(X.columns)
    if missing_base:
        raise ValueError(f"Unknown baseline columns: {sorted(missing_base)!r}.")
    candidate_blocks = tuple(candidate_blocks)
    if not candidate_blocks or len(set(candidate_blocks)) != len(candidate_blocks):
        raise ValueError("Provide unique candidate blocks.")
    available_blocks = FEATURE_BLOCKS if primary_only else BLOCK_INPUTS
    if any(block not in available_blocks for block in candidate_blocks):
        raise ValueError("Unknown candidate feature block.")

    params = dict(catboost_params)
    for name in ("random_seed", "random_state"):
        if name in params and params.pop(name) != random_seed:
            raise ValueError("CatBoost random seed conflicts with the shared seed.")
    params["random_seed"] = random_seed
    params.setdefault("allow_writing_files", False)
    if params.get("use_best_model"):
        raise ValueError("use_best_model requires an inner eval set. Supply agreed fixed iterations.")

    if validate_only:
        train, valid = folds[0]
        for blocks in [(), *((block,) for block in candidate_blocks)]:
            _matrices(X.iloc[train], X.iloc[valid], blocks, base_columns, feature_kwargs, baseline_factory)
        return []

    rows = []
    scores = {}

    def evaluate(name, stage, blocks, splits, control=None, decision=None):
        blocks = tuple(block for block in BLOCK_INPUTS if block in blocks)
        mode = "temporal" if stage == "temporal" else "cv"
        key = mode, blocks
        if key not in scores:
            fold_scores, times, counts = [], [], []
            for train, valid in splits:
                X_train, X_valid, generated_categories = _matrices(
                    X.iloc[train], X.iloc[valid], blocks, base_columns,
                    feature_kwargs, baseline_factory,
                )
                fold_params = dict(params)
                if generated_categories:
                    categorical = fold_params.get("cat_features")
                    fold_params["cat_features"] = [
                        *(categorical if categorical is not None else ()),
                        *generated_categories,
                    ]
                model = CatBoostClassifier(**fold_params)
                start = perf_counter()
                model.fit(X_train, y[train])
                times.append(perf_counter() - start)
                positive = list(model.classes_).index(1)
                fold_scores.append(_roc_auc(y[valid], model.predict_proba(X_valid)[:, positive]))
                counts.append(X_train.shape[1])
            scores[key] = fold_scores, times, counts
        fold_scores, times, counts = scores[key]
        mean = float(np.mean(fold_scores))
        delta = mean - control["mean_roc_auc"] if control is not None else None
        row = dict(
            experiment=name, stage=stage, blocks=blocks,
            control=control["experiment"] if control is not None else None,
            fold_roc_auc=fold_scores, mean_roc_auc=mean, std_roc_auc=float(np.std(fold_scores)),
            delta_roc_auc=delta, fit_seconds_by_fold=times, fit_seconds_total=sum(times),
            feature_count_by_fold=counts, decision=decision,
        )
        rows.append(row)
        return row

    baseline_name = "E00" if primary_only else "baseline"
    baseline = evaluate(baseline_name, "baseline", (), folds, decision="reference")
    singles = []
    primary_names = {name: f"E{index:02d}" for index, name in enumerate(FEATURE_BLOCKS, 1)}
    for block in candidate_blocks:
        name = primary_names[block] if primary_only else f"single_{block}"
        row = evaluate(name, "single", (block,), folds, baseline)
        row["decision"] = "candidate" if row["delta_roc_auc"] > 0 else "exclude"
        singles.append(row)

    if primary_only:
        write_reports(report_dir, rows, summary=f"Seed: `{random_seed}`. Общих фолдов: {len(folds)}. Контроль E00 для одиночных блоков.")
        return rows

    ranked = sorted(singles, key=lambda row: -row["mean_roc_auc"])
    best = baseline
    for single in ranked:
        if single["decision"] == "exclude":
            continue
        block = single["blocks"][0]
        row = evaluate(f"add_{block}", "forward", (*best["blocks"], block), folds, best)
        row["decision"] = "include" if row["delta_roc_auc"] > 0 else "exclude"
        if row["decision"] == "include":
            best = row

    for block in best["blocks"]:
        reduced = tuple(candidate for candidate in best["blocks"] if candidate != block)
        row = evaluate(f"remove_{block}", "leave_one_out", reduced, folds, best)
        row["decision"] = "retain" if row["delta_roc_auc"] < 0 else "review_removal"

    temporal_baseline = evaluate(
        "temporal_baseline", "temporal", (), (temporal,), decision="reference"
    )
    temporal_candidates = dict.fromkeys((best["blocks"], ranked[0]["blocks"]))
    for blocks in temporal_candidates:
        if blocks:
            evaluate(
                "temporal_" + "_".join(blocks), "temporal", blocks, (temporal,),
                temporal_baseline, "confirmation_only",
            )

    write_reports(
        report_dir, rows,
        summary=(
            f"Seed: `{random_seed}`. Общих фолдов: {len(folds)}. "
            f"Выбранная по CV конфигурация: `{'+'.join(best['blocks']) or 'baseline'}`. "
            f"Проверка хронологии по датам: {'выполнена' if release_dates is not None else 'даты не переданы'}. "
            "Временной сплит использован для проверки конфигураций, выбранных по CV."
        ),
    )
    return rows


def write_reports(report_dir, rows=(), *, blockers=(), summary=""):
    """Write observed results or an empty CSV schema with a blocking-status report."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = tuple(rows)
    with (report_dir / "ablation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (tuple, list)) else value
                for key, value in row.items()
            })

    lines = ["# Абляция игровых признаков", ""]
    if blockers:
        lines.extend(["Эксперименты заблокированы. В CSV сохранены только заголовки.", ""])
        lines.extend(f"- {reason}" for reason in blockers)
    if summary:
        lines.extend(["", summary])
    if rows:
        lines.extend([
            "",
            "| Эксперимент | Блоки | ROC-AUC | σ | Δ к контролю | Fit, с | Признаков по фолдам | Решение |",
            "|---|---|---:|---:|---:|---:|---|---|",
        ])
        for row in rows:
            delta = row["delta_roc_auc"]
            change = "—" if delta is None else f"{delta:+.5f}"
            lines.append(
                f"| {row['experiment']} | {' + '.join(row['blocks']) or '—'} "
                f"| {row['mean_roc_auc']:.5f} | {row['std_roc_auc']:.5f} | {change} "
                f"| {row['fit_seconds_total']:.3f} | {row['feature_count_by_fold']} "
                f"| {row['decision']} |"
            )
        lines.extend([
            "",
            "Δ равна ROC-AUC проверяемой конфигурации минус ROC-AUC её контроля.",
            "Для временного сплита σ равна нулю по одному наблюдению.",
            "Повторяющиеся конфигурации используют один замер внутри одного режима разбиения.",
            "Время включает только вызовы CatBoost fit.",
        ])
    (report_dir / "features_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
