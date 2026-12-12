"""Reproduce the participant 2 handoff and evaluate fixed, train-only additions."""

import argparse
from dataclasses import dataclass
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.advanced_features import (
    ADVANCED_EXPERIMENTS, OUTLIER_DEFAULTS, AdvancedFeatureEngineer, OutlierClipper,
)
from src.data import PROJECT_ROOT
from src.experiments import _validate_split
from src.features import GameFeatureEngineer
from src.run_official import _split_by_id

BEST = ("genre_relative", "price_relative", "multiplayer_genre")
BEST_NAME = "+".join(BEST)
METRICS = ("mean_auc", "std_auc", "oof_auc", "temporal_auc")
TOLERANCE = 1e-12


@dataclass(frozen=True)
class Candidate:
    name: str
    blocks: tuple = ()
    additions: tuple = ()
    clip: bool = False


def _official_model(directory):
    spec = spec_from_file_location("_participant2_official_model", directory / "model.py")
    model = module_from_spec(spec)
    spec.loader.exec_module(model)
    return model


def _metrics(y, splits, oof, temporal_y, timed):
    scores = [roc_auc_score(y.iloc[valid], oof[valid]) for _, valid in splits]
    return {
        **{f"fold_{k}": score for k, score in enumerate(scores, 1)},
        "mean_auc": float(np.mean(scores)), "std_auc": float(np.std(scores, ddof=1)),
        "oof_auc": roc_auc_score(y, oof), "temporal_auc": roc_auc_score(temporal_y, timed),
    }


def _probabilities(v):
    values = np.asarray(v, dtype=float)
    if not (np.isfinite(values) & (values >= 0) & (values <= 1)).all():
        raise ValueError("Invalid prediction probabilities.")
    return values


def _split_from_ids(raw, splits, temporal, year):
    ids, y = raw.id, raw.target
    if not ids.is_unique or ids.isna().any() or not y.isin([0, 1]).all():
        raise ValueError("Train requires unique IDs and binary targets.")
    positions = dict(zip(ids, range(len(ids))))
    if splits["random_seed"] != 42 or [row["fold"] for row in splits["folds"]] != list(range(1, 6)):
        raise ValueError("Expected five numbered official folds with seed 42.")
    folds = [_validate_split(_split_by_id(row, positions), y.to_numpy()) for row in splits["folds"]]
    if not np.array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(len(raw))):
        raise ValueError("CV must predict every train row exactly once.")
    for fit, valid in folds:
        if not (np.array_equal(fit, np.setdiff1d(np.arange(len(raw)), valid))
                and np.array_equal(valid, np.sort(valid))):
            raise ValueError("CV row order differs from participant 2's training order.")
    timed = _validate_split(_split_by_id(temporal, positions), y.to_numpy())
    expected = [np.flatnonzero(raw[year].between(a, b)) for a, b in ((2012, 2023), (2024, 2025))]
    if not all(np.array_equal(a, b) for a, b in zip(timed, expected)):
        raise ValueError("Temporal IDs differ from the official year rules or row order.")
    return folds, timed


def _saved_metrics(directory, raw, folds, temporal):
    saved = pd.read_csv(directory / "ablation.csv", float_precision="round_trip")
    oof = pd.read_csv(directory / "oof_predictions.csv", dtype={"id": str}, float_precision="round_trip")
    timed = pd.read_csv(directory / "temporal_predictions.csv", dtype={"id": str}, float_precision="round_trip")
    expected = raw.iloc[temporal[1]].reset_index(drop=True)
    for received, reference in ((oof, raw), (timed, expected)):
        if not received[["id", "target"]].equals(reference[["id", "target"]]):
            raise ValueError("Saved prediction IDs, order or targets differ from train.")
    fold_numbers = np.empty(len(raw), dtype=int)
    for number, (_, valid) in enumerate(folds, 1):
        fold_numbers[valid] = number
    if not np.array_equal(fold_numbers, oof.fold.to_numpy()):
        raise ValueError("Saved OOF assignments differ from folds.json.")
    results = {}
    for row in saved.to_dict("records"):
        name = row["experiment"]
        score = _metrics(raw.target, folds, _probabilities(oof[name]),
                         expected.target, _probabilities(timed[name]))
        _assert_matching(score, row, name)
        results[name] = score
    return results, oof, timed


def _assert_matching(actual, expected, name):
    discrepancies = {
        key: (actual[key], expected[key]) for key in expected
        if key in actual and not np.isclose(actual[key], expected[key], rtol=0, atol=TOLERANCE)
    }
    if discrepancies:
        raise ValueError(f"{name} failed the reproduction gate: {discrepancies}")


def _matrices(fit, valid, candidate, columns):
    if candidate.clip:
        clippable = [name for name in OUTLIER_DEFAULTS.values() if name in columns]
        if not clippable:
            raise ValueError("A05 needs at least one baseline field eligible for clipping.")
        clipper = OutlierClipper(clippable).fit(fit)
        fit, valid = clipper.transform(fit), clipper.transform(valid)
    # CatBoost receives the official sentinel, while group features receive missing genre.
    fit_inputs = fit.replace({"Жанр": {"__missing__": None}})
    valid_inputs = valid.replace({"Жанр": {"__missing__": None}})
    train_parts, valid_parts, cats = [fit[columns]], [valid[columns]], []
    engines = []
    if candidate.blocks:
        engines.append(GameFeatureEngineer(blocks=candidate.blocks))
    engines.extend(AdvancedFeatureEngineer(block=block) for block in candidate.additions)
    for engineer in engines:
        train_parts.append(engineer.fit_transform(fit_inputs))
        valid_parts.append(engineer.transform(valid_inputs))
        cats.extend(engineer.get_categorical_features())
    train = pd.concat(train_parts, axis=1, verify_integrity=True)
    validation = pd.concat(valid_parts, axis=1, verify_integrity=True)
    if not train.columns.equals(validation.columns):
        raise ValueError("Feature schema drift within split.")
    return train, validation, cats


def evaluate(prepared, y, folds, temporal, candidate, config):
    from catboost import CatBoostClassifier

    columns = config["base_columns"]
    oof = np.full(len(y), np.nan)
    fold_rows, schemas = [], []
    for split, (fit, valid) in enumerate([*folds, temporal], 1):
        protocol = "cv" if split <= len(folds) else "temporal"
        x_train, x_valid, cats = _matrices(prepared.iloc[fit], prepared.iloc[valid], candidate, columns)
        params = dict(config["catboost_params"])
        params["cat_features"] = [*params["cat_features"], *cats]
        model = CatBoostClassifier(random_seed=config["random_seed"], **params)
        start = perf_counter()
        model.fit(x_train, y.iloc[fit])
        duration = perf_counter() - start
        prediction = _probabilities(model.predict_proba(x_valid)[:, list(model.classes_).index(1)])
        if protocol == "cv":
            oof[valid] = prediction
        else:
            timed = prediction
        fold_rows.append(dict(
            experiment=candidate.name, protocol=protocol,
            fold=split if protocol == "cv" else None, n_train=len(fit), n_valid=len(valid),
            auc=roc_auc_score(y.iloc[valid], prediction),
            features=x_train.shape[1], fit_seconds=duration,
        ))
        schemas.append((tuple(x_train.columns), tuple(params["cat_features"])))
    if any(schema != schemas[0] for schema in schemas):
        raise ValueError(f"Unstable feature schema for {candidate.name}.")
    scores = _metrics(y, folds, _probabilities(oof), y.iloc[temporal[1]], timed)
    print(f"{candidate.name}: CV {scores['mean_auc']:.9f}, OOF {scores['oof_auc']:.9f}, time {scores['temporal_auc']:.9f}", flush=True)
    return scores, fold_rows, oof, timed, schemas[0]


def _difference(score, control, fold_count):
    return sum(score[f"fold_{fold}"] > control[f"fold_{fold}"] + TOLERANCE
               for fold in range(1, fold_count + 1))


def _eligible(score, control, fold_count):
    return (
        score["mean_auc"] - control["mean_auc"] >= 0.0005
        and _difference(score, control, fold_count) >= 4
        and score["oof_auc"] > control["oof_auc"]
        and score["temporal_auc"] >= control["temporal_auc"] - TOLERANCE
    )


def _reproduction_report(output, stored, results, original_oof, original_timed, names, n_cv,
                         n_temporal, failure=None):
    lines = [
        "# Воспроизведение модели участника 2", "",
        f"Из сохранённых OOF и временных прогнозов пересчитаны все {len(stored)} строк ablation.csv. "
        "Проверены ID, метки, порядок строк и номер фолда.",
        f"CV охватывает {n_cv} строк. Временная валидация из {n_temporal} строк оценивается отдельно, "
        "и эти игры также участвуют в CV.", "",
        f"Окружение: {', '.join(f'{pkg} {version(pkg)}' for pkg in ('catboost', 'scikit-learn', 'numpy', 'pandas', 'joblib'))}.",
        "", "Предобработка: оригинальная model.py:prepare, без clean_games. Seed 42, 600 итераций, порядок ID из JSON сверён с порядком исходного train.",
        "", "| Конфигурация | Метрика | По сохранённым прогнозам | Повторное обучение | Δ |",
        "|---|---|---:|---:|---:|",
    ]
    summaries = []
    for name in names:
        official = "baseline" if name == "E00" else BEST_NAME
        scores, _, oof, timed, _ = results[name]
        for metric, expected in stored[official].items():
            lines.append(f"| {name} | {metric} | {expected:.12f} | {scores[metric]:.12f} | {scores[metric]-expected:+.3g} |")
        summaries.append(f"**{name}.** Максимальный абсолютный сдвиг вероятности "
                         f"OOF {np.max(np.abs(oof-original_oof[official].to_numpy())):.3g}, "
                         f"временной {np.max(np.abs(timed-original_timed[official].to_numpy())):.3g}.")
    for summary in summaries:
        lines.extend(["", summary])
    if failure:
        lines.extend(["", f"Шлюз воспроизведения остановил новые сравнения. {failure}"])
    else:
        lines.extend(["", "Обе конфигурации воспроизведены с допуском 1e−12 по всем метрикам."])
    (output / "baseline_reproduction.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(train, directory, output):
    if train.name.lower() == "test.csv":
        raise ValueError("Use only the labeled train.csv.")
    for package, required in (line.split("==") for line in (directory/"requirements.txt").read_text().splitlines() if line.strip()):
        if version(package) != required:
            raise ValueError(f"Expected {package}=={required}, found {version(package)}.")
    official = _official_model(directory)
    raw = pd.read_csv(train, dtype={"id": str})
    config = json.loads((directory / "model.json").read_text())
    if config["random_seed"] != 42 or config["final_model"]["random_seed"] != 42:
        raise ValueError("Official seeds must both be 42.")
    if config["catboost_params"]["iterations"] != 600 or tuple(config["final_model"]["blocks"]) != BEST:
        raise ValueError("Unexpected official iteration count or incumbent.")
    final_params = config["final_model"]["catboost_params"]
    if {k:v for k,v in final_params.items() if k != "cat_features"} != {
        k:v for k,v in config["catboost_params"].items() if k != "cat_features"
    }:
        raise ValueError("E00 and the incumbent must use the same CatBoost hyperparameters.")
    folds, temporal = _split_from_ids(
        raw, json.loads((directory / "folds.json").read_text()),
        json.loads((directory / "temporal_split.json").read_text()), official.YEAR,
    )
    stored, old_oof, old_timed = _saved_metrics(directory, raw, folds, temporal)
    _assert_matching(stored["baseline"], config["baseline_roc_auc"], "model.json baseline")
    print(f"Saved predictions verified for {len(stored)} configurations.", flush=True)
    y = raw.target
    prepared = official.prepare(raw, config["base_columns"])
    results, candidates = {}, {}
    output.mkdir(parents=True, exist_ok=True)

    def perform(candidate):
        candidates[candidate.name] = candidate
        results[candidate.name] = evaluate(prepared, y, folds, temporal, candidate, config)
        return results[candidate.name][0]

    reproduction_names = []
    try:
        for candidate, official_name in ((Candidate("E00"), "baseline"), (Candidate("BEST", BEST), BEST_NAME)):
            score = perform(candidate)
            reproduction_names.append(candidate.name)
            _assert_matching(score, stored[official_name], candidate.name)
        if results["BEST"][4] != (tuple(config["final_model"]["feature_columns"]), tuple(final_params["cat_features"])):
            raise ValueError("Incumbent matrix or categorical column order differs from model.json.")
    except ValueError as error:
        _reproduction_report(output, stored, results, old_oof, old_timed, reproduction_names,
                             len(raw), len(temporal[1]), failure=error)
        raise
    _reproduction_report(output, stored, results, old_oof, old_timed, reproduction_names,
                         len(raw), len(temporal[1]))

    for anchor in (Candidate("E00"), Candidate("BEST", BEST)):
        for id_, block in ADVANCED_EXPERIMENTS.items():
            name = id_ if anchor.name == "E00" else f"BEST+{id_}"
            perform(Candidate(name, anchor.blocks, () if id_ == "A05" else (block,), id_ == "A05"))

    best = results["BEST"][0]
    qualifying = [name for name in results if name.startswith("BEST+A")
                  and _eligible(results[name][0], best, len(folds))]
    selected = max(qualifying, key=lambda name: results[name][0]["mean_auc"], default="BEST")
    if qualifying:
        # At most one sequential addition, selected by its one-block comparison.
        next_options = sorted((n for n in qualifying if n != selected),
                              key=lambda name: results[name][0]["mean_auc"], reverse=True)
        for other in next_options[:1]:
            first, second = candidates[selected], candidates[other]
            combined = Candidate(f"{selected}+{other.split('+')[-1]}", BEST,
                                 (*first.additions, *second.additions), first.clip or second.clip)
            if "outlier_indicators" in combined.additions and combined.clip:
                continue
            score = perform(combined)
            if _eligible(score, results[selected][0], len(folds)):
                selected = combined.name
    else:
        # Check whether a simpler incumbent is supported when additions fall short.
        for block in BEST:
            keep = tuple(name for name in BEST if name != block)
            if keep == ("genre_relative", "price_relative"):
                continue  # This control is already present in the official artifacts.
            perform(Candidate(f"BEST-{block}", keep))
    _write_results(output, raw, folds, temporal, results, candidates, selected, config, stored)


def _write_results(output, raw, folds, temporal, results, candidates, selected, config, stored):
    e00, best = results["E00"][0], results["BEST"][0]
    oof = raw[["id", "target"]].copy()
    oof["fold"] = 0
    for fold, (_, valid) in enumerate(folds, 1):
        oof.loc[valid, "fold"] = fold
    timed = raw.iloc[temporal[1]][["id", "target"]].copy()
    summary, fold_rows = [], []
    for name, (score, per_fold, oof_pred, timed_pred, schema) in results.items():
        candidate = candidates[name]
        oof[name], timed[name] = oof_pred, timed_pred
        for row in per_fold:
            anchor = "temporal_auc" if row["protocol"] == "temporal" else f"fold_{row['fold']}"
            fold_rows.append({**row, "delta_e00": row["auc"]-e00[anchor],
                              "delta_best": row["auc"]-best[anchor]})
        decision = "recommend" if name == selected else "reference" if name in ("E00","BEST") else "exclude"
        summary.append(dict(
            experiment=name, blocks="+".join(candidate.blocks), advanced="+".join(candidate.additions),
            clipping=candidate.clip, **score,
            **{f"delta_{metric}_{anchor_name}": score[metric]-anchor[metric]
               for metric in ("mean_auc","oof_auc","temporal_auc")
               for anchor_name,anchor in (("e00",e00),("best",best))},
            improved_folds_e00=_difference(score,e00,len(folds)),
            improved_folds_best=_difference(score,best,len(folds)),
            features=len(schema[0]), fit_seconds_cv=sum(row["fit_seconds"] for row in per_fold[:-1]),
            fit_seconds_temporal=per_fold[-1]["fit_seconds"], decision=decision,
        ))
    pd.DataFrame(summary).to_csv(output/"final_ablation.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(output/"final_fold_results.csv", index=False)
    oof.to_csv(output/"final_oof_predictions.csv", index=False)
    timed.to_csv(output/"final_temporal_predictions.csv", index=False)

    winner = candidates[selected]
    schema, cats = results[selected][4]
    selection = {
        "experiment": selected, "base_columns": config["base_columns"], "blocks": winner.blocks,
        "advanced_blocks": winner.additions, "outlier_clipping": winner.clip,
        "preprocessing": "participant2/model.py:prepare",
        "clipping_stage": "after official prepare, before standard/advanced fold transformations",
        "feature_columns": schema, "catboost_params": {**config["catboost_params"], "cat_features": cats},
        "random_seed": config["random_seed"], "metrics": results[selected][0],
        "temporal_is_independent_final_test": False,
    }
    (output/"final_feature_config.json").write_text(json.dumps(selection,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

    lines = [
        "# Итоговая проверка Feature Engineering", "",
        "Все сравнения используют только train.csv, CatBoost 1.2.8 и параметры команды. "
        "Официальная очистка помечает экстремумы пропусками до расчёта признаков. "
        "В A05 p99 вычислен по уже подготовленным обучающим значениям и применяется перед расчётом "
        "основных признаков; A04 проверяется отдельно.", "",
        "Временная валидация 2024–2025 ранее участвовала в выборе модели. "
        "Это дополнительная проверка стабильности; независимой финальной оценки она не даёт.", "",
        "Рабочее правило принятия дополнения к BEST: Δ среднего CV ≥ 0,0005, "
        "улучшение минимум 4 из 5 фолдов, положительный Δ OOF и отсутствие снижения на временном сплите. "
        "Это эвристика отбора при повторном использовании тех же разбиений.", "",
        f"Рекомендуемая конфигурация — **{selected}**. Блоки: `{'+'.join(winner.blocks)}`. "
        f"Средний CV {results[selected][0]['mean_auc']:.6f}, OOF {results[selected][0]['oof_auc']:.6f}, "
        f"временной {results[selected][0]['temporal_auc']:.6f}.", "",
        "| Запуск | CV | SD | OOF | Temporal | Δ CV к E00 | Δ CV к BEST | Фолдов лучше BEST | Признаков | Решение |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary:
        lines.append(
            f"| {row['experiment']} | {row['mean_auc']:.6f} | {row['std_auc']:.6f} "
            f"| {row['oof_auc']:.6f} | {row['temporal_auc']:.6f} | {row['delta_mean_auc_e00']:+.6f} "
            f"| {row['delta_mean_auc_best']:+.6f} | {row['improved_folds_best']}/5 | {row['features']} | {row['decision']} |"
        )
    lines.extend(["", "Сохранённое официальное сравнение без блока multiplayer_genre: "
                  f"CV {stored['genre_relative+price_relative']['mean_auc']:.6f}, "
                  f"OOF {stored['genre_relative+price_relative']['oof_auc']:.6f}, "
                  f"временной {stored['genre_relative+price_relative']['temporal_auc']:.6f}. "
                  "Эти метрики пересчитаны из переданных прогнозов.", ""])
    (output/"final_features_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=PROJECT_ROOT.parent/"data"/"train.csv")
    parser.add_argument("--handoff", type=Path, default=PROJECT_ROOT/"participant2")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT/"reports")
    args = parser.parse_args()
    run(args.train, args.handoff, args.output)


if __name__ == "__main__":
    main()
