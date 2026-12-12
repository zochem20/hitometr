"""Load participant 2 inputs by game ID and run the fixed ablation suite."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data import PROJECT_ROOT, YEAR, clean_games, training_csv
from src.experiments import run_ablation


def _split_by_id(split, positions):
    def lookup(ids):
        if not isinstance(ids, list) or not ids or any(not isinstance(value, str) for value in ids):
            raise ValueError("Each split partition must contain a non-empty list of string IDs.")
        return [positions[value] for value in ids]

    return lookup(split["train_ids"]), lookup(split["valid_ids"])


def prepare_inputs(config_path, folds_path):
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    with folds_path.open(encoding="utf-8") as file:
        split_config = json.load(file)

    path = training_csv()
    if path.name.lower() == "test.csv":
        raise ValueError("The ablation runner accepts only the labeled training CSV.")
    data = pd.read_csv(path, encoding="utf-8-sig", dtype={"id": str})
    if data["id"].isna().any() or not data["id"].is_unique:
        raise ValueError("Training IDs must be unique and present.")
    positions = {game_id: position for position, game_id in enumerate(data["id"])}
    folds = [_split_by_id(fold, positions) for fold in split_config["folds"]]
    temporal = split_config.get("temporal_split")
    temporal = _split_by_id(temporal, positions) if temporal is not None else None

    X = clean_games(data.drop(columns=["id", "target", "Название игры"]))
    params = config["catboost_params"]
    seed = config["random_seed"]
    if not isinstance(params, dict) or type(seed) is not int:
        raise ValueError("Provide a CatBoost parameter object and an integer random_seed.")
    dates = pd.to_datetime(X[YEAR].astype("Int64").astype("string"), format="%Y", errors="coerce")
    return X, data["target"], dict(
        folds=folds, temporal_split=temporal, release_dates=dates,
        base_columns=config["base_columns"], catboost_params=params,
        random_seed=seed, feature_kwargs=config.get("feature_kwargs", {}),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Participant 2 model configuration JSON")
    parser.add_argument("--folds", type=Path, required=True, help="Participant 2 split JSON with string IDs")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "reports" / "official")
    parser.add_argument("--validate-only", action="store_true", help="Check inputs and feature schema without fitting a model")
    parser.add_argument("--full", action="store_true", help="Include forward selection, removal checks and temporal confirmation")
    args = parser.parse_args(argv)
    try:
        X, y, settings = prepare_inputs(args.config, args.folds)
        results = run_ablation(
            X, y, **settings, report_dir=args.report_dir,
            primary_only=not args.full, validate_only=args.validate_only,
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    if args.validate_only:
        print(f"Inputs validated: {len(X)} training rows, {len(settings['folds'])} CV folds. No model fitted.")
    else:
        print(f"Saved {len(results)} experiment rows in {args.report_dir}.")


if __name__ == "__main__":
    main()
