"""Score a single game or a batch using the saved demo ensemble."""
import argparse
import json
from pathlib import Path

import pandas as pd

from maximize import predict
from try_target import combine

ROOT = Path(__file__).resolve().parent


def score_games(games):
    """Return model estimates of P(hit) for JSON-style game records."""
    return predict(pd.DataFrame(games), ROOT / "results_maximum")


def rank_games(games):
    """Return the latest batch-dependent submission scores."""
    import joblib

    if len(games) < 2:
        raise ValueError("Batch ranking requires at least two games")
    raw = pd.DataFrame(games)
    directory = ROOT / "results_target"
    settings = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    model = joblib.load(directory / "challenger.joblib")
    return combine(score_games(games), model.score(raw), settings["weight"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="A JSON object or a nonempty array of objects")
    parser.add_argument("--rank-batch", action="store_true")
    args = parser.parse_args()
    records = json.loads(args.input.read_text(encoding="utf-8"))
    games = [records] if isinstance(records, dict) else records
    if not isinstance(games, list) or not games or not all(isinstance(row, dict) for row in games):
        parser.error("Expected a JSON object or a nonempty array of objects")
    if args.rank_batch and len(games) < 2:
        parser.error("--rank-batch requires at least two games")
    scores = rank_games(games) if args.rank_batch else score_games(games)
    key = "rank_score" if args.rank_batch else "hit_probability"
    print(json.dumps([{key: float(value)} for value in scores], indent=2))


if __name__ == "__main__":
    main()
