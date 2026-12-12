import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from team_service import DATA_ARCHIVE, ROOT, score_games


def main():
    parser = argparse.ArgumentParser(description="Собрать сабмит ансамбля для одиночных прогнозов")
    parser.add_argument("--archive", type=Path, default=DATA_ARCHIVE)
    parser.add_argument("--output", type=Path, default=ROOT / "submission_team.csv")
    args = parser.parse_args()
    with ZipFile(args.archive) as source:
        with source.open("test.csv") as data:
            test = pd.read_csv(data).set_index("id", verify_integrity=True)
        with source.open("sample_submission_05.csv") as data:
            sample = pd.read_csv(data)
    if list(sample.columns) != ["id", "target"] or not sample.id.is_unique or set(sample.id) != set(test.index):
        raise ValueError("ID в тестовой выборке и шаблоне должны совпадать.")
    prediction = np.asarray(score_games(test.loc[sample.id].to_dict(orient="records")))
    if prediction.shape != (len(sample),) or not np.isfinite(prediction).all() or not ((0 <= prediction) & (prediction <= 1)).all():
        raise ValueError("Каждому ID должна соответствовать одна конечная вероятность от 0 до 1.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sample.assign(target=prediction).to_csv(args.output, index=False)
    print(f"{len(sample)} прогнозов сохранено в {args.output}")


if __name__ == "__main__":
    main()
