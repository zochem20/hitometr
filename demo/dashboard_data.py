"""Input adapters and descriptive statistics for the Streamlit dashboard."""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from team_service import DATA_ARCHIVE, FIELDS, NAMES, ROOT, parse_value
from model import prepare

WISH, TRAILER = NAMES[:2]
PRICE = "Цена в долларах"
YEAR = "Год выпуска"
GENRES = dict(zip(
    ("Action", "Adventure", "Horror", "Platformer", "Puzzle", "RPG", "Racing",
     "Shooter", "Simulation", "Sports", "Strategy", "Survival"),
    ("Экшен", "Приключения", "Хоррор", "Платформер", "Головоломка", "Ролевая игра",
     "Гонки", "Шутер", "Симулятор", "Спорт", "Стратегия", "Выживание"),
    strict=True,
))
FIELD_MAP = {field[0]: field for field in FIELDS}
MISSING = "Нет данных"
MARKET_SNAPSHOT = ROOT / "market.json"
WISH_EDGES = [0, 5, 10, 20, 40, 80, 160, np.inf]
WISH_LABELS = ["Менее 5 тыс.", "От 5 до 10 тыс.", "От 10 до 20 тыс.", "От 20 до 40 тыс.",
               "От 40 до 80 тыс.", "От 80 до 160 тыс.", "От 160 тыс."]


def model_value(name, value):
    if name in (WISH, TRAILER):
        if value is not None and not float(value).is_integer():
            raise ValueError("Введите целое количество добавлений или просмотров.")
        value = None if value is None else value / 1000
    return parse_value(value, FIELD_MAP[name])


def load_train():
    csv = DATA_ARCHIVE.with_name("train.csv")
    if csv.is_file():
        return pd.read_csv(csv)
    with ZipFile(DATA_ARCHIVE) as archive, archive.open("train.csv") as data:
        return pd.read_csv(data)


def summarize(groups, target, order):
    if not target.isin([0, 1]).all():
        raise ValueError("Для каждой игры нужна бинарная метка target.")
    categories = pd.Categorical(groups.fillna(MISSING), categories=[*order, MISSING], ordered=True)
    table = target.groupby(categories, observed=False).agg(games="size", hits="sum")
    if table.games.sum() != len(target):
        raise ValueError("Некоторые игры не отнесены к группе.")
    table["share"] = table.hits.div(table.games.where(table.games.gt(0)))
    return table.rename_axis("group").reset_index().astype({"group": "str"})


def bands(values, target, edges, labels):
    numeric = pd.to_numeric(values, errors="coerce")
    groups = pd.cut(numeric.where(np.isfinite(numeric)), edges, labels=labels, right=False)
    return summarize(groups.astype("object"), target, labels)


def wishlists_chart(train):
    return bands(prepare(train, [WISH])[WISH], train.target, WISH_EDGES, WISH_LABELS)


def market_summary(train):
    years = train[YEAR].loc[train[YEAR].between(2012, 2025)]
    genres = train["Жанр"].map(lambda name: GENRES.get(name, name), na_action="ignore")
    genre_order = sorted(genres.dropna().unique())
    indie = train["Инди-игра"].map({1: "Инди-игры", 0: "Остальные игры"})
    cleaned = prepare(train, [PRICE, TRAILER])
    price = cleaned[PRICE]
    return {
        "totals": (len(train), int(train.target.sum()), train.target.mean(),
                   int(years.min()), int(years.max()), len(train) - len(years)),
        "wishlist": wishlists_chart(train),
        "trailer": bands(cleaned[TRAILER], train.target, [0, 10, 50, 100, 250, np.inf],
                         ["Менее 10 тыс.", "От 10 до 50 тыс.", "От 50 до 100 тыс.",
                          "От 100 до 250 тыс.", "От 250 тыс."]),
        "genre": summarize(genres, train.target, genre_order),
        "price": bands(price, train.target, [0, np.nextafter(0, 1), 10, 20, 40, np.inf],
                       ["Бесплатно", "До 10 $", "От 10 до 20 $", "От 20 до 40 $", "От 40 $"]),
        "indie": summarize(indie, train.target, ["Инди-игры", "Остальные игры"]),
    }


def save_market_snapshot(output: Path = MARKET_SNAPSHOT):
    """Export only aggregate counts for the offline presentation."""
    payload = market_summary(load_train())
    for key, value in payload.items():
        if isinstance(value, pd.DataFrame):
            payload[key] = json.loads(value.to_json(orient="records", force_ascii=False))
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")


def load_market_snapshot(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {key: value if key == "totals" else pd.DataFrame.from_records(value)
            for key, value in payload.items()}


if __name__ == "__main__":
    save_market_snapshot()
