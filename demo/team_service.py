import json
import math
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
TEAM = ROOT.parent / "model"
DATA_ARCHIVE = ROOT.parent / "data" / "case3-game.zip"
sys.path.insert(0, str(TEAM))
from v86 import forecast


FIELDS = (
    ("Добавления в список желаемого (тыс.)", "Вишлисты, тыс.", "number", 100_000),
    ("Просмотры трейлера (тыс.)", "Просмотры трейлера, тыс.", "number", 100_000),
    ("Жанр", "Жанр", "category", None),
    ("Игровой движок", "Игровой движок", "category", None),
    ("Цена в долларах", "Цена, USD", "number", 1_000),
    ("Год выпуска", "Год релиза", "integer", 2100),
    ("Инди-игра", "Инди-игра", "binary", None),
    ("Размер команды", "Размер команды, чел.", "integer", 10_000),
    ("Многопользовательский режим", "Мультиплеер", "binary", None),
    ("Ранний доступ", "Ранний доступ", "binary", None),
    ("Поддержка контроллеров", "Поддержка контроллеров", "binary", None),
    ("Количество поддерживаемых языков", "Языки, шт.", "integer", 100),
    ("Размер игры (ГБ)", "Размер игры, ГБ", "number", 2_000),
    ("Возрастное ограничение", "Возрастное ограничение, лет", "integer", None),
    ("Бюджет издателя (тыс.)", "Бюджет издателя, тыс. USD", "number", None),
)
NAMES = [field[0] for field in FIELDS]
LABELS = {field[0]: field[1] for field in FIELDS}


def score_games(games):
    order = [
        "Добавления в список желаемого (тыс.)", "Просмотры трейлера (тыс.)",
        "Цена в долларах", "Жанр", "Игровой движок", "Год выпуска", "Размер команды",
        "Инди-игра", "Многопользовательский режим", "Ранний доступ",
        "Поддержка контроллеров", "Количество поддерживаемых языков", "Размер игры (ГБ)",
        "Возрастное ограничение", "Бюджет издателя (тыс.)",
    ]
    assert set(order) == set(NAMES)
    return forecast(games, order)


def parse_value(raw, field):
    name, label, kind, maximum = field
    if raw is None or str(raw).strip() == "":
        return None
    if kind == "binary":
        return int(raw)
    if kind == "category":
        return raw.strip()
    try:
        value = float(str(raw).strip().replace(",", "."))
    except ValueError:
        raise ValueError(f"{label} — введите число.") from None
    minimum = 1900 if name == "Год выпуска" else 0
    if not math.isfinite(value) or value < minimum or (maximum is not None and value > maximum):
        bounds = f"от {minimum} до {maximum}" if maximum is not None else f"не меньше {minimum}"
        raise ValueError(f"{label} — введите значение {bounds}.")
    if kind == "integer":
        if not value.is_integer():
            raise ValueError(f"{label} — введите целое число.")
        return int(value)
    return value


def report_data():
    return json.loads((ROOT / "team_report.json").read_text(encoding="utf-8"))


def explain_games(games, background):
    """Approximate interventional SHAP via sampled permutations on the probability scale."""
    rng = np.random.default_rng(42)
    steps = []
    orders = []
    for game in games:
        for reference in background:
            order = rng.permutation(len(NAMES))
            mixed = dict(reference)
            steps.append(mixed.copy())
            for position in order:
                name = NAMES[position]
                mixed[name] = game.get(name)
                steps.append(mixed.copy())
            orders.append(order)
    shape = (len(games), len(background), len(NAMES) + 1)
    scores = np.asarray(score_games(steps)).reshape(shape)
    contributions = np.empty((len(orders), len(NAMES)))
    np.put_along_axis(contributions, np.asarray(orders), np.diff(scores, axis=2).reshape(contributions.shape), 1)
    return scores[:, :, 0].mean(axis=1), contributions.reshape((*shape[:2], len(NAMES))).mean(axis=1)
