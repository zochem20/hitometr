"""Read the published price-sensitivity results without running inference."""

import json
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
STUDY = PROJECT / "reports" / "price-sensitivity"
LOW_BAND = "[10,20)"
HIGH_BAND = "[20,40)"
COMPONENTS = {
    "Логистическая": "Логистическая регрессия",
    "Пробит": "Пробит-регрессия",
    "CatBoost": "CatBoost",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def price_summary():
    return read_json(STUDY / "price-summary.json")


def hit_share_differences():
    bands = pd.read_csv(STUDY / "price-bands.csv").set_index("band")
    matched = pd.read_csv(STUDY / "matched-price-bands.csv")
    pair = matched.loc[matched.left.eq(LOW_BAND) & matched.right.eq(HIGH_BAND)].set_index("controls")
    return [
        ("Без поправок", bands.loc[HIGH_BAND, "rate"] - bands.loc[LOW_BAND, "rate"]),
        ("С учётом интереса", pair.loc["wish+trailer", "delta_pp"] / 100),
        ("Плюс жанр, инди, команда", pair.loc["wish+trailer+genre+indie+team", "delta_pp"] / 100),
    ]


def rpg_sensitivity():
    curves = pd.read_csv(STUDY / "scenario-curves.csv")
    rpg = curves.loc[curves.scenario.eq("Демо RPG"), ["usd", *COMPONENTS, "Ансамбль"]].set_index("usd")
    model_dir = PROJECT / "model"
    mixture = read_json(model_dir / "results_maximum" / "selection.json")
    demand = read_json(model_dir / "results_improved" / "selection.json")
    weights = [
        mixture["baseline_weight"] * demand["demand_weight"],
        mixture["weights"][0],
        mixture["baseline_weight"] * (1 - demand["demand_weight"]),
    ]
    low, high = rpg.loc[10], rpg.loc[40]
    contributions = [
        (name, (high[key] - low[key]) * weight)
        for (key, name), weight in zip(COMPONENTS.items(), weights, strict=True)
    ]
    return float(low["Ансамбль"]), float(high["Ансамбль"]), contributions, (
        rpg.rename(columns=COMPONENTS).reset_index().melt("usd", var_name="model", value_name="score")
    )
