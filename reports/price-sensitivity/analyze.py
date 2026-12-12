"""Reproduce the price audit using train.csv and saved demo weights only."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "demo"))
from team_service import NAMES
from model import BUDGET, CATEGORIES, CORE, PRICE, TEAM, TRAILER, WISH, load_model, prepare, prepare_for_model
from predict_demo import score_games

MODEL = ROOT / "model"
CAT_DIR = MODEL / "results_features"
DEMAND_DIR = MODEL / "results_improved"
MIX_DIR = MODEL / "results_maximum"
INDIE = "Инди-игра"
GENRE = "Жанр"
GRID = np.unique(np.r_[0, .01, np.arange(1, 101), 9.99, 19.99, 39.99, 59.99])
BINS = [0, np.nextafter(0, 1), 10, 20, 40, 60, 100, np.inf]
LABELS = ["0", "(0,10)", "[10,20)", "[20,40)", "[40,60)", "[60,100)", "100+"]
PRICE_FEATURES = [PRICE, "genre_price_median", "indie_price_median", "genre_indie_price_median",
                  "price_vs_genre", "price_vs_indie", "price_vs_genre_indie",
                  "price_genre_indie_log_gap", "is_free", "price_missing"]
SERIES = ["CatBoost", "Логистическая", "Пробит", "Ансамбль"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def price_grid(frame, prices):
    return frame.loc[frame.index.repeat(len(prices))].reset_index(drop=True).assign(
        **{PRICE: np.tile(prices, len(frame))}
    )


def predict(frame, cat, demand, probit, weights):
    features = prepare_for_model(frame, CAT_DIR)
    components = np.column_stack([
        cat.predict_proba(features)[:, 1],
        demand.predict_proba(frame)[:, 1],
        probit.predict_proba(frame)[:, 1],
    ])
    return pd.DataFrame(np.column_stack([components, components @ weights]), columns=SERIES), features


def rates(frame, keys):
    return (frame.groupby(keys, observed=True, dropna=False).target
            .agg(games="size", hits="sum", rate="mean").reset_index())


def quantile_band(series, n):
    return pd.qcut(series, n, labels=False, duplicates="drop").fillna(-1).astype(int)


def save_price_summary(cleaned, target):
    price = cleaned[PRICE]
    medians = price.groupby(target).median()
    summary = {
        "train_price_max_usd": float(price.max()),
        "median_hit_price_usd": float(medians.loc[1]),
        "median_other_price_usd": float(medians.loc[0]),
    }
    (OUT / "price-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")



def historical(train):
    cleaned = prepare(train, CORE)
    save_price_summary(cleaned, train.target)
    frame = pd.DataFrame({
        "price": cleaned[PRICE], "genre": cleaned[GENRE], "indie": cleaned[INDIE],
        "target": train.target,
    })
    for name, column in [("wish", WISH), ("trailer", TRAILER), ("team", TEAM)]:
        frame[name] = quantile_band(cleaned[column], 3)
    frame["band"] = pd.cut(frame.price, BINS, labels=LABELS, right=False).astype("object").fillna("Неизвестна")
    frame["observed_demand"] = frame.wish.ge(0) & frame.trailer.ge(0)
    for name, keys in [
        ("price-bands", ["band"]), ("genre-bands", ["genre", "band"]),
        ("indie-bands", ["indie", "band"]), ("demand-bands", ["wish", "trailer", "band"]),
    ]:
        rates(frame, keys).to_csv(OUT / f"{name}.csv", index=False)
    print("PRICES\n", rates(frame, ["band"]).to_string(index=False))
    print("MEDIANS", frame.groupby("target").price.median().to_dict(),
          "paid", frame[frame.price.gt(0)].groupby("target").price.median().to_dict())
    print("DEMAND EDGES", {col: cleaned[col].quantile([1/3,2/3]).tolist() for col in (WISH, TRAILER, TEAM)})
    print("MAX OBSERVED", frame.price.max(), "invalid", int((cleaned[PRICE].isna() & train[PRICE].notna()).sum()))
    # Standardize each price pair to the same empirical mix of common strata.
    comparable = frame.loc[frame.observed_demand].copy()
    output = []
    for controls in [["wish", "trailer"], ["wish", "trailer", "genre", "indie", "team"]]:
        table = rates(comparable, [*controls, "band"])
        for left, right in [("0", "(0,10)"), ("(0,10)", "[10,20)"), ("[10,20)", "[20,40)"),
                            ("(0,10)", "[20,40)"), ("[20,40)", "[40,60)")]:
            paired = table[table.band.eq(left)].merge(table[table.band.eq(right)], on=controls)
            paired = paired[paired.games_x.ge(3) & paired.games_y.ge(3)]
            weight = np.minimum(paired.games_x, paired.games_y)
            if weight.sum():
                output.append(dict(controls="+".join(controls), left=left, right=right,
                                   strata=len(paired), games_left=paired.games_x.sum(),
                                   games_right=paired.games_y.sum(), overlap=weight.sum(),
                                   rate_left=np.average(paired.rate_x, weights=weight),
                                   rate_right=np.average(paired.rate_y, weights=weight)))
    matched = pd.DataFrame(output)
    matched["delta_pp"] = 100 * (matched.rate_right - matched.rate_left)
    matched.to_csv(OUT / "matched-price-bands.csv", index=False)
    print("MATCHED\n", matched.round(3).to_string(index=False))
    return cleaned


def scenarios(train, cleaned):
    examples = {"Демо RPG": read_json(MODEL / "example.json")}
    eligible = cleaned[[WISH, TRAILER, TEAM]].notna().all(axis=1)
    demand = np.log1p(cleaned[WISH]) + np.log1p(cleaned[TRAILER])
    demand_cut = demand.quantile([.25, .75])
    team_cut = cleaned[TEAM].quantile(.85)
    masks = {
        "Инди-платформер · низкий интерес": cleaned[GENRE].eq("Platformer") & cleaned[INDIE].eq(1) & demand.le(demand_cut.iloc[0]),
        "Инди-стратегия · высокий интерес": cleaned[GENRE].eq("Strategy") & cleaned[INDIE].eq(1) & demand.ge(demand_cut.iloc[1]),
        "Крупный экшен · высокий интерес": cleaned[GENRE].eq("Action") & cleaned[INDIE].eq(0) & cleaned[TEAM].ge(team_cut) & demand.ge(demand_cut.iloc[1]),
        "Неинди-симулятор · низкий интерес": cleaned[GENRE].eq("Simulation") & cleaned[INDIE].eq(0) & demand.le(demand_cut.iloc[0]),
    }
    for name, mask in masks.items():
        subset = demand[eligible & mask]
        index = (subset - subset.median()).abs().idxmin()
        examples[name] = train.loc[index, NAMES].to_dict()
    examples["Демо RPG · интерес неизвестен"] = {**examples["Демо RPG"], WISH: None, TRAILER: None}
    return pd.DataFrame.from_dict(examples, orient="index")


def mechanism(cases, cat, demand, probit):
    frame = price_grid(cases.loc[["Демо RPG"]], [10, 40])
    matrix = prepare_for_model(frame, CAT_DIR)
    raw_only = matrix.iloc[[0]].copy()
    raw_only[PRICE] = 40
    derived_only = matrix.iloc[[1]].copy()
    derived_only[PRICE] = 10
    cb = cat.predict_proba(pd.concat([matrix, raw_only, derived_only], ignore_index=True))[:, 1]
    numeric_names = list(prepare(frame, CORE + [BUDGET]).drop(columns=CATEGORIES).columns)
    price_pos = numeric_names.index(PRICE)
    wish_pos = numeric_names.index(WISH)
    print("CAT PRICE MECHANISM", dict(zip(["both_10", "both_40", "raw_40", "derived_40"], cb)))
    demand_values = demand.scaler.transform(demand._design(frame))
    delta_logit = np.diff(demand_values, axis=0)[0] * demand.estimator.coef_[0]
    print("LOGIT DELTA", {"raw": delta_logit[price_pos],
                          "price_spline": delta_logit.sum() - delta_logit[price_pos],
                          "nonzero_positions": np.flatnonzero(delta_logit).tolist()})
    delta_probit = np.diff(probit._matrix(frame), axis=0)[0] * probit.beta
    terms = {"raw": price_pos + 1, "log_price": len(delta_probit) - 5,
             "wish_x_log_price": len(delta_probit) - 4}
    print("PROBIT INDEX DELTA", {key: delta_probit[pos] for key, pos in terms.items()},
          "nonzero_positions", np.flatnonzero(delta_probit).tolist(), "wish_position", wish_pos)


def local_effect(train, cleaned, scorer):
    sample = train.loc[cleaned[PRICE].between(0, 100), NAMES].copy()
    prices = sample[PRICE]
    edges = np.unique(np.r_[0, prices.quantile(np.arange(.1, 1, .1)), prices.max()])
    band = np.searchsorted(edges[1:-1], prices, side="left")
    lower = sample.assign(**{PRICE: edges[band]})
    upper = sample.assign(**{PRICE: edges[band + 1]})
    local = (scorer(upper)[0] - scorer(lower)[0]).assign(bin=band)
    grouped = local.groupby("bin").mean()
    counts = local.groupby("bin").size()
    accumulated = grouped.cumsum() - grouped / 2
    centered = accumulated - np.average(accumulated, axis=0, weights=counts)
    centered.assign(low=edges[centered.index], high=edges[centered.index + 1], games=counts).to_csv(
        OUT / "ale.csv", index=False
    )
    print("ALE LOCAL\n", grouped.assign(low=edges[grouped.index], high=edges[grouped.index + 1], n=counts).round(4))


def plots(curves, pdp, ice):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#105666", "#657b32", "#ae675b", "#0a3323"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True, sharey=True, layout="constrained")
    for ax, (name, data) in zip(axes.flat, curves.groupby("scenario", sort=False), strict=True):
        for series, color in zip(SERIES, colors, strict=True):
            ax.plot(data.usd, data[series] * 100, label=series, color=color,
                    linewidth=2.8 if series == "Ансамбль" else 1.25)
        ax.set(title=name, xlabel="Цена, $", ylabel="Оценка, %", ylim=(-3, 103))
        ax.grid(alpha=.18)
    axes.flat[0].legend(ncol=2, fontsize=9, loc="best")
    fig.savefig(OUT / "scenario-curves.png", dpi=155)
    plt.close(fig)
    ale = pd.read_csv(OUT / "ale.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for row in ice[:35]:
        axes[0].plot(GRID, (row - row[0]) * 100, color="#839958", alpha=.2, linewidth=.85)
    axes[0].plot(GRID, (pdp["Ансамбль"] - pdp["Ансамбль"].iloc[0]) * 100,
                 color="#0a3323", linewidth=2.5, label="Средняя кривая, 240 игр")
    axes[0].legend()
    axes[0].set(title="ICE и PDP относительно цены 0 $", xlabel="Цена, $", ylabel="Изменение оценки, п. п.")
    for series, color in zip(SERIES, colors, strict=True):
        axes[1].plot((ale.low + ale.high) / 2, ale[series] * 100, marker=".", label=series, color=color)
    axes[1].legend()
    axes[1].set(title="ALE на наблюдаемых ценах", xlabel="Середина ценового интервала, $", ylabel="Центрированный эффект, п. п.")
    for ax in axes:
        ax.axhline(0, color="#839958", linewidth=.7)
        ax.grid(alpha=.18)
    fig.savefig(OUT / "population-curves.png", dpi=155)
    plt.close(fig)


def main():
    train = pd.read_csv(ROOT / "data/train.csv")
    cleaned = historical(train)
    cat, _ = load_model(CAT_DIR)
    demand = joblib.load(DEMAND_DIR / "demand.joblib")
    probit, = joblib.load(MIX_DIR / "models.joblib")
    mixture = read_json(MIX_DIR / "selection.json")
    logistic = read_json(DEMAND_DIR / "selection.json")["demand_weight"]
    weights = np.array([mixture["baseline_weight"] * (1 - logistic),
                        mixture["baseline_weight"] * logistic, *mixture["weights"]])
    def scorer(frame):
        return predict(frame, cat, demand, probit, weights)

    cases = scenarios(train, cleaned)
    cases.to_csv(OUT / "scenarios.csv")
    mechanism(cases, cat, demand, probit)
    expanded = price_grid(cases, GRID)
    scores, features = scorer(expanded)
    official = score_games(expanded.to_dict("records"))
    np.testing.assert_allclose(scores["Ансамбль"], official, rtol=0, atol=1e-12)
    curves = scores.assign(scenario=cases.index.repeat(len(GRID)), usd=expanded[PRICE])
    features.assign(scenario=curves.scenario, usd=curves.usd)[
        ["scenario", "usd", *PRICE_FEATURES]
    ].to_csv(OUT / "catboost-price-features.csv", index=False)
    test_prices = price_grid(cases, [0, np.nan, 19.99])
    scores0, feat0 = scorer(test_prices)
    scores0.assign(scenario=cases.index.repeat(3), usd=test_prices[PRICE],
                   is_free=feat0.is_free, price_missing=feat0.price_missing).to_csv(
                       OUT / "free-versus-missing.csv", index=False)
    curves.to_csv(OUT / "scenario-curves.csv", index=False)
    print("WEIGHTS", weights, "max error", abs(official - scores["Ансамбль"]).max())
    for name, data in curves.groupby("scenario", sort=False):
        print(name, "\n", data.set_index("usd").loc[[0, .01, 10, 20, 40, 60, 100], SERIES].round(5).to_string())
        print("WEIGHTED Δ 10→40", (data.set_index("usd").loc[40, SERIES[:3]].astype(float).to_numpy() -
                                 data.set_index("usd").loc[10, SERIES[:3]].astype(float).to_numpy()) * weights *100)
    sampled = train[NAMES].sample(n=240, random_state=17)
    grid_scores, _ = scorer(price_grid(sampled, GRID))
    panels = grid_scores.to_numpy().reshape(len(sampled), len(GRID), len(SERIES))
    pdp = pd.DataFrame(panels.mean(axis=0), columns=SERIES).assign(usd=GRID)
    ice = panels[:, :, -1]
    pdp["ice_q10"] = np.quantile(ice, .1, axis=0)
    pdp["ice_q90"] = np.quantile(ice, .9, axis=0)
    pdp.to_csv(OUT / "pdp.csv", index=False)
    pd.DataFrame(ice, index=sampled.index, columns=GRID).rename_axis("train_row").to_csv(OUT / "ice.csv")
    local_effect(train, cleaned, scorer)
    print("PDP\n", pdp.set_index("usd").loc[[0,.01,10,20,40,60,100]].round(4).to_string())
    i10, i40 = np.searchsorted(GRID, [10, 40])
    print("ICE Δ 10→40", np.quantile((ice[:, i40]-ice[:,i10])*100,[0,.1,.5,.9,1]),
          "positive", (ice[:, i40]>ice[:,i10]).sum())
    plots(curves, pdp, ice)


if __name__ == "__main__":
    main()
