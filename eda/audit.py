"""Reproduce the training-data audit and the wishlist chart."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from clean import WISHLISTS, clean_games


def audit(source: Path, output: Path) -> None:
    raw = pd.read_csv(source, encoding="utf-8-sig", dtype={"id": str})
    if raw.empty or not {"id", "target", WISHLISTS}.issubset(raw.columns):
        raise ValueError("Ожидается исходный train.csv с id, target и вишлистами.")
    if not raw["target"].isin([0, 1]).all():
        raise ValueError("В target ожидаются только 0 и 1.")
    data = clean_games(raw)
    output.mkdir(parents=True, exist_ok=True)

    profile = pd.DataFrame({
        "column": raw.columns,
        "type": raw.dtypes.astype(str).values,
        "missing_before": raw.isna().sum().values,
        "missing_pct_before": raw.isna().mean().mul(100).round(2).values,
        "new_missing": (data.isna() & raw.notna()).sum().values,
        "unique_before": raw.nunique().values,
    })
    profile.to_csv(output / "column_audit.csv", index=False, encoding="utf-8-sig")

    bins = [0, 5, 10, 20, 40, 80, 160, float("inf")]
    labels = ["0–<5", "5–<10", "10–<20", "20–<40", "40–<80", "80–<160", "160+"]
    groups = pd.cut(data[WISHLISTS], bins=bins, labels=labels, right=False)
    groups = groups.cat.add_categories(["Нет данных"]).fillna("Нет данных")
    rates = data.groupby(groups, observed=False)["target"].agg(
        games="size", hits="sum", hit_rate="mean"
    )
    rates.rename_axis("wishlists_thousands").to_csv(
        output / "wishlist_bands.csv", encoding="utf-8-sig"
    )

    fig, ax = plt.subplots(figsize=(11, 5.2), layout="constrained")
    colors = ["#245A81"] * len(labels) + ["#757F89"]
    bars = ax.bar(rates.index, rates["hit_rate"], color=colors, width=0.66)
    ax.bar_label(
        bars,
        labels=[
            f"{rate:.1%}\n(n={count:,})" if count else ""
            for rate, count in zip(rates["hit_rate"], rates["games"])
        ],
        padding=4,
        fontsize=10,
    )
    ax.set(title="Доля хитов по числу дорелизных добавлений в вишлист",
           xlabel="Добавления в вишлист, тыс.", ylabel="Доля хитов в train.csv",
           ylim=(0, 1.15))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "wishlist_hit_rate.png", dpi=180)
    plt.close(fig)
    print(f"Строк: {len(raw)}, столбцов: {len(raw.columns)}")
    print(f"Хитов: {raw.target.sum()}, повторяющихся ID: {raw.id.duplicated().sum()}")
    print(f"Полные дубли: {raw.duplicated().sum()}")
    features = raw.drop(columns=["id", "target", "Название игры"])
    print(f"Дубли без ID, таргета и названия: {features.duplicated().sum()}")
    print(f"Новых пропусков после очистки: {profile.new_missing.sum()}")
    print(rates.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--out", type=Path, default=Path("audit_output"))
    args = parser.parse_args()
    audit(args.train, args.out)
