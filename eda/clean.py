"""Stateless cleaning shared by training and inference."""

import numpy as np
import pandas as pd

YEAR = "Год выпуска"
WISHLISTS = "Добавления в список желаемого (тыс.)"
TRAILER = "Просмотры трейлера (тыс.)"

NONNEGATIVE = (
    "Размер команды", "Цена в долларах", "Цена в евро", "Цена в фунтах",
    "Количество поддерживаемых языков", "Размер игры (ГБ)", WISHLISTS,
    TRAILER, "Бюджет издателя (тыс.)", "Возрастное ограничение",
)
BINARY = (
    "Инди-игра", "Многопользовательский режим", "Ранний доступ",
    "Поддержка контроллеров",
)


def clean_games(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy while preserving row order, ID and target.

    Works on the raw training features or a partial row from the service.
    """
    cleaned = frame.copy()
    for name in NONNEGATIVE:
        if name in cleaned:
            values = pd.to_numeric(cleaned[name], errors="coerce")
            cleaned[name] = values.where(np.isfinite(values) & values.ge(0))

    for name in BINARY:
        if name in cleaned:
            values = pd.to_numeric(cleaned[name], errors="coerce")
            cleaned[name] = values.where(values.isin([0, 1]))

    if YEAR in cleaned:
        values = pd.to_numeric(cleaned[YEAR], errors="coerce")
        # These three anomalous years were identified in the supplied train.
        cleaned[YEAR] = values.where(
            np.isfinite(values) & values.mod(1).eq(0)
            & ~values.isin([1899, 2099, 2200])
        )
    return cleaned
