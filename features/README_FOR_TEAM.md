# Feature Engineer v2 — передача команде

## Итоговая оценка v2

Из корня проекта в подготовленном окружении выполните команду итогового прогона.

```bash
.venv-participant2/bin/python -m src.final_evaluation
```

Для воспроизведения именно этих метрик нужны **Python 3.12** и зависимости из **`participant2/requirements.txt` с CatBoost 1.2.8**. Корневой `requirements.txt` устанавливает CatBoost 1.2.10.

```bash
python3.12 -m venv .venv-participant2
.venv-participant2/bin/python -m pip install -r participant2/requirements.txt pytest==8.4.2
.venv-participant2/bin/python -m pytest -ra
```

Текущий отчёт измеряет прирост ROC-AUC внутри CatBoost. Чтобы оценить вклад признаков в итоговую отправку, сравните ансамбль с этими признаками и без них на одинаковых фолдах.

Положите исходный `train.csv` в корень распакованного архива. Для CLI можно задать путь через `--train`. Датасеты и submission в архив не входят. Содержимое исходных материалов участника 2 на диске сохранено.

Все 62 теста прошли с CatBoost 1.2.8. E00 и текущая тройка воспроизведены с точным совпадением прогнозов. Рекомендуется `genre_relative + price_relative + multiplayer_genre`. Средний CV ROC-AUC 0,886442 против 0,885872 у E00. A01–A05 оценены отдельно и поверх текущей тройки. Ни одно добавление не повысило средний CV поверх неё.

[Итоговый отчёт](reports/final_features_report.md) · [Рекомендуемая конфигурация](reports/final_feature_config.json) · [Воспроизведение](reports/baseline_reproduction.md)

## Назначение и текущая реализация

Модуль формирует игровые признаки для прогноза хита и сравнивает каждый блок с бейзлайном команды на общих фолдах. Командная метрика — ROC-AUC.

Реализованы шесть основных блоков с 26 колонками, построение статистик внутри обучающего фолда, сериализация трансформера и запуск E00–E06. Отдельно подготовлены A01–A05 для проверки доступности сигналов, лог-остатка спроса, жанровой нормализации просмотров и выбросов. Экспериментальные блоки включаются явно.

## 26 основных признаков

| Эксперимент | Блок | Выходные колонки |
|---|---|---|
| E01 | `demand` | `wishlist_log`, `views_log`, `demand_log_gap`, `wishlist_missing`, `views_missing` |
| E02 | `genre_relative` | `genre_wishlist_median`, `wishlist_vs_genre`, `wishlist_genre_log_gap` |
| E03 | `price_relative` | `genre_price_median`, `indie_price_median`, `genre_indie_price_median`, `price_vs_genre`, `price_vs_indie`, `price_vs_genre_indie`, `price_genre_indie_log_gap`, `is_free`, `price_missing` |
| E04 | `early_access_interaction` | `wishlist_early_access`, `wishlist_regular_release`, `wishlist_vs_release_type` |
| E05 | `multiplayer_genre` | `genre_multiplayer`, `genre_multiplayer_frequency` |
| E06 | `languages_indie` | `languages_log`, `languages_indie`, `languages_non_indie`, `languages_vs_indie` |

E00 — бейзлайн команды. Формулы, единицы измерения и обработка пропусков описаны в [справочнике признаков](reports/game_features.md).

## Установка и тесты

Выполняйте команды из распакованного каталога. Проверенная версия Python — 3.9.6. Создайте и активируйте новое окружение:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

В Windows вместо `source` используйте `.venv\Scripts\Activate.ps1` в PowerShell.

Без датасета доступен прогон синтетических тестов, включая CatBoost smoke-test:

```bash
python -m pytest -ra -k "not real_train and not handoff_saved_scores and not official_prepare_then_clip"
```

Для полного прогона положите предоставленный команде исходный `train.csv` в общий каталог `../data/`. Путь можно переопределить переменной `GAME_TRAIN_CSV`. Нужен размеченный файл с `id` и `target`; `test.csv` не используется.

```bash
python -m pytest -ra
```

Проверенный результат на локальном Python 3.9.6 с CatBoost 1.2.10 — **59 тестов прошли**, включая четыре проверки на реальном `train.csv`. Прогоны CatBoost в тестах проверяют совместимость матриц и категориальных колонок.

## Подключение к модели участника 2

Модуль зависит от штатной очистки участника 1. В общем репозитории используется `../eda/clean.py`. `src.data` загружает его напрямую, поэтому добавлять каталог в `PYTHONPATH` не требуется.

Для каждого фолда передавайте в трансформер очищенные строки. Базовые матрицы готовьте внутри того же фолда с согласованным preprocessing:

```python
import pandas as pd
from src.data import clean_games
from src.features import FEATURE_BLOCKS, GameFeatureEngineer

engineer = GameFeatureEngineer(blocks=tuple(FEATURE_BLOCKS))
Z_train = engineer.fit_transform(clean_games(X_train))
Z_valid = engineer.transform(clean_games(X_valid))
X_train_model = pd.concat([base_train, Z_train], axis=1, verify_integrity=False)
X_valid_model = pd.concat([base_valid, Z_valid], axis=1, verify_integrity=False)
cat_features = [*base_cat_features, *engineer.get_categorical_features()]
```

Проверьте точное совпадение индексов и уникальность имён колонок в итоговых матрицах. Держите `id`, `target` и название игры отдельно от входа модели. На инференсе используйте сохранённый трансформер конкретной модели с тем же порядком колонок.

## Историческая инструкция E00–E06

Файлы уже получены; ниже приведён формат первичной передачи:

- `model.json` с `base_columns` (имена базовых колонок), `catboost_params` (включая `cat_features`, если нужны) и `random_seed`. При согласованных переименованиях доступно поле `feature_kwargs`.
- `folds.json` с массивом `folds`. Каждый элемент содержит `train_ids` и `valid_ids` — массивы строковых ID из исходного train. Для режима `--full` дополнительно нужен независимый `temporal_split` в том же формате.
- Код или фабрику `baseline_factory`, если бейзлайн требует обучаемого preprocessing. Передайте её в Python API `src.experiments.run_ablation`; CLI рассчитан на прямой список базовых колонок после штатной очистки.

Подробности требований к фолдам и ограничения ранней остановки описаны в [инструкции абляций](reports/experiment_setup.md).

```bash
python -m src.run_official --config model.json --folds folds.json --validate-only
python -m src.run_official --config model.json --folds folds.json
```

Проверочный запуск строит матрицы без обучения CatBoost и записи метрик. Обычный запуск сохраняет результаты в `reports/official/`. Для A01–A05 используйте [отдельную инструкцию](reports/advanced_features_setup.md).

Аналитические материалы: [аудит](reports/features_audit.md), [жанры и цены](reports/genre_price_analysis.md), [взаимодействия](reports/interactions_analysis.md), [гипотезы для следующих абляций](reports/advanced_features_research.md).
