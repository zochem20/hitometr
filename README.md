# Хитометр

**Хитометр** помогает оценить потенциал игры до релиза. В демо можно посмотреть вклад характеристик, сравнить два сценария и изучить статистику рынка.

| Команда | Логин Kaggle | Public ROC-AUC |
| --- | --- | --- |
| Soft | `soft` | **0,88118** · [конкурсная отправка V86](reports/kaggle/v86-submission.webp) |

## Запуск демо

Нужен **Python 3.12**. В Windows распакуйте архив и запустите [`start_demo.cmd`](start_demo.cmd). На macOS и Linux выполните из корня проекта:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run demo/app.py
```

Откройте [локальное демо](http://127.0.0.1:8501) и выберите «Примеры» → «Средний дорелизный интерес» → «Получить прогноз». Контрольная оценка — **88,6%**. Демо использует готовые веса и сводные данные.

## Материалы

- [Сценарий защиты](demo/DEMO.md) и [ноутбук проекта](case3_game.ipynb).
- [Оригинальный сабмит](submission.csv) и [его контрольная сумма](SUBMISSION.json).
- [Код пересборки V86](competition/build_v86.py) и [подготовка данных](data/README.md).
