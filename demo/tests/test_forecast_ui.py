from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"
PRICE = "Цена в долларах"


def click(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def test_price_only_scenario_inherits_model_inputs():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    click(app, "Средний дорелизный интерес")
    click(app, "Получить прогноз")
    row, result = app.session_state.result
    assert row[PRICE] == 19.99
    assert result[0] == pytest.approx(0.886121737316929, abs=1e-12)

    app.checkbox(key=f"simulation_select_{PRICE}").set_value(True).run()
    app.text_input(key="simulation_edit_price").set_value("39.99").run()
    click(app, "Сравнить оценки")
    alternative, score = app.session_state.comparison
    assert alternative == {**row, PRICE: 39.99}
    assert score == pytest.approx(0.8874676498172607, abs=1e-6)

    assert any("Повышение цены само по себе" in item.value for item in app.info)

    click(app, "Аналитика")
    click(app, "Моя игра")
    assert app.session_state.comparison == (alternative, score)
    assert app.text_input(key="simulation_edit_price").value == "39,99"


def test_explanation_failure_keeps_forecast(monkeypatch):
    monkeypatch.syspath_prepend(str(APP.parent))
    import team_service

    def fail(*args):
        raise RuntimeError("explanation unavailable")

    monkeypatch.setattr(team_service, "explain_games", fail)
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    app.text_input(key="base_price").set_value("0").run()
    click(app, "Получить прогноз")
    row, result = app.session_state.result
    assert row[PRICE] == 0
    assert result[0] == pytest.approx(0.4039711117965922, abs=1e-12)
    assert result[1:] == (None, None)
    assert any("Объяснение пока недоступно" in info.value for info in app.info)


def test_model_failure_shows_recoverable_error(monkeypatch):
    monkeypatch.syspath_prepend(str(APP.parent))
    import team_service

    def fail(*args):
        raise FileNotFoundError("weights unavailable")

    monkeypatch.setattr(team_service, "score_games", fail)
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    app.text_input(key="base_price").set_value("0").run()
    click(app, "Получить прогноз")
    assert app.error[0].value == "Не удалось рассчитать прогноз. Попробуйте ещё раз."
    assert "result" not in app.session_state


def test_unavailable_analytics_does_not_break_forecast(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(APP.parent))
    import dashboard_data
    import team_service

    monkeypatch.setattr(dashboard_data, "MARKET_SNAPSHOT", tmp_path / "missing.json")
    monkeypatch.setattr(team_service, "DATA_ARCHIVE", tmp_path / "missing.zip")
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    click(app, "Аналитика")
    assert app.error[0].value.startswith("Данные для аналитики недоступны.")
    click(app, "Моя игра")
    assert app.text_input(key="base_price").value == ""


def test_price_range_warning_and_scenario_above_limit():
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    click(app, "Средний дорелизный интерес")

    for text, value, warned in [("", None, False), ("0", 0, False),
                                ("65", 65, False), ("66", 66, True), ("100", 100, True)]:
        app.text_input(key="base_price").set_value(text).run()
        assert bool(app.warning) is warned
        click(app, "Получить прогноз")
        assert app.session_state.result[0][PRICE] == value
        assert bool(app.warning) is warned

    app.text_input(key="base_price").set_value("19,99").run()
    click(app, "Получить прогноз")
    app.checkbox(key=f"simulation_select_{PRICE}").set_value(True).run()
    app.text_input(key="simulation_edit_price").set_value("66").run()
    assert "$65,00" in app.warning[0].value
    click(app, "Сравнить оценки")
    assert app.session_state.comparison[0][PRICE] == 66
    assert len(app.warning) == 1


def test_offline_analytics_uses_saved_totals(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(APP.parent))
    import team_service

    monkeypatch.setattr(team_service, "DATA_ARCHIVE", tmp_path / "missing.zip")
    app = AppTest.from_file(str(APP), default_timeout=15).run()
    click(app, "Аналитика")
    assert not app.error
    totals = {metric.label: metric.value for metric in app.metric}
    assert totals["Игр в выборке"] == "6\xa0400"
    assert any("сохранённые сводные данные" in caption.value for caption in app.caption)
