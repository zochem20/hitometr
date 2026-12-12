import base64
import json
import logging
import math
import re
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from dashboard_theme import COLORS, chart_style, css_tokens

from dashboard_data import (
    FIELD_MAP, GENRES, MARKET_SNAPSHOT, MISSING, PRICE, TRAILER, WISH, YEAR,
    load_market_snapshot, model_value,
)
from price_study import hit_share_differences, price_summary, rpg_sensitivity
from team_service import LABELS, NAMES, ROOT, TEAM, explain_games, report_data, score_games

LOG = logging.getLogger(__name__)
PAGES = ["Моя игра", "Аналитика", "О модели"]
MAIN_FIELDS = (WISH, TRAILER, "Жанр", PRICE)
QUESTIONS = {
    WISH: ("Добавления в желаемое", "Количество добавлений игры в список желаемого до релиза."),
    TRAILER: ("Просмотры трейлера", "Количество просмотров трейлера игры до её выхода."),
    "Жанр": ("Жанр", "Выберите основной жанр."),
    PRICE: ("Сколько стоит игра, $?", "Цена в долларах США. Для бесплатной игры укажите 0, неизвестную цену оставьте пустой."),
    "Игровой движок": ("На каком движке сделана игра?", "Выберите технологию, на которой работает игра."),
    "Размер команды": ("Сколько человек работает над игрой?", "Укажите число участников команды."),
    "Инди-игра": ("Это независимый проект?", "Выберите «Да» для инди-игры."),
    "Бюджет издателя (тыс.)": ("Каков бюджет издателя, тыс. $?", "Например, 250 означает 250 000 долларов США."),
    "Многопользовательский режим": ("Можно ли играть вместе?", "Укажите, поддерживается ли многопользовательский режим."),
    "Поддержка контроллеров": ("Можно ли играть с контроллером?", "Укажите, поддерживается ли геймпад."),
    "Количество поддерживаемых языков": ("Сколько языков поддерживает игра?", "Укажите количество языков, доступных игрокам."),
    "Размер игры (ГБ)": ("Сколько места занимает игра, ГБ?", "Размер установленной игры в гигабайтах."),
    YEAR: ("В каком году выходит игра?", "Для расчёта учитываются годы с 2012 по 2025."),
    "Ранний доступ": ("Предусмотрен ли ранний доступ?", "Можно ли играть до полноценного релиза?"),
    "Возрастное ограничение": ("С какого возраста доступна игра?", "Введите минимальный возраст в годах."),
}
OPTIONAL = {
    "Разработка": ("Игровой движок", "Размер команды", "Инди-игра", "Бюджет издателя (тыс.)"),
    "Возможности игры": ("Многопользовательский режим", "Поддержка контроллеров",
                         "Количество поддерживаемых языков", "Размер игры (ГБ)"),
    "Выпуск игры": (YEAR, "Ранний доступ", "Возрастное ограничение"),
}
EXAMPLES = {
    "Небольшая инди-игра": {WISH: 3500, TRAILER: 12000, "Жанр": "Platformer", PRICE: 9.99,
                           "Игровой движок": "Godot", "Инди-игра": 1, "Размер команды": 3},
    "Средний дорелизный интерес": {},
    "Высокий дорелизный интерес": {WISH: 175000, TRAILER: 420000, "Жанр": "Action", PRICE: 39.99,
                                  "Игровой движок": "Unreal Engine", "Инди-игра": 0, "Размер команды": 70},
}
PLAIN = {WISH: "Добавления в желаемое", TRAILER: "Интерес к трейлеру", PRICE: "Цена", **{
    name: LABELS[name].split(",")[0] for name in NAMES if name not in (WISH, TRAILER, PRICE)
}}
RESEARCH = {
    WISH: "Проверьте, где потенциальные игроки узнают об игре и как часто добавляют её в желаемое.",
    TRAILER: "Изучите охват трейлера и удержание зрителей на разных площадках.",
    PRICE: "Сравните цену с ценами игр того же жанра и масштаба.",
    "Количество поддерживаемых языков": "Изучите спрос на локализацию среди вашей аудитории.",
}


def number(value, places=0):
    return f"{value:,.{places}f}".replace(",", " ").replace(".", ",")


def game_count(count):
    tail = count % 100
    word = "игр"
    if not 11 <= tail <= 14:
        if tail % 10 == 1:
            word = "игра"
        elif 2 <= tail % 10 <= 4:
            word = "игры"
    return f"{number(count)} {word}"


def percent(value, places=1):
    return f"{number(100 * value, places)} %"


def signed(value):
    return f"{100 * value:+.2f}".replace(".", ",") + " п. п."


@st.cache_data(show_spinner=False)
def get_report():
    return report_data()


@st.cache_data(show_spinner=False)
def get_market(data_revision):
    return load_market_snapshot(MARKET_SNAPSHOT)


@st.cache_data(show_spinner=False)
def get_validation():
    directory = TEAM / "results_maximum"
    selection = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    experiments = pd.read_csv(directory / "experiments.csv")
    chosen = experiments.loc[experiments.candidate.eq(selection["candidate"])]
    folds = chosen[chosen.stage.eq("cv")].sort_values("fold")
    baseline = experiments.loc[experiments.candidate.eq("baseline")].groupby("stage").auc.mean()
    return selection, folds, chosen.groupby("stage").auc.mean(), baseline


def forecast_score(row):
    score = float(score_games([row])[0])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise RuntimeError("Оценка вне диапазона 0–1")
    return score


@st.cache_data(show_spinner=False, max_entries=100)
def calculate_explanation(row, background, version="v86-v85-chain-4"):
    baseline, contributions = explain_games([row], background)
    return float(baseline[0]), contributions[0].tolist()


def field(name, categories):
    question, help_text = QUESTIONS[name]
    _, _, kind, maximum = FIELD_MAP[name]
    key = f"game_{name}"
    if kind == "binary":
        labels = {None: "Не знаю", 1: "Да", 0: "Нет"}
        selected = st.segmented_control(question, list(labels.values()), default="Не знаю",
                                        required=True, help=help_text, key=key)
        return {label: value for value, label in labels.items()}[selected]
    if name == "Возрастное ограничение":
        return st.selectbox(question, [None, 3, 7, 12, 16, 18],
                            format_func=lambda value: "Не знаю" if value is None else f"{value}+",
                            key=key)
    if kind == "category":
        options = [None, *categories[name]]
        def display(value):
            if value is None:
                return "Не знаю"
            return GENRES.get(value, value) if name == "Жанр" else {"Other": "Другой", "Custom engine": "Свой движок"}.get(value, value)
        return st.selectbox(question, options, format_func=display, help=help_text, key=key)
    absolute = name in (WISH, TRAILER)
    integers = absolute or kind == "integer"
    return st.number_input(
        question, value=None, min_value=(1900 if name == YEAR else 0) if integers else 0.0,
        max_value=maximum * 1000 if absolute else maximum if integers or maximum is None else float(maximum),
        step=1 if integers else 0.01, placeholder="12 500" if name == WISH else "50 000" if name == TRAILER else "Не указано",
        help=help_text, key=key,
    )


def optional_widget_value(name, value):
    if FIELD_MAP[name][2] == "binary":
        return {None: "Не знаю", 1: "Да", 0: "Нет"}[value]
    return value


def set_fields(values, from_model=False):
    draft = dict.fromkeys(NAMES)
    draft.update(values)
    for name in WISH, TRAILER:
        value = draft[name]
        if value is not None:
            draft[name] = number(value * 1000 if from_model else value)
        st.session_state[f"base_{name}"] = draft[name] or ""
    value = draft[PRICE]
    draft[PRICE] = "" if value is None else str(value).replace(".", ",")
    st.session_state.base_genre = draft["Жанр"]
    st.session_state.base_price = draft[PRICE]
    for names in OPTIONAL.values():
        for name in names:
            st.session_state[f"game_{name}"] = optional_widget_value(name, draft[name])
    st.session_state.draft = draft
    st.session_state.pop("result", None)
    reset_simulation()


def localize_price(key):
    value = st.session_state[key]
    if re.fullmatch(r"[0-9]+\.[0-9]+", value):
        st.session_state[key] = value.replace(".", ",")


def main_field(name, categories, prefix, initial):
    value = initial.get(name)
    if name == "Жанр":
        genres = [None, *categories[name]]
        return st.selectbox("Жанр", genres, index=genres.index(value) if value in genres else 0,
                            format_func=lambda item: GENRES.get(item, item) if item else "Не знаю",
                            key=f"{prefix}_genre")
    if name == PRICE:
        key = f"{prefix}_price"
        value = st.text_input("Цена, $", value="" if value is None else str(value).replace(".", ","),
                              placeholder="Например, 19,99", key=key,
                              on_change=localize_price, args=(key,))
        st.caption("0 — бесплатная игра. Пустое поле — цена неизвестна")
        return value
    label, help_text = QUESTIONS[name]
    return st.text_input(label, "" if value is None else str(value), key=f"{prefix}_{name}", placeholder="12 500" if name == WISH else "50 000",
                         help=help_text)


def main_fields(categories, initial):
    raw = {"Жанр": main_field("Жанр", categories, "base", initial)}
    for column, name in zip(st.columns(2), (WISH, TRAILER), strict=True):
        with column:
            raw[name] = main_field(name, categories, "base", initial)
    raw[PRICE] = main_field(PRICE, categories, "base", initial)
    return raw


def model_price(value):
    if isinstance(value, str):
        value = value.strip()
        if value and not re.fullmatch(r"[0-9]+(?:[,.][0-9]+)?", value):
            raise ValueError("Цена — введите неотрицательное число, например 19,99.")
    return model_value(PRICE, value)


def normalize(raw):
    row = {}
    for name in NAMES:
        value = raw.get(name)
        if name in (WISH, TRAILER) and isinstance(value, str):
            digits = "".join(value.split())
            if digits and not (digits.isascii() and digits.isdecimal() and len(digits) <= 16):
                raise ValueError(f"{QUESTIONS[name][0]} — введите целое число.")
            value = int(digits) if digits else None
        row[name] = model_price(value) if name == PRICE else model_value(name, value)
    return row


def reset_simulation():
    for key in list(st.session_state):
        if key == "comparison" or key.startswith("simulation_"):
            del st.session_state[key]


def show_simulation(row, score, categories):
    st.subheader("Сравнить сценарии развития игры", anchor="compare-scenarios")
    st.caption("Выберите, что хотите изменить. Остальные характеристики берутся из текущего проекта.")
    with st.expander("Настроить альтернативный сценарий", expanded=False):
        initial = row.copy()
        for name in (WISH, TRAILER):
            if initial[name] is not None:
                initial[name] = number(initial[name] * 1000)
        draft = st.session_state.get("simulation_draft", {})
        if not isinstance(draft, dict):
            draft = {}
        saved_selection = st.session_state.get("simulation_selected", [])
        st.markdown("**Что изменить**")
        with st.container(horizontal=True, gap="medium"):
            selected = [
                name for name in MAIN_FIELDS
                if st.checkbox(PLAIN[name], value=name in saved_selection,
                               key=f"simulation_select_{name}")
            ]
        edits = {name: main_field(name, categories, "simulation_edit", {**initial, **draft})
                 for name in selected}
        st.session_state.simulation_draft = {**draft, **edits}
        st.session_state.simulation_selected = selected
        if PRICE in edits:
            price_range_notice(edits[PRICE])

        run, reset = st.columns(2)
        reset.button("Сбросить изменения", on_click=reset_simulation, type="tertiary")
        if run.button("Сравнить оценки", disabled=not selected, type="primary"):
            st.session_state.pop("comparison", None)
            try:
                changes = normalize(edits)
                alternative = {**row, **{name: changes[name] for name in edits}}
                if alternative == row:
                    st.info("Измените хотя бы одну характеристику, чтобы сравнить сценарии.")
                else:
                    with st.spinner("Считаем альтернативный сценарий…"):
                        st.session_state.comparison = (alternative, forecast_score(alternative))
            except ValueError as error:
                st.error(str(error))
            except Exception:
                LOG.exception("Scenario failed")
                st.error("Не удалось рассчитать сценарий. Попробуйте ещё раз.")
    comparison = st.session_state.get("comparison")
    if comparison:
        alternative, new_score = comparison
        try:
            changes = normalize(edits)
            current = {**row, **{name: changes[name] for name in edits}}
        except ValueError:
            current = None
        if current != alternative:
            st.info("Альтернативный сценарий изменился. Сравните оценки заново.")
            return
        changed = [name for name in MAIN_FIELDS if row[name] != alternative[name]]
        before, after = st.columns(2)
        for column, key, heading, scenario, value in (
            (before, "scenario_a", "Текущий проект", row, score),
            (after, "scenario_b", "Новый вариант", alternative, new_score),
        ):
            with column.container(key=key):
                st.metric(heading, percent(value, 2))
                st.html('<dl class="scenario-fields">' + "".join(
                    f"<div><dt>{escape(PLAIN[name])}</dt>"
                    f"<dd>{escape(feature_value(name, scenario[name]))}</dd></div>"
                    for name in changed
                ) + "</dl>")
        difference = new_score - score
        direction = "up" if difference > 0 else "down" if difference < 0 else "flat"
        st.html(f'<p class="scenario-difference {direction}">Разница <strong>{signed(difference)}</strong></p>')
        if (row[PRICE] is not None and alternative[PRICE] is not None
                and alternative[PRICE] > row[PRICE] and new_score > score):
            with st.container(key="price_context"):
                st.info("Модель выявляет закономерности исторических данных. "
                        "Повышение цены само по себе не гарантирует повышения успешности игры")
    st.caption("Сравнение показывает реакцию модели. Реальный эффект изменений может отличаться.")


def optional_label(name, value):
    if FIELD_MAP[name][2] == "binary":
        return f"{PLAIN[name]}: {'да' if value else 'нет'}"
    units = {"Размер команды": "чел.", "Количество поддерживаемых языков": "языков",
             "Размер игры (ГБ)": "ГБ", "Бюджет издателя (тыс.)": "тыс. $"}
    if name in units:
        return f"{number(value, 0 if float(value).is_integer() else 2)} {units[name]}"
    if name == "Возрастное ограничение":
        return f"{value}+"
    if name == YEAR:
        return f"Релиз: {value}"
    return str(value)


def feature_value(name, value):
    if value is None:
        return "Неизвестно"
    if FIELD_MAP[name][2] == "binary":
        return "Да" if value else "Нет"
    if name in (WISH, TRAILER):
        return number(value * 1000)
    if name == PRICE:
        return "Бесплатная (0 $)" if value == 0 else f"{number(value, 2)} $"
    if name == "Жанр":
        return GENRES.get(value, value)
    if name == YEAR:
        return str(int(value))
    return optional_label(name, value)


@st.cache_data(show_spinner=False)
def get_price_summary():
    try:
        return price_summary()
    except (OSError, ValueError):
        LOG.exception("Price study summary unavailable")
        return {}


def price_range_notice(value):
    try:
        price = model_price(value)
    except ValueError:
        return
    if price is None:
        return
    limit = 65
    if limit is not None and price > limit:
        st.warning(f"V86 учитывает цену до ${number(limit, 2)}. "
                   "Более высокая цена обрабатывается как пропуск.")


def show_score(row, result, submitted):
    score, _, contributions = result
    animation = ""
    if submitted:
        count = st.session_state.get("gauge_runs", 0) + 1
        st.session_state.gauge_runs = count
        animation = f" fill-gauge run-{count}"
    st.html(f"""
        <div class="potential-gauge{animation}" role="img" aria-label="Потенциал вашей игры: {percent(score)} по шкале от 0 до 100"
             style="--gauge-fill:{score * 180:.8f}deg">
            <div class="gauge-track" aria-hidden="true"></div>
            <div class="score" aria-hidden="true">{percent(score)}</div>
            <div class="range" aria-hidden="true"><span>0 %</span><span>100 %</span></div>
        </div>
    """)
    name, contribution = max(zip(NAMES, contributions or [0] * len(NAMES), strict=True), key=lambda pair: abs(pair[1]))
    if contribution:
        direction = "положительный" if contribution > 0 else "отрицательный"
        label = PLAIN[name]
        label = label[:1].lower() + label[1:]
        st.write(f"Главный {direction} фактор — {label}: {feature_value(name, row[name])}.")
    st.caption("Выше число — выше потенциал по введённым данным. Успех игры зависит и от других факторов.")
    st.html('<a class="scenario-link" href="#compare-scenarios">Сравнить сценарии <span aria-hidden="true">↓</span></a>')


def show_result(row, result):
    score, baseline, contributions = result
    if contributions is None:
        st.info("Прогноз рассчитан. Объяснение пока недоступно. Его можно запросить новым расчётом.")
        return
    if row[YEAR] is not None and not 2012 <= row[YEAR] <= 2025:
        st.warning("Год за пределами 2012–2025 учтён как пропуск.")
    if all(row[name] is None for name in (WISH, TRAILER)):
        st.info("Добавления в желаемое и просмотры не указаны. Модель оценила интерес по доступным данным.")
    ranking = sorted(zip(NAMES, contributions, strict=True), key=lambda item: abs(item[1]), reverse=True)
    positives = [(name, value) for name, value in ranking if value > 1e-8][:3]
    negatives = [(name, value) for name, value in ranking if value < -1e-8][:3]
    st.subheader("Почему получился такой прогноз?")
    shown = positives + negatives
    if shown:
        factors = pd.DataFrame([
            {"factor": f"{PLAIN[name]} · без данных" if row[name] is None else PLAIN[name], "value": value * 100,
             "direction": "Повышает" if value > 0 else "Снижает", "label": signed(value),
             "input": "Не указано" if row[name] is None else "Указано"}
            for name, value in shown
        ])
        extent = factors.value.abs().max() * 1.12
        chart = alt.Chart(factors).mark_bar(cornerRadiusEnd=4, size=20).encode(
            x=alt.X("value:Q", title="Снижает ← вклад → Повышает",
                    scale=alt.Scale(domain=[-extent, extent], nice=False)),
            y=alt.Y("factor:N", title=None, sort=factors.factor.tolist(),
                    axis=alt.Axis(labelLimit=150, labelFontSize=13)),
            color=alt.Color("direction:N", scale=alt.Scale(
                domain=["Снижает", "Повышает"], range=[COLORS["negative"], COLORS["primary"]]), legend=None),
            tooltip=[alt.Tooltip("factor:N", title="Характеристика"),
                     alt.Tooltip("direction:N", title="Направление"),
                     alt.Tooltip("input:N", title="Значение в форме"),
                     alt.Tooltip("label:N", title="Вклад")],
        ).properties(height=len(shown) * 35)
        zero = alt.Chart(pd.DataFrame({"value": [0]})).mark_rule(
            color=COLORS["muted"], strokeWidth=1.5,
        ).encode(x="value:Q")
        st.altair_chart(chart_style(chart + zero), width="stretch", theme=None)
    st.caption("Диаграмма показывает, как модель рассчитала оценку. Она помогает выбрать, что исследовать дальше.")
    ideas = [RESEARCH[name] for name, _ in negatives if name in RESEARCH and row[name] is not None]
    st.subheader("Что можно попробовать улучшить?")
    if ideas:
        for idea in ideas:
            st.write(f"• {idea}")
    elif any(row[name] is None for name in (WISH, TRAILER)):
        st.write("Соберите фактические данные о добавлениях в желаемое и просмотрах трейлера, затем повторите расчёт.")
    else:
        st.write("Сравните дорелизные показатели с играми того же жанра и проверьте альтернативные значения в симуляторе.")
    with st.expander("Подробное объяснение для аналитиков"):
        residual = score - baseline - sum(contributions)
        st.write(f"Фоновая оценка {percent(baseline)} + сумма вкладов ({signed(sum(contributions))}) "
                 f"= {percent(score)}. Остаток до округления: {residual:.2e} на шкале 0–1.")
        st.caption("Приближённый интервенционный SHAP. Для каждой фоновой игры признаки заменяются в случайном порядке. "
                   "Средние приращения вычисляются на выходе ансамбля на шкале 0–1, поэтому таблица использует процентные пункты. "
                   "Сочетания признаков в перестановках могут редко встречаться среди реальных игр.")
        st.dataframe(pd.DataFrame({
            "Характеристика": [PLAIN[name] for name, _ in ranking],
            "Поле модели": [name for name, _ in ranking],
            "Вклад, п. п.": [round(value * 100, 4) for _, value in ranking],
        }), hide_index=True)


def page_hero(page):
    title, subtitle = {
        PAGES[0]: ("Станет ли ваша<br>игра <em>хитом?</em>",
                   "Оцените потенциал релиза по характеристикам игры, вишлистам и просмотрам трейлера."),
        PAGES[1]: ("Аналитика<br><em>рынка</em>",
                   "Сравните долю хитов по жанрам, ценам и интересу игроков до релиза."),
        PAGES[2]: ("О <em>модели</em>",
                   "Как формируется оценка игры и насколько точно она предсказывает успех на исторических данных."),
    }[page]
    hero = (ROOT / "forecast_hero.html").read_text(encoding="utf-8")
    hero = hero.replace("{{title}}", title).replace("{{subtitle}}", escape(subtitle))
    scene, label = {
        PAGES[0]: ("pad", "3D-геймпад"),
        PAGES[1]: ("market", "Объёмная диаграмма"),
        PAGES[2]: ("network", "Сеть связанных узлов"),
    }[page]
    hero = hero.replace("{{scene}}", scene).replace("{{label}}", label)
    engine = base64.b64encode(
        b"if (!window.THREE) {\n" + (ROOT / "vendor/three.min.js").read_bytes()
        + b"\n}\n" + (ROOT / "gamepad.js").read_bytes()
        + (ROOT / "liquid.js").read_bytes()
    ).decode("ascii")
    st.html(hero.replace("/* THREE_ENGINE */", engine), unsafe_allow_javascript=True)


def forecast_page(report):
    categories = report["categories"]
    if st.session_state.get("score_version") != "v86-v85-chain-4":
        st.session_state.pop("result", None)
        reset_simulation()
        st.session_state.score_version = "v86-v85-chain-4"
    form, result_area = st.columns([1.2, 1])
    extra_area = st.container()
    details = st.container()
    with form, st.container(key="game_card", border=True, height="stretch"):
        with st.container(horizontal=True, gap="small", vertical_alignment="center"):
            st.header("Характеристики игры")
            with st.popover("Примеры"):
                for name, values in EXAMPLES.items():
                    supplied = not values
                    st.button(name, on_click=set_fields,
                              args=(report["example"] if supplied else values, supplied))
            st.button("Очистить", on_click=set_fields, args=({},), type="tertiary")
        initial = st.session_state.get("draft", {})
        raw = main_fields(categories, initial)
        price_range_notice(raw[PRICE])
        submitted = st.button("Получить прогноз", type="primary", width="stretch")
    previous = st.session_state.get("draft", {})
    optional = {name: previous.get(name) for names in OPTIONAL.values() for name in names}
    with extra_area.expander("Уточнить характеристики"):
        for group, names in OPTIONAL.items():
            st.markdown(f"**{group}**")
            columns = st.columns(3)
            for index, name in enumerate(names):
                with columns[index % 3]:
                    st.session_state.setdefault(f"game_{name}", optional_widget_value(name, optional[name]))
                    optional[name] = field(name, categories)
    summary = [optional_label(name, value) for name, value in optional.items() if value is not None]
    if summary:
        extra_area.caption("Указано · " + " · ".join(summary))
    else:
        extra_area.caption("Дополнительные характеристики пока не указаны.")
    raw.update(optional)
    st.session_state.draft = raw.copy()
    with result_area, st.container(key="score_card", border=True, height="stretch"):
        st.header(
            "Потенциал вашей игры",
            help="Процент показывает итоговую оценку ансамбля на шкале от 0 до 100. "
                 "Калибровка вероятностей не подтверждена, поэтому по этому числу нельзя определить "
                 "точную вероятность коммерческого успеха.",
        )
        if submitted:
            try:
                row = normalize(raw)
                if all(value is None for value in row.values()):
                    raise ValueError("Укажите хотя бы одну характеристику для расчёта, например жанр или цену.")
                previous_result = st.session_state.get("result")
                if not previous_result or previous_result[0] != row or previous_result[1][2] is None:
                    with st.spinner("Рассчитываем прогноз…"):
                        score = forecast_score(row)
                        try:
                            baseline, contributions = calculate_explanation(row, report["background"], "v86-v85-chain-4")
                        except Exception:
                            LOG.exception("Forecast explanation failed")
                            baseline, contributions = None, None
                    if not previous_result or previous_result[0] != row:
                        reset_simulation()
                    st.session_state.result = (row, (score, baseline, contributions))
            except ValueError as error:
                st.error(str(error))
            except Exception:
                LOG.exception("Forecast failed")
                st.error("Не удалось рассчитать прогноз. Попробуйте ещё раз.")
        result = st.session_state.get("result")
        try:
            current = normalize(raw)
        except ValueError:
            current = None
        if result and result[0] == current:
            show_score(*result, submitted)
        elif result:
            st.info("Характеристики изменены. Обновите прогноз.")
        else:
            st.html('<div class="empty"><div class="waiting-dial" aria-hidden="true"><span>—</span></div><strong>Ожидает расчёта</strong><p>Укажите характеристики игры и нажмите «Получить прогноз».</p></div>')
    if result and result[0] == current:
        with details:
            show_result(*result)
            show_simulation(result[0], result[1][0], categories)


def share_chart(data, description):
    data = data.assign(
        group_label=data.group,
        value_label=data.share.map(lambda value: percent(value) if pd.notna(value) else "Нет наблюдений"),
        bar_color=data.group.map(lambda group: COLORS["missing"] if group == MISSING else COLORS["primary"]),
    )
    base = alt.Chart(data).encode(
        y=alt.Y("group_label:N", sort=data.group_label.tolist(), title=None,
                axis=alt.Axis(labelLimit=160, labelPadding=6, ticks=False, domain=False,
                              labelFontSize=14)),
        tooltip=[
            alt.Tooltip("group:N", title="Группа"),
            alt.Tooltip("games:Q", title="Игр"),
            alt.Tooltip("hits:Q", title="Хитов"),
            alt.Tooltip("value_label:N", title="Доля хитов"),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, size=17).encode(
        x=alt.X("share:Q", title="Доля хитов", stack=None,
                scale=alt.Scale(domain=[0, 1], nice=False),
                axis=alt.Axis(format=".0%", labelFontSize=14, values=[0, .5, 1])),
        color=alt.Color("bar_color:N", scale=None, legend=None),
    )
    labels = base.mark_text(align="left", dx=7, fontWeight=700, color=COLORS["text"],
                            fontSize=14).encode(
        x=alt.datum(1), text="value_label:N",
    )
    chart = (bars + labels).properties(padding={"left": 4, "right": 108, "top": 4, "bottom": 4},
        height=37 * len(data), description=description,
    )
    st.altair_chart(chart_style(chart), width="stretch", theme=None)


MARKET_SECTIONS = {
    "Интерес игроков": ("wishlist", "Как интерес игроков связан с успехом игры",
                       "Доля игр, ставших хитами, в каждой группе по количеству добавлений в желаемое до релиза."),
    "Трейлер": ("trailer", "Как просмотры трейлера связаны с долей хитов",
                "Игры сгруппированы по числу просмотров трейлера до релиза."),
    "Жанры": ("genre", "В каких жанрах доля хитов выше",
              "Доля хитов среди игр каждого жанра."),
    "Цена": ("price", "Как доля хитов различается по цене",
             "Цены указаны в долларах США. Бесплатные игры выделены в отдельную группу."),
    "Инди-игры": ("indie", "Как различается доля хитов у инди и остальных игр",
                  "Игры с неизвестным статусом выделены в отдельную группу."),
}


@st.cache_data(show_spinner=False)
def get_price_study():
    return hit_share_differences(), rpg_sensitivity()


def show_price_study():
    summary = get_price_summary()
    try:
        differences, sensitivity = get_price_study()
        hit_median = summary["median_hit_price_usd"]
        other_median = summary["median_other_price_usd"]
        limit = summary["train_price_max_usd"]
    except (OSError, ValueError, KeyError):
        LOG.exception("Saved price study unavailable")
        st.caption("Результаты исследования цены сейчас недоступны.")
        return

    st.subheader("Как меняется связь цены с долей хитов")
    st.write("Более дорогие игры в исследуемой выборке чаще становились хитами, "
             "однако эта связь существенно меняется при учёте других характеристик")
    first, second = st.columns(2)
    first.metric("Медианная цена хитов", f"${number(hit_median, 2)}")
    second.metric("Медианная цена остальных игр", f"${number(other_median, 2)}")
    st.caption("Разница долей хитов между играми за $20–40 и $10–20. "
               "Слева доля выше у группы $10–20, справа — у группы $20–40.")
    values = pd.DataFrame([
        {"method": label, "delta": value * 100, "label": signed(value)}
        for label, value in differences
    ])
    span = max(abs(values.delta)) * 1.65
    base = alt.Chart(values).encode(
        y=alt.Y("method:N", sort=values.method.tolist(), title=None,
                axis=alt.Axis(labelLimit=178, labelFontSize=13)),
        x=alt.X("delta:Q", title="Разница долей, п. п.",
                scale=alt.Scale(domain=[-span, span], nice=False),
                axis=alt.Axis(values=[-15, -10, -5, 0, 5, 10, 15])),
        tooltip=[alt.Tooltip("method:N", title="Сравнение"), alt.Tooltip("label:N", title="Разница")],
    )
    bars = base.mark_bar(size=19, cornerRadiusEnd=3).encode(
        color=alt.condition(alt.datum.delta < 0, alt.value(COLORS["negative"]), alt.value(COLORS["primary"]))
    )
    positive = base.transform_filter(alt.datum.delta >= 0).mark_text(
        align="left", dx=5, color=COLORS["text"], fontSize=13,
    ).encode(text="label:N")
    negative = base.transform_filter(alt.datum.delta < 0).mark_text(
        align="right", dx=-5, color=COLORS["text"], fontSize=13,
    ).encode(text="label:N")
    zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(
        color=COLORS["muted"], strokeWidth=1.5,
    ).encode(x="zero:Q")
    chart = (bars + zero + positive + negative).properties(height=118)
    st.altair_chart(chart_style(chart), width="stretch", theme=None)
    st.caption("Это наблюдение по выборке. Оно не показывает, что повышение цены само по себе меняет шансы игры.")

    with st.expander("Методика и реакция прежней демо-модели"):
        st.write("Для первого сравнения взяты наблюдаемые доли. Для второго сравнили игры внутри групп "
                 "по числу вишлистов и просмотров трейлера. В третьем также учли жанр, инди-статус "
                 "и размер команды. В каждом сопоставлении обе ценовые группы получили одинаковые веса.")
        low, high, contributions, curves = sensitivity
        st.markdown("**Контрольная RPG · $10 → $40**  \n"
                    f"Прогноз: {number(low * 100, 2)} % → {number(high * 100, 2)} % "
                    f"({signed(high - low)}). Остальные характеристики фиксированы.")
        st.dataframe(pd.DataFrame({
            "Часть ансамбля": [name for name, _ in contributions],
            "Вклад с учётом веса": [signed(value) for _, value in contributions],
        }), hide_index=True)
        colors = [COLORS["primary"], COLORS["negative"], COLORS["series-alt"], COLORS["text"]]
        lines = alt.Chart(curves).mark_line().encode(
            x=alt.X("usd:Q", title="Цена, $", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("score:Q", title="Прогноз, %", axis=alt.Axis(format=".0%"),
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("model:N", title=None,
                            scale=alt.Scale(domain=curves.model.unique().tolist(), range=colors),
                            legend=alt.Legend(orient="bottom", columns=1)),
            strokeDash=alt.StrokeDash("model:N", legend=None),
            tooltip=[alt.Tooltip("model:N", title="Модель"), alt.Tooltip("usd:Q", title="Цена, $"),
                     alt.Tooltip("score:Q", title="Прогноз", format=".2%")],
        )
        boundary = alt.Chart(pd.DataFrame({"limit": [limit]})).mark_rule(
            color=COLORS["muted"], strokeDash=[4, 4],
        ).encode(x="limit:Q")
        st.altair_chart(chart_style((lines + boundary).properties(height=240)), width="stretch", theme=None)
        st.caption(f"Кривые используют сохранённые расчёты. Вертикальный пунктир отмечает максимум обучающих данных — "
                   f"${number(limit, 2)}. Зависимость нелинейна. При нулевой цене срабатывает отдельный признак "
                   "бесплатной игры. Для более высоких цен качество прогноза не подтверждено.")


def market_page():
    try:
        path = MARKET_SNAPSHOT
        market = get_market((str(path), path.stat().st_mtime_ns))
    except Exception:
        LOG.exception("Market data unavailable")
        st.error("Данные для аналитики недоступны. Прогноз можно рассчитать на странице «Моя игра».")
        with st.expander("Диагностика для аналитиков"):
            st.write("Подробности записаны в журнал приложения.")
        return
    games, hits, share, first, last, excluded_years = market["totals"]
    with st.container(key="market_stats", border=True):
        for column, (label, value) in zip(st.columns(4), [
            ("Игр в выборке", number(games)), ("Хитов", number(hits)),
            ("Доля хитов", percent(share)), ("Годы выпуска", f"{first}–{last}"),
        ], strict=True):
            column.metric(label, value, border=True)
        if excluded_years:
            st.caption(f"Период рассчитан по годам, которые поддерживает модель. Записей за его пределами: {number(excluded_years)}.")
    with st.container(key="market_chart", border=True):
        choice = st.segmented_control("Срез рынка", list(MARKET_SECTIONS), default="Интерес игроков",
                                      required=True, label_visibility="collapsed")
        key, title, caption = MARKET_SECTIONS[choice]
        st.subheader(title)
        data = market[key]
        observed = data.loc[data.games.gt(0) & data.group.ne(MISSING)]
        if len(observed) >= 2:
            if key == "wishlist":
                low, high = observed.iloc[0], observed.iloc[-1]
            else:
                low, high = observed.loc[observed.share.idxmin()], observed.loc[observed.share.idxmax()]
            low, high = sorted((low, high), key=lambda group: group.share)
            st.markdown(f"В обучающей выборке доля хитов выше в группе **«{high.group}»**, "
                        f"чем в группе **«{low.group}»**." if low.share != high.share else
                        "В этих группах наблюдаемая доля хитов совпадает.")
            for column, group in zip(st.columns(2), (low, high), strict=True):
                column.metric(f"{group.group} · {game_count(group.games)}", percent(group.share))
        try:
            share_chart(data, title)
        except Exception:
            LOG.exception("Market chart failed")
            st.error("Диаграмма недоступна. Значения можно посмотреть в таблице.")
            with st.expander("Диагностика диаграммы"):
                st.write("Подробности записаны в журнал приложения.")
        with st.expander("Данные и методика"):
            st.caption(caption)
            if key in {"wishlist", "trailer", "price"}:
                st.caption("Нижняя граница входит в диапазон, верхняя относится к следующей группе.")
            st.caption("Источник — сохранённые сводные данные обучающей выборки. Для цены, вишлистов и просмотров значения за пределами допустимых диапазонов учтены в группе «Нет данных». Малые группы чувствительны к отдельным играм. "
                       "По этому сравнению нельзя установить причину различий.")
            st.dataframe(pd.DataFrame({
                "Группа": data.group, "Игр": data.games, "Хитов": data.hits,
                "Доля хитов": data.share.map(lambda value: percent(value) if pd.notna(value) else "Нет наблюдений"),
            }), hide_index=True)
    if key == "price":
        show_price_study()


def validation_page(report):
    st.subheader("Конкурсная версия и прогноз для новых игр")
    competition = json.loads((ROOT / "competition.json").read_text(encoding="utf-8"))
    st.metric("Public ROC-AUC · конкурсная отправка V86", number(competition["public_roc_auc"], 5))
    st.caption(f"Команда Soft занимала {competition['public_rank']}-е место на сохранённом снимке рейтинга. "
               f"В тестовой выборке {game_count(competition['rows'])}.")
    st.caption("Шкала отражает относительный потенциал, а не вероятность хита. "
               "Неизвестный инди-статус учитывается усреднением двух вариантов.")
    with st.expander("Архив · проверка прежней демо-модели"):
        previous_validation(report)


def previous_validation(report):
    try:
        selection, folds, scores, baseline = get_validation()
    except Exception:
        LOG.exception("Validation results unavailable")
        st.error("Данные проверки модели недоступны. Прогноз можно рассчитать на странице «Моя игра».")
        return
    first, second = st.columns(2)
    with first:
        st.metric("Качество на исторических данных", number(scores["cv"], 3), border=True)
        st.progress(2 * (scores["cv"] - .5), text="0,5 · случайное ранжирование → 1,0 · идеальное")
        st.caption("ROC-AUC по пяти фолдам. Мы несколько раз проверили модель на играх, "
                   "которые она не видела во время соответствующего обучения.")
    with second:
        st.metric("Качество на более новых играх", number(scores["time"], 3), border=True)
        st.progress(2 * (scores["time"] - .5), text="0,5 · случайное ранжирование → 1,0 · идеальное")
        st.caption("ROC-AUC временной проверки. Обучение на играх 2012–2023 годов, проверка на играх 2024–2025 годов.")
    st.html('<aside class="roc-note"><strong>Как читать ROC-AUC</strong><br>'
            'ROC-AUC показывает, как часто модель ставит хит выше другой игры в случайно выбранной паре. '
            'Оценка 0,5 соответствует случайному порядку.</aside>')
    st.write("Временная выборка использовалась при отборе конфигураций. Для независимой проверки на будущих играх нужна новая выборка.")
    mistake = report["mistake"]
    with st.container(border=True):
        st.subheader("Где модель ошиблась")
        actual = "стала хитом" if mistake["target"] else "не стала хитом"
        st.write(f"Игра {mistake['id']} ({mistake['year']}) {actual}. Модель оценила её в {percent(mistake['probability'])}.")
        st.caption("У игры отсутствовали данные о добавлениях в желаемое. Пример взят из воспроизведения временной проверки.")
    with st.expander("Технические подробности и результаты проверки"):
        st.markdown("""
- **Ансамбль.** 65 % оценки даёт смесь логистической регрессии спроса и CatBoost в пропорции 75 к 25. Ещё 35 % даёт квадратичная пробит-регрессия.
- **Признаки.** Конфигурация CatBoost использует 14 исходных и 14 дополнительных признаков. Дополнительные признаки сравнивают цену и дорелизный интерес с историческими ориентирами и учитывают сочетание жанра и мультиплеера. У регрессий свои преобразования.
- **Объяснение.** Приближённый интервенционный SHAP рассчитывается на выходе ансамбля с сохранённой фоновой выборкой из train.csv.
- **Проверка.** Используются пять фиксированных фолдов и временное разбиение. Обучение для временной проверки охватывает 2012–2023 годы, проверка — 2024–2025 годы.
- **Интерпретация оценки.** Для демо-ансамбля калибровка не подтверждена. Число следует читать как оценку модели.
        """)
        st.write(f"Конфигурация ансамбля: `{selection['candidate']}`. "
                 "Источник — model/results_maximum/experiments.csv и selection.json.")
        st.dataframe(folds[["fold", "auc"]].rename(columns={"fold": "Фолд", "auc": "ROC-AUC"}),
                     hide_index=True, column_config={"ROC-AUC": st.column_config.NumberColumn(format="%.6f")})
        st.dataframe(pd.DataFrame({
            "Конфигурация": ["Базовая смесь", "Демо-ансамбль"],
            "5 фолдов": [baseline["cv"], scores["cv"]],
            "2024–2025": [baseline["time"], scores["time"]],
        }), hide_index=True)
        st.caption(f"Повторное обучение для временной проверки дало {number(report['temporal_reproduced'], 6)}. "
                   f"Обучение: {number(report['temporal_train'])} игр. Проверка: {number(report['temporal_validation'])} игр.")
        st.subheader("Какие признаки сильнее влияют на прогноз")
        importance = pd.DataFrame([
            {"feature": PLAIN[name], "importance": 100 * value}
            for name, value in report["mean_abs_shap"].items()
        ]).sort_values("importance", ascending=False)
        chart = alt.Chart(importance).mark_bar(color=COLORS["primary"], cornerRadiusEnd=4).encode(
            y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=155)),
            x=alt.X("importance:Q", title="Средний абсолютный вклад, п. п."),
            tooltip=[alt.Tooltip("feature:N", title="Признак"),
                     alt.Tooltip("importance:Q", title="Важность, п. п.", format=".3f")],
        ).properties(height=28 * len(importance))
        st.altair_chart(chart_style(chart), width="stretch", theme=None)
        st.caption(f"Среднее абсолютное значение приближённого SHAP для {report['shap_sample']} игр. "
                   "Абсолютная величина показывает силу вклада без знака.")


def methods_page():
    st.subheader("Как модель получает прогноз", help="Схема прежней демо-модели.")
    st.html("""
        <section class="model-flow" aria-label="Архитектура прогноза">
          <div class="flow-node">Характеристики игры</div>
          <div class="flow-arrow" aria-hidden="true"></div>
          <div class="flow-node">Обработка данных и подготовка признаков</div>
          <div class="flow-arrow" aria-hidden="true"></div>
          <div class="flow-branches">
            <div class="flow-node">Логистическая регрессия спроса</div>
            <div class="flow-node">CatBoost</div>
            <div class="flow-node">Квадратичная пробит-регрессия</div>
          </div>
          <div class="flow-arrow" aria-hidden="true"></div>
          <div class="flow-node">Объединение прогнозов с заданными весами</div>
          <div class="flow-arrow" aria-hidden="true"></div>
          <div class="flow-node flow-output">Потенциал вашей игры и объяснение результата</div>
        </section>
    """)


def navigate(page):
    if st.session_state.get("page", PAGES[0]) != page:
        st.session_state.page = page
        st.session_state.scroll_to_top = True


def main():
    st.set_page_config(page_title="Станет ли игра хитом?", layout="wide")
    st.html(f"<style>{css_tokens()}</style>")
    st.html(ROOT / "dashboard.css")
    if st.session_state.pop("scroll_to_top", False):
        st.html("""
            <script>
            requestAnimationFrame(() => {
                if (window.location.hash) {
                    const url = new URL(window.location.href);
                    url.hash = "";
                    window.history.replaceState(null, "", url);
                }
                document.querySelector('[data-testid="stMain"]')?.scrollTo(0, 0);
            });
            </script>
        """, unsafe_allow_javascript=True)
    page = st.session_state.get("page", PAGES[0])
    with st.container(key="page_nav", horizontal=True, vertical_alignment="center", gap="small"):
        st.html("""<div class="product-brand">Хитометр</div>""", width="content")
        for name in PAGES:
            st.button(name, key=f"page_{name}", type="primary" if name == page else "secondary",
                      on_click=navigate, args=(name,))
    page_hero(page)
    if page == PAGES[1]:
        market_page()
        return
    try:
        report = get_report()
    except Exception:
        LOG.exception("Demo report unavailable")
        st.error("Не удалось загрузить данные приложения. Обновите страницу или откройте аналитику.")
        return
    if page == PAGES[0]:
        forecast_page(report)
    else:
        with st.container(key="model_flow", border=True):
            try:
                path = MARKET_SNAPSHOT
                games, *_ = get_market((str(path), path.stat().st_mtime_ns))["totals"]
                st.caption(f"Обучающая выборка · {game_count(games)}")
            except (FileNotFoundError, OSError):
                st.caption("Размер выборки доступен при наличии обучающих данных.")
            methods_page()
        with st.container(key="model_validation", border=True):
            validation_page(report)


if __name__ == "__main__":
    main()
