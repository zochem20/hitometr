"""Shared colors for dashboard surfaces and Vega-Lite charts."""
COLORS = {
    "background": "#090D19",
    "surface": "#11192C",
    "surface-secondary": "#1A2640",
    "input-light": "#182238",
    "text-on-light-muted": "#A6B4CF",
    "surface-accent": "#111C34",
    "primary": "#99DEFD",
    "primary-hover": "#C3EFFF",
    "button-ink": "#091A30",
    "text": "#F3F6FF",
    "muted": "#A6B4CF",
    "positive": "#A0F2DA",
    "negative": "#FCA2AA",
    "warning-text": "#FFBDC9",
    "border": "#3F5171",
    "grid": "#293955",
    "missing": "#8190AC",
    "series-alt": "#B49AFF",
}


def css_tokens():
    return ":root {" + ";".join(f"--dash-{key}:{value}" for key, value in COLORS.items()) + "}"


def chart_style(chart):
    return chart.configure(background="transparent").configure_axis(
        labelColor=COLORS["text"], titleColor=COLORS["text"],
        gridColor=COLORS["grid"], domainColor=COLORS["border"], tickColor=COLORS["border"],
    ).configure_view(stroke=None)
