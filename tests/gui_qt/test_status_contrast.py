"""The status line on the progress bar is centred over both the track and
the filled chunk, so every kind has to read on both (4.5:1, WCAG AA)."""
import re

import pytest

from kokoro_gui.qt import theme


def _rgb(value):
    if value.startswith("#"):
        return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5)), 1.0
    r, g, b, a = (float(p) for p in re.match(r"rgba\((.*)\)", value).group(1).split(","))
    return (r, g, b), a


def _luminance(rgb):
    def linear(c):
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (linear(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a, b):
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("name", theme.THEME_NAMES)
@pytest.mark.parametrize("kind", ["info", "error", "warning", "success", "busy"])
def test_status_text_reads_on_the_track_and_the_chunk(name, kind):
    sheet = theme.stylesheet(theme.palette_for(name))
    bar = re.search(r"QProgressBar \{(.*?)\}", sheet, re.S).group(1)
    track, _ = _rgb(re.search(r"background: ([^;]+);", bar).group(1))
    selector = "QProgressBar" if kind == "info" else f'QProgressBar[kind="{kind}"]'
    rule = re.search(re.escape(selector) + r" \{(.*?)\}", sheet, re.S).group(1)
    text, _ = _rgb(re.search(r"(?<![-\w])color: ([^;]+);", rule).group(1))
    chunk, alpha = _rgb(re.search(r"QProgressBar::chunk \{ background: ([^;]+);", sheet).group(1))
    filled = tuple(alpha * c + (1 - alpha) * t for c, t in zip(chunk, track))

    assert _contrast(text, track) >= 4.5
    assert _contrast(text, filled) >= 4.5


def test_a_theme_switch_recolors_the_status_line(qt_app):
    bar = qt_app.transport_dock.progress_bar
    qt_app.transport_dock.set_status("Saved.", "success")
    for name in theme.THEME_NAMES:
        qt_app.set_theme(name)
        bar.ensurePolished()
        assert bar.palette().text().color().name() == theme.palette_for(name).status_success
