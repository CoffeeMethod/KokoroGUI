"""Favorites and hidden models (`core/model_prefs.py`)."""
import pytest

from kokoro_gui.core import model_prefs as prefs

IDS = ["a", "b", "c", "d"]


def _settings(favorites=(), hidden=()):
    return {"model_favorites": list(favorites), "model_hidden": list(hidden)}


@pytest.mark.parametrize("value", [None, "a", 3, {"a": 1}])
def test_a_setting_that_is_no_list_counts_as_empty(value):
    assert prefs.clean_ids(value) == []
    assert prefs.state_of({"model_favorites": value, "model_hidden": value}, "a") == prefs.MORE


def test_only_strings_are_kept_and_each_once():
    assert prefs.clean_ids(["a", 1, None, "", "b", "a", ["c"]]) == ["a", "b"]


def test_a_picker_lists_favorites_then_the_rest_without_the_hidden():
    settings = _settings(["c", "a", "not installed"], ["d"])
    assert prefs.picker_groups(settings, IDS) == (["c", "a"], ["b"])


def test_with_no_favorite_everything_not_hidden_comes_first():
    assert prefs.picker_groups(_settings(hidden=["b"]), IDS) == (["a", "c", "d"], [])
    assert prefs.picker_groups(_settings(["elsewhere"]), IDS) == (IDS, [])


def test_the_model_in_use_is_listed_even_when_hidden():
    settings = _settings(["a"], ["d"])
    assert prefs.picker_groups(settings, IDS, current="d") == (["a", "d"], ["b", "c"])
    assert prefs.picker_groups(settings, IDS, current="b") == (["a"], ["b", "c"])
    assert prefs.picker_groups(settings, IDS, current="gone") == (["a"], ["b", "c"])


def test_moving_a_model_between_the_states():
    settings = _settings(["a", "x"], ["d"])
    for state in (prefs.FAVORITE, prefs.HIDDEN, prefs.MORE, prefs.HIDDEN, prefs.FAVORITE):
        settings.update(prefs.with_state(settings, "d", state))
        assert prefs.state_of(settings, "d") == state
    assert settings == _settings(["a", "x", "d"])
    # Starring a favorite again keeps its place.
    assert prefs.with_state(settings, "a", prefs.FAVORITE)["model_favorites"] == ["a", "x", "d"]


def test_dummy_starts_hidden():
    from kokoro_gui.qt import spec

    assert prefs.state_of(spec.SETTINGS_DEFAULTS, "dummy") == prefs.HIDDEN
