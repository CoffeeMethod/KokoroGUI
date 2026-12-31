"""Which models the pickers offer: favorites first, then the rest, and the
hidden ones only in Options > Models.

Two lists of engine ids in the app settings, `model_favorites` and
`model_hidden`, never in a project. They are read through `clean_ids`, since
`config_qt.json` is untrusted. An id this install doesn't know stays, so a
favorite survives an uninstall. Hiding is about the pickers only: a character
on a hidden model keeps it and generates with it.
"""
from __future__ import annotations

FAVORITES_KEY = "model_favorites"
HIDDEN_KEY = "model_hidden"

FAVORITE, MORE, HIDDEN = "favorite", "more", "hidden"


def clean_ids(value) -> list:
    """The non-empty strings of `value`, each once, in order; `[]` for
    anything that isn't a list."""
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(v for v in value if isinstance(v, str) and v))


def state_of(settings: dict, engine_id: str) -> str:
    """`FAVORITE`, `HIDDEN` or `MORE`. An id in both lists is a favorite."""
    if engine_id in clean_ids(settings.get(FAVORITES_KEY)):
        return FAVORITE
    return HIDDEN if engine_id in clean_ids(settings.get(HIDDEN_KEY)) else MORE


def with_state(settings: dict, engine_id: str, state: str) -> dict:
    """The two settings after `engine_id` moves to `state`, as
    `{key: list}`. A new favorite goes last."""
    favorites = [e for e in clean_ids(settings.get(FAVORITES_KEY)) if e != engine_id or state == FAVORITE]
    hidden = [e for e in clean_ids(settings.get(HIDDEN_KEY)) if e != engine_id]
    if state == FAVORITE and engine_id not in favorites:
        favorites.append(engine_id)
    elif state == HIDDEN:
        hidden.append(engine_id)
    return {FAVORITES_KEY: favorites, HIDDEN_KEY: hidden}


def picker_groups(settings: dict, engine_ids, current=None) -> tuple:
    """`(first, more)` for a picker over `engine_ids`: the favorites in the
    order they were starred, then the others. `current`, the model in use, is
    always in one of them, also when it is hidden. With no favorite among
    them everything that isn't hidden comes first."""
    ids = list(engine_ids)
    first = [e for e in clean_ids(settings.get(FAVORITES_KEY)) if e in ids]
    more = [e for e in ids if state_of(settings, e) == MORE]
    if not first:
        first, more = more, []
    if current in ids and current not in first and current not in more:
        first.append(current)
    return first, more
