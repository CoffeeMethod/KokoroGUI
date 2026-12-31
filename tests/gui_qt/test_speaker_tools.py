"""Saying who speaks from the page itself (grill PG37): the bar over a
highlight, the right-click menu with the clip's own settings, the `@` picker,
a speaker picked for an empty line, and what the page's margin shows."""
import json
import os

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QContextMenuEvent, QMouseEvent, QPaintEvent, QTextCursor
from PySide6.QtWidgets import QApplication, QInputDialog, QWidgetAction

from kokoro_gui.daw.models import Character, Segment
from kokoro_gui.qt.speaker_tools import BAR_CHARACTERS, MENU_CHARACTERS, SpeakerPicker
from kokoro_gui.qt.transcript_editor import GUTTER_WIDTH_PX, PAGE_MAX_PX

TEXT = "The door was open.\nMarta, are you there?\nIn the kitchen."


@pytest.fixture
def editor(qt_app):
    document = qt_app.document
    document.characters.append(Character.from_preset_dict("Bob", {"voice": "am_michael", "speed": 1.2}))
    document.characters.append(Character.from_preset_dict("Bella", {}))
    qt_app.transcript_dock.refresh_character_choices()
    editor = qt_app.editor
    editor.textCursor().insertText(TEXT)
    document.assign_character_to_range(0, 18, document.characters[0].id)
    qt_app.resize(1500, 950)
    qt_app.show()
    qt_app.activateWindow()
    editor.setFocus()
    editor.rehighlight()
    QApplication.processEvents()
    return editor


def _select(editor, start, end=None):
    cursor = editor.textCursor()
    cursor.setPosition(start)
    cursor.setPosition(start if end is None else end, QTextCursor.MoveMode.KeepAnchor)
    editor.setTextCursor(cursor)


def _select_text(editor, words):
    start = editor.toPlainText().index(words)
    _select(editor, start, start + len(words))


def _speaker(editor, words):
    document = editor.app.document
    clip = document.clip_covering(document.text.index(words))
    return document.get_character(clip.character_id).name if clip is not None else None


def _gutter(editor):
    editor._gutter.paintEvent(QPaintEvent(editor._gutter.rect()))
    return editor._gutter


def _entries(menu):
    return [a.text() for a in menu.actions() if not a.isSeparator() and not isinstance(a, QWidgetAction)]


def _entry(menu, text):
    return next(a for a in menu.actions() if a.text() == text)


# -- the bar over a highlight --------------------------------------------------------


def test_highlighting_shows_the_characters_and_a_click_assigns_whole_words(editor):
    bar = editor.highlight_bar
    assert not bar.isVisible()
    _select_text(editor, "re you the")  # both ends inside a word
    assert bar.isVisible()
    bob = editor.app.document.characters[1]
    bar.buttons[bob.id].click()

    document = editor.app.document
    assert document.clip_text(document.clips[-1]) == "are you there?"
    assert _speaker(editor, "are you") == "Bob" and _speaker(editor, "Marta") is None
    assert not editor.textCursor().hasSelection() and not bar.isVisible()
    assert editor.app.selection.selected_clip_id == document.clips[-1].id
    editor.app.undo()
    assert _speaker(editor, "are you") is None


def test_the_bar_stays_away_from_blank_text_and_other_fields(editor):
    _select(editor, 18, 19)  # the line break
    assert not editor.highlight_bar.isVisible()
    _select_text(editor, "kitchen")
    assert editor.highlight_bar.isVisible()
    editor.keyPressEvent(_key(Qt.Key.Key_Escape))
    assert not editor.highlight_bar.isVisible() and editor.textCursor().hasSelection()
    _select_text(editor, "In the")
    editor.app.transcript_dock.character_combo.setFocus()
    assert not editor.highlight_bar.isVisible()


def test_the_bar_puts_a_long_cast_in_more(editor):
    document = editor.app.document
    for i in range(BAR_CHARACTERS + 2):
        document.characters.append(Character(name=f"Extra {i}"))
    _select_text(editor, "kitchen")
    bar = editor.highlight_bar
    assert len(bar.buttons) == BAR_CHARACTERS
    rest = [a.text() for a in bar.more_button.menu().actions()]
    assert rest == [c.name for c in document.characters[BAR_CHARACTERS:]]
    bar.more_button.menu().actions()[-1].trigger()
    assert _speaker(editor, "kitchen") == document.characters[-1].name


def test_new_in_the_bar_makes_the_character_and_gives_it_the_words(editor, monkeypatch):
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Old man", True)))
    _select_text(editor, "kitchen.")
    editor.highlight_bar.new_button.click()
    assert _speaker(editor, "kitchen") == "Old man"
    assert editor.app.transcript_dock.character_combo.findText("Old man") >= 0
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("", False)))
    before = len(editor.app.document.characters)
    editor.new_speaker()
    assert len(editor.app.document.characters) == before


# -- the right-click menu ----------------------------------------------------------


def _right_click(editor, words, monkeypatch):
    """Right-clicks the first letter of `words`; returns what the menu held."""
    from kokoro_gui.qt import transcript_editor

    cursor = QTextCursor(editor.document())
    cursor.setPosition(editor.toPlainText().index(words))
    rect = editor.cursorRect(cursor)
    pos = rect.center()
    pos.setX(rect.left() + 3)
    seen = {}

    def build(offset=None, real=editor._build_context_menu):
        menu = real(offset)
        seen["menu"], seen["offset"] = menu, offset
        monkeypatch.setattr(menu, "exec", lambda *_a: None, raising=False)
        return menu

    monkeypatch.setattr(editor, "_build_context_menu", build)
    editor.contextMenuEvent(QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pos, editor.viewport().mapToGlobal(pos)))
    assert transcript_editor  # keeps the import next to its use
    return seen


def test_a_right_click_is_about_the_line_under_it(editor, monkeypatch):
    seen = _right_click(editor, "are you", monkeypatch)
    assert seen["offset"] == TEXT.index("are you")
    names = [c.name for c in editor.app.document.characters]
    menu = editor._build_context_menu()
    assert _entries(menu)[:len(names) + 1] == names + ["New character..."]
    _entry(menu, "Bob").trigger()
    assert _speaker(editor, "Marta") == "Bob" and _speaker(editor, "kitchen") is None
    menu = editor._build_context_menu()
    assert [a.text() for a in menu.actions() if a.isChecked()] == ["Bob"]
    assert "Edit Bob..." in _entries(menu)


def test_a_right_click_inside_the_highlight_keeps_it(editor, monkeypatch):
    _select_text(editor, "are you there")
    _right_click(editor, "you", monkeypatch)
    assert editor.textCursor().selectedText() == "are you there"


def test_the_menu_keeps_every_edit_entry_and_undoes_like_ctrl_z(editor):
    _select_text(editor, "kitchen")
    editor.set_speaker(editor.app.document.characters[1].id)
    menu = editor._build_context_menu()
    names = {a.objectName() for a in menu.actions()}
    assert {"edit-undo", "edit-redo", "edit-cut", "edit-copy", "edit-paste", "edit-delete", "select-all"} <= names
    assert {"How will this be read?"} <= set(_entries(menu))
    next(a for a in menu.actions() if a.objectName() == "edit-undo").trigger()
    assert _speaker(editor, "kitchen") is None  # the assignment, not the typing before it
    assert editor.toPlainText() == TEXT


def test_a_long_cast_goes_into_a_submenu(editor):
    document = editor.app.document
    for i in range(MENU_CHARACTERS):
        document.characters.append(Character(name=f"Extra {i}"))
    _select(editor, 3)
    menu = editor._build_context_menu()
    submenu = _entry(menu, "Characters").menu()
    assert [a.text() for a in submenu.actions()] == [c.name for c in document.characters]


def test_the_menus_entries_have_tooltips(editor):
    _select_text(editor, "door")
    menu = editor._build_context_menu()
    assert menu.toolTipsVisible()
    assert [a.text() for a in menu.actions() if not a.isSeparator() and not isinstance(a, QWidgetAction)
            and a.toolTip().rstrip(".") in ("", a.text().rstrip("."))] == []


def test_play_and_move_from_the_menu(editor, monkeypatch):
    app = editor.app
    clip = app.document.clips[0]
    clip.segments = [Segment(text="The door was open.", audio_path="a.wav", duration=2.0, words=[
        ["The", 0.0, 0.3], ["door", 0.4, 0.8], ["was", 0.9, 1.2], ["open.", 1.3, 2.0]])]
    app._rebuild_transport_schedule()
    seeks, played = [], []
    monkeypatch.setattr(app.transport, "seek", seeks.append)
    monkeypatch.setattr(app.transport, "play", lambda: played.append(True))
    _select(editor, 5)
    menu = editor._build_context_menu(5)
    _entry(menu, "Move timeline here").trigger()
    assert seeks == [pytest.approx(0.4)] and played == []
    _entry(menu, "Play from here").trigger()
    assert seeks[1:] == [pytest.approx(0.4)] and played == [True]


def test_generate_from_the_menu_runs_the_clips(editor, monkeypatch):
    app = editor.app
    asked = []
    monkeypatch.setattr(app, "generate_clip", lambda clip_id: asked.append(clip_id))
    monkeypatch.setattr(app, "generate_selection", lambda: asked.append("selection"))
    _select(editor, 3)
    _entry(editor._build_context_menu(), "Generate").trigger()
    app.document.assign_character_to_range(19, 40, app.document.characters[1].id)
    _select(editor, 3, 30)
    _entry(editor._build_context_menu(), "Generate").trigger()
    assert asked == [app.document.clips[0].id, "selection"]


# -- the clip's own settings in the menu ----------------------------------------------


def _write_fx(app, name):
    import kokoro_gui.qt.app as qt_app_module

    os.makedirs(qt_app_module.FX_PRESETS_DIR, exist_ok=True)
    with open(os.path.join(qt_app_module.FX_PRESETS_DIR, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump({"reverb_enabled": True}, f)
    app.engine.load_fx_preset.return_value = {"reverb_enabled": True}


def test_the_panel_writes_one_undo_step_and_the_dock_follows(editor):
    app = editor.app
    clip = app.document.clips[0]
    _select(editor, 3)
    panel = editor._build_context_menu().settings_panel
    assert panel.spins["speed"].value() == 1.0
    for _ in range(3):
        panel.spins["speed"].stepUp()
    panel.spins["pitch"].setValue(2)
    assert "speed" not in clip.overrides  # held until the steps rest or the menu closes
    panel.commit()
    assert clip.overrides["speed"] == pytest.approx(1.15) and clip.overrides["pitch"] == 2
    assert app.settings_dock.pitch_spin.value() == 2
    app.undo()
    assert "speed" not in clip.overrides and "pitch" not in clip.overrides
    assert app.settings_dock.pitch_spin.value() == 0


def test_the_panel_shows_the_characters_values_and_can_go_back_to_them(editor):
    app = editor.app
    _write_fx(app, "Echo")
    bob = app.document.characters[1]
    clip = app.document.assign_character_to_range(19, 40, bob.id)
    _select(editor, 22)
    panel = editor._build_context_menu().settings_panel
    assert panel.spins["speed"].value() == pytest.approx(1.2)
    assert not panel.reset_btn.isEnabled() and "Bob" in panel.reset_btn.text()
    panel.fx_combo.activated.emit(panel.fx_combo.findData("Echo"))
    assert clip.overrides["fx_preset"] == "Echo" and clip.fx_override
    clip.overrides["volume"] = 0.5
    panel = editor._build_context_menu().settings_panel
    panel.reset_btn.click()
    assert not clip.fx_override and not {"fx_preset", "volume"} & set(clip.overrides)
    app.undo()
    assert clip.fx_override and clip.overrides["volume"] == 0.5


def test_several_clips_take_one_value_as_one_step(editor):
    app = editor.app
    first = app.document.clips[0]
    second = app.document.assign_character_to_range(19, 40, app.document.characters[1].id)
    _select(editor, 2, 30)
    panel = editor._build_context_menu().settings_panel
    assert panel.spins["speed"].is_mixed() and not panel.spins["volume"].is_mixed()
    panel.spins["volume"].setValue(0.8)
    panel.commit()
    assert first.overrides["volume"] == second.overrides["volume"] == pytest.approx(0.8)
    assert "speed" not in first.overrides
    app.undo()
    assert "volume" not in first.overrides and "volume" not in second.overrides


def test_a_clips_own_settings_label_its_line(editor):
    document = editor.app.document
    second = document.assign_character_to_range(19, 40, document.characters[0].id)
    editor.rehighlight()
    assert len(_gutter(editor)._label_rects) == 1  # same speaker, same settings
    second.overrides["speed"] = 1.1
    assert len(_gutter(editor)._label_rects) == 2


# -- `@` ------------------------------------------------------------------------------


def _key(key, text=""):
    from PySide6.QtGui import QKeyEvent

    return QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, text)


def _type(editor, text):
    for char in text:
        editor.keyPressEvent(_key(Qt.Key.Key_At if char == "@" else Qt.Key.Key_A, char))


def test_the_picker_lists_matches_first_and_a_new_name_last(qt_app):
    characters = [Character(name=n) for n in ("Marta", "Tomas", "Mo")]
    rows = [text for text, _color, _choice in SpeakerPicker.matches(characters, "m")]
    assert rows == ["Marta", "Mo", "Tomas", 'New character "m"']
    assert [t for t, _c, _k in SpeakerPicker.matches(characters, "marta")] == ["Marta"]
    assert len(SpeakerPicker.matches(characters, "")) == 3


def test_typing_a_name_after_at_gives_the_line_away_in_one_step(editor):
    _select(editor, TEXT.index("In the"))
    _type(editor, "@bo")
    assert editor.speaker_picker.isVisible() and not editor.highlight_bar.isVisible()
    editor.keyPressEvent(_key(Qt.Key.Key_Return))
    assert editor.toPlainText() == TEXT == editor.app.document.text
    assert _speaker(editor, "In the") == "Bob" and not editor.speaker_picker.isVisible()
    editor.app.undo()
    assert editor.toPlainText() == editor.app.document.text == TEXT.replace("In the", "@boIn the")
    assert _speaker(editor, "In the") is None
    editor.app.redo()
    assert editor.toPlainText() == TEXT and _speaker(editor, "In the") == "Bob"


def test_a_new_name_after_at_makes_the_character(editor):
    _select(editor, TEXT.index("In the"))
    _type(editor, "@Old man")
    editor.keyPressEvent(_key(Qt.Key.Key_Tab))
    assert _speaker(editor, "In the") == "Old man"
    assert editor.toPlainText() == TEXT


def test_arrows_move_and_escape_leaves_the_text(editor):
    _select(editor, TEXT.index("In the"))
    _type(editor, "@")
    first = editor.speaker_picker.choice()
    editor.keyPressEvent(_key(Qt.Key.Key_Down))
    assert editor.speaker_picker.choice() != first
    editor.keyPressEvent(_key(Qt.Key.Key_Up))
    assert editor.speaker_picker.choice() == first
    editor.keyPressEvent(_key(Qt.Key.Key_Escape))
    assert not editor.speaker_picker.isVisible() and "@In the" in editor.toPlainText()


@pytest.mark.parametrize("typed", ["me@home", "@ home", "@well, no"])
def test_an_at_that_is_not_a_name_is_just_text(editor, typed):
    _select(editor, TEXT.index("In the"))
    _type(editor, typed)
    assert not editor.speaker_picker.isVisible()
    assert typed + "In the" in editor.toPlainText()


def test_moving_the_caret_away_closes_the_picker(editor):
    _select(editor, TEXT.index("In the"))
    _type(editor, "@b")
    _select(editor, 2)
    assert not editor.speaker_picker.isVisible()


# -- a speaker for a line with no text yet ---------------------------------------------


def test_a_speaker_picked_on_an_empty_line_speaks_what_is_typed_there(editor):
    app = editor.app
    _select(editor, len(TEXT))
    editor.keyPressEvent(_key(Qt.Key.Key_Return, "\r"))
    _type(editor, "@Bob")
    editor.keyPressEvent(_key(Qt.Key.Key_Return))
    bob = app.document.characters[1]
    assert editor.pending_speaker()[1] is bob
    assert app.transcript_dock.character_combo.currentData() == bob.id
    _type(editor, "Hello there")
    assert _speaker(editor, "Hello") == "Bob" and _speaker(editor, "there", ) in (None, "Bob")
    assert app.document.clip_text(app.document.clip_covering(app.document.text.index("Hello"))) == "Hello there"
    assert editor.pending_speaker() == (-1, None)


def test_leaving_the_empty_line_drops_the_speaker(editor):
    _select(editor, len(TEXT))
    editor.keyPressEvent(_key(Qt.Key.Key_Return, "\r"))
    editor.set_speaker(editor.app.document.characters[1].id)
    assert editor.pending_speaker()[1] is not None
    _select(editor, 0)
    assert editor.pending_speaker() == (-1, None)


def test_the_end_of_a_line_is_still_its_speakers(editor):
    app = editor.app
    _select(editor, 18)
    assert editor.current_clip() is app.document.clips[0]
    assert app.selection.selected_clip_id == app.document.clips[0].id
    assert app.transcript_dock.character_combo.currentData() == app.document.characters[0].id


# -- the margin ------------------------------------------------------------------------


def test_text_nobody_speaks_asks_who_where_it_starts_and_at_the_caret(editor):
    _select(editor, 0)
    assert [start for _r, start, _e in _gutter(editor).who_rects()] == [19]
    _select(editor, TEXT.index("kitchen"))
    assert [start for _r, start, _e in _gutter(editor).who_rects()] == [19, TEXT.index("In the")]
    rect, start, end = _gutter(editor).who_rects()[1]
    assert "Nobody speaks this" in editor._gutter.tooltip_at(rect.center())
    menu = editor._gutter._build_picker_menu(start, end)
    _entry(menu, "Bella").trigger()
    assert _speaker(editor, "In the") == "Bella" and _speaker(editor, "Marta") is None


def test_a_speaker_that_starts_mid_line_is_named_and_can_be_changed(editor):
    document = editor.app.document
    document.assign_character_to_range(9, 18, document.characters[1].id)
    editor.rehighlight()
    ((rect, start, _end),) = _gutter(editor).inline_rects()
    assert start == 9
    menu = editor._gutter._build_picker_menu(start, start + 1)
    assert [a.text() for a in menu.actions() if a.isChecked()] == ["Bob"]


def test_a_one_line_clip_has_room_for_a_row_under_its_name(editor, monkeypatch):
    """The clip's own settings, or the speaker that takes over mid-line, fit
    under the name of a line no taller than one row of text."""
    from PySide6.QtGui import QPainter

    document = editor.app.document
    document.clips[0].overrides["speed"] = 1.1
    drawn = []
    real = QPainter.drawText
    monkeypatch.setattr(QPainter, "drawText", lambda self, *a: drawn.append(a[-1]) or real(self, *a))
    _gutter(editor)
    assert "1.10x" in drawn
    document.assign_character_to_range(TEXT.index("kitchen"), len(TEXT), document.characters[1].id)
    document.assign_character_to_range(TEXT.index("In the"), TEXT.index("kitchen"), document.characters[2].id)
    editor.rehighlight()
    drawn.clear()
    assert [start for _r, start, _e in _gutter(editor).inline_rects()] == [TEXT.index("kitchen")]
    assert drawn[-2:] == ["Bella", "Bob"]


def test_the_page_is_centered_in_a_wide_dock_and_fills_a_narrow_one(editor):
    editor.resize(PAGE_MAX_PX + 400, 500)
    assert editor._gutter.x() == 200
    assert editor.viewport().x() == 200 + GUTTER_WIDTH_PX
    editor.resize(600, 500)
    assert editor._gutter.x() == 0


def test_the_page_look_is_not_an_undo_step(qt_app):
    editor = qt_app.editor
    editor.load_text("one\ntwo")
    assert not editor.document().isUndoAvailable() and not editor.undo_coordinator.can_undo()
    assert editor.document().begin().blockFormat().bottomMargin() > 0
    cursor = editor.textCursor()
    cursor.movePosition(QTextCursor.MoveOperation.End)
    cursor.insertText("\nthree")
    assert editor.document().lastBlock().blockFormat().bottomMargin() > 0


def test_colors_off_leaves_the_names_and_the_stale_marks(editor):
    app = editor.app
    formats = editor.document().begin().layout().formats
    assert formats()[0].format.background().style() != Qt.BrushStyle.NoBrush
    app.transcript_dock.colors_btn.click()
    assert app.settings["transcript_colors"] is False and not app.transcript_colors_action.isChecked()
    assert formats()[0].format.background().style() == Qt.BrushStyle.NoBrush
    assert formats()[0].format.fontUnderline() or formats()[0].format.underlineStyle()
    assert len(_gutter(editor)._label_rects) == 1


def test_a_gutter_click_still_generates(editor, monkeypatch):
    asked = []
    monkeypatch.setattr(editor.app, "generate_clip", asked.append)
    rect, clip_id = _gutter(editor).button_rects()[0]
    pos = QPointF(rect.center())
    editor._gutter.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, pos, pos, Qt.MouseButton.LeftButton,
                                               Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    assert asked == [clip_id]
    assert "needs new audio" in editor._gutter.tooltip_at(rect.center())
