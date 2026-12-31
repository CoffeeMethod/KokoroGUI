"""The Characters window (grill PG38): one window beside the transcript, a
list with clip counts and a search, edits that undo, handing clips over on
Remove, and trying voices on the character's own line."""
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QApplication

import playback
from kokoro_gui.daw.models import Character
from kokoro_gui.qt import characters_dialog


@pytest.fixture
def cast(qt_app):
    """Default speaks two clips, Bob one, Bella none."""
    document = qt_app.document
    document.characters += [Character.from_preset_dict("Bob", {"voice": "am_michael"}),
                            Character.from_preset_dict("Bella", {"voice": "bf_emma"})]
    qt_app.editor.textCursor().insertText("One two.\nThree four.\nFive six.")
    a, b, _c = document.characters
    document.assign_character_to_range(0, 8, a.id)
    document.assign_character_to_range(9, 20, b.id)
    document.assign_character_to_range(21, 30, a.id)
    qt_app.on_characters_changed()
    return document.characters


@pytest.fixture
def window(qt_app, cast):
    qt_app.open_characters_dialog()
    yield qt_app._characters_dialog
    if qt_app._characters_dialog is not None:
        qt_app._characters_dialog.accept()


def _row(window, name):
    return next(window.list.item(r) for r in range(window.list.count()) if window.list.item(r).text() == name)


# -- the window ---------------------------------------------------------------------


def test_it_opens_beside_the_transcript_on_the_character_in_use(qt_app, cast):
    qt_app.selection.select_clip(qt_app.document.clips[1].id)
    qt_app.open_characters_dialog()
    window = qt_app._characters_dialog
    assert window.isVisible() and not window.isModal()
    assert window._current is cast[1]
    qt_app.open_characters_dialog(cast[2].id)
    assert qt_app._characters_dialog is window and window._current is cast[2]
    window.accept()
    assert qt_app._characters_dialog is None
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qt_app.open_characters_dialog()
    assert qt_app._characters_dialog is not None
    qt_app._characters_dialog.accept()


def test_the_list_counts_clips_and_follows_the_transcript(qt_app, cast, window):
    counts = {window.list.item(r).text(): window.list.item(r).data(characters_dialog._COUNT_ROLE)
              for r in range(window.list.count())}
    assert counts == {"Default": 2, "Bob": 1, "Bella": 0}
    qt_app.editor.set_speaker(cast[2].id, (0, 8))
    assert _row(window, "Bella").data(characters_dialog._COUNT_ROLE) == 1
    assert _row(window, "Default").data(characters_dialog._COUNT_ROLE) == 1
    added = qt_app.add_character("Old man")
    assert _row(window, "Old man").data(characters_dialog._ID_ROLE) == added.id
    assert window._current is cast[0]  # the one being edited stays


def test_find_narrows_the_list_by_name_or_voice(window):
    window.search_edit.setText("bo")
    assert [window.list.item(r).text() for r in range(3) if not window.list.item(r).isHidden()] == ["Bob"]
    window.search_edit.setText("EMMA")
    assert [window.list.item(r).text() for r in range(3) if not window.list.item(r).isHidden()] == ["Bella"]
    window.select_character(window.app.document.characters[0].id)  # a hidden one: the search gives way
    assert window.search_edit.text() == "" and window._current.name == "Default"


def test_another_project_shows_its_own_characters(qt_app, cast, window):
    from kokoro_gui.daw.models import Document

    qt_app._switch_document(Document(characters=[Character(name="Someone else")]), None)
    assert [window.list.item(r).text() for r in range(window.list.count())] == ["Someone else"]
    assert window.name_edit.text() == "Someone else"


def test_the_repeat_of_a_name_or_a_blank_one(qt_app, cast):
    assert qt_app.add_character("Bob") is cast[1]
    assert qt_app.add_character().name == "Character"
    assert qt_app.add_character().name == "Character 2"


# -- edits undo ---------------------------------------------------------------------


def _type_name(window, name):
    for i in range(1, len(name) + 1):
        window.name_edit.setText(name[:i])
        window.name_edit.textEdited.emit(name[:i])


def test_typing_a_name_is_one_undo_step(qt_app, cast, window):
    window.select_character(cast[1].id)
    before = qt_app.document.undo_stack.undo_depth()
    _type_name(window, "Robert")
    assert cast[1].name == "Robert"  # live, before it is a step
    assert qt_app.document.undo_stack.undo_depth() == before
    window.flush_edits()
    assert qt_app.document.undo_stack.undo_depth() == before + 1
    qt_app.undo()
    assert cast[1].name == "Bob" == window.name_edit.text()
    assert qt_app.transcript_dock.character_combo.findText("Bob") >= 0
    qt_app.redo()
    assert cast[1].name == "Robert" == window.name_edit.text()


def test_ctrl_z_right_after_an_edit_takes_that_edit_back(qt_app, cast, window):
    window.select_character(cast[1].id)
    window.speed_spin.setValue(1.3)
    window.set_color("#123456")
    assert cast[1].preset_data["speed"] == 1.3
    qt_app.undo()
    assert "speed" not in cast[1].preset_data and cast[1].highlight_color != "#123456"
    assert window.speed_spin.value() == 1.0


def test_each_character_gets_its_own_step_and_closing_keeps_the_last(qt_app, cast, window):
    window.select_character(cast[1].id)
    window.volume_spin.setValue(0.5)
    window.select_character(cast[2].id)
    window.pitch_spin.setValue(3)
    window.accept()
    qt_app.undo()
    assert "pitch" not in cast[2].preset_data and cast[1].preset_data["volume"] == 0.5
    qt_app.undo()
    assert "volume" not in cast[1].preset_data


def test_undo_reaches_a_linked_characters_library_entry(qt_app, cast, window):
    window.select_character(cast[1].id)
    library_id = window.promote_current()
    window.voice_combo.setCurrentText("am_adam")
    window.flush_edits()
    assert qt_app.character_library.get(library_id).preset_data["voice"] == "am_adam"
    qt_app.undo()
    assert cast[1].preset_data["voice"] == "am_michael"
    assert qt_app.character_library.get(library_id).preset_data["voice"] == "am_michael"


def test_undo_after_an_engine_change_leaves_the_new_engines_voice(qt_app, cast, window):
    window.select_character(cast[1].id)
    _type_name(window, "Rob")
    window.voice_combo.setCurrentText("am_adam")
    assert window.set_engine("dummy")
    voice = cast[1].preset_data.get("voice")
    qt_app.undo()
    assert cast[1].name == "Bob" and cast[1].backend_id == "dummy"
    assert cast[1].preset_data.get("voice") == voice


# -- Remove ----------------------------------------------------------------------------


def test_removing_a_character_hands_its_clips_over_and_undoes(qt_app, cast, window):
    document = qt_app.document
    default, bob, _bella = cast
    clips = [c for c in document.clips if c.character_id == default.id]
    clips[0].note, clips[0].overrides["speed"] = "keep me", 1.1
    window.select_character(default.id)
    window.remove_current()
    assert not window.handover.isHidden() and "2 clips" in window.handover_label.text()
    assert default in document.characters
    window.handover_combo.setCurrentIndex(window.handover_combo.findData(bob.id))
    window.handover_btn.click()

    assert default not in document.characters and window._current is bob
    assert all(c.character_id == bob.id for c in document.clips)
    assert {c.track_id for c in document.clips} == {document.track_for_character(bob.id)}
    assert (clips[0].note, clips[0].overrides["speed"]) == ("keep me", 1.1)
    qt_app.undo()
    assert document.characters[0] is default
    assert [c.character_id for c in document.clips].count(default.id) == 2
    assert document.track_for_character(default.id) is not None
    assert _row(window, "Default").data(characters_dialog._COUNT_ROLE) == 2


def test_removing_a_character_without_clips_does_not_ask(qt_app, cast, window):
    window.select_character(cast[2].id)
    window.remove_current()
    assert window.handover.isHidden() and "Bella" not in [c.name for c in qt_app.document.characters]
    qt_app.undo()
    assert qt_app.document.characters[2].name == "Bella"


# -- the voice list ---------------------------------------------------------------------


def test_the_voice_is_picked_from_a_list_of_every_voice(qt_app, cast, window):
    combo = window.voice_combo
    assert not combo.isEditable()
    names = [combo.itemText(i) for i in range(combo.count())]
    line = names.index("")  # the separator
    assert "af_heart" in names[:line] and "bf_emma" in names[line:]  # another language is there too
    assert len(names) == len(set(names))
    window.select_character(cast[2].id)
    assert combo.currentText() == "bf_emma"
    combo.setCurrentIndex(combo.findText("bm_george"))
    assert cast[2].preset_data["voice"] == "bm_george"


def test_a_voice_the_engine_lacks_still_shows_and_none_shows_nothing(qt_app, cast, window):
    cast[1].preset_data["voice"] = "old_mix"
    window.select_character(cast[1].id)
    assert window.voice_combo.currentText() == "old_mix"
    del cast[2].preset_data["voice"]
    window.select_character(cast[2].id)
    assert window.voice_combo.currentIndex() == -1 and "voice" not in cast[2].preset_data
    assert window.voice_combo.findText("old_mix") < 0  # not carried over to the next character


def test_the_arrow_on_a_combo_box_loads(qapp):
    import os

    from PySide6.QtGui import QPixmap

    from kokoro_gui.qt import theme

    theme.apply(qapp, "dark")
    assert not QPixmap(os.path.join(theme.ASSETS_DIR, "chevron_down_dark.svg")).isNull()


# -- Try voices ------------------------------------------------------------------------


def test_try_voices_hears_one_on_the_characters_line_and_uses_it(qt_app, cast, window, monkeypatch):
    monkeypatch.setattr(playback, "play", lambda _path: None)
    monkeypatch.setattr(playback, "duration_s", lambda _path: 0.1)
    spoken = []
    monkeypatch.setattr(qt_app, "preview_text",
                        lambda text, character=None, lexicon=None: spoken.append(
                            (text, character.preset_data["voice"])) or True)
    window.select_character(cast[1].id)
    window.try_voices_btn.click()
    page = window.voice_page
    assert window.pages.currentWidget() is page and page.sample_edit.text() == "Three four."
    assert not page.use_buttons["am_michael"].isEnabled()

    page.hear_buttons["am_adam"].click()
    assert spoken == [("Three four.", "am_adam")] and cast[1].preset_data["voice"] == "am_michael"
    assert not page.hear_buttons["am_puck"].isEnabled()  # one at a time
    qt_app.previewFinished.emit(True, "x.wav")
    assert page.hear_buttons["am_puck"].isEnabled()

    page.use_buttons["am_adam"].click()
    assert cast[1].preset_data["voice"] == "am_adam" == window.voice_combo.currentText()
    assert not page.use_buttons["am_adam"].isEnabled()
    page.done_btn.click()
    assert window.pages.currentIndex() == 0
    qt_app.undo()
    assert cast[1].preset_data["voice"] == "am_michael"


def test_the_voice_filters_and_notes_read_the_names(qt_app, cast, window):
    window.open_voice_page()
    page = window.voice_page
    page.filters["m"].click()
    shown = [page.list.item(r).data(characters_dialog._ID_ROLE) for r in range(page.list.count())
             if not page.list.item(r).isHidden()]
    assert shown and all(name[1] == "m" for name in shown)
    voices = {v.id: v for v in qt_app.backend.get_voices("b")}
    assert characters_dialog.voice_note(qt_app.backend, voices["bf_emma"]) == "British English, female"


def test_speed_hides_for_an_engine_without_it(qt_app, cast, window, monkeypatch):
    backend = qt_app.backend_for_character(cast[1])
    schema = [f for f in backend.get_config_schema() if f.key != "speed"]
    monkeypatch.setattr(type(backend), "get_config_schema", classmethod(lambda cls: schema))
    window.select_character(cast[1].id)
    assert window.speed_spin.isHidden() and not window.pitch_spin.isHidden()


def test_the_preview_speaks_with_the_characters_volume_pitch_and_fx(qt_app, cast):
    cast[1].preset_data.update(volume=0.6, pitch=-2)
    seen = []
    backend = qt_app.backend_for_character(cast[1])
    real = backend.preview
    backend.preview = lambda *a, **k: seen.append(a[4]) or real(*a, **k)
    try:
        assert qt_app.preview_text("hello", character=cast[1])
    finally:
        del backend.preview
    assert (seen[0]["volume"], seen[0]["pitch"]) == (0.6, -2)


def test_the_window_paints_in_both_themes(qt_app, window):
    for name in ("light", "dark"):
        qt_app.set_theme(name)
        QApplication.processEvents()
        assert not window.grab().isNull()
    assert window.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
