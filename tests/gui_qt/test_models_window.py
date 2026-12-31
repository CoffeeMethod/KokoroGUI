"""Options > Models, the model pickers, and a cloned voice moving between
models (grill PG41). Two test-only cloning engines, so nothing loads or
downloads."""
import os

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

import playback
from kokoro_gui.core import model_prefs
from kokoro_gui.daw.models import Character
from kokoro_gui.engines import registry
from kokoro_gui.engines.voice_store import ReferenceStore
from kokoro_gui.qt import model_compare, models_window, reference_moves
from kokoro_gui.qt.model_picker import ModelCombo


@pytest.fixture
def clones(toneclone_plugin):
    """`toneclone`, which needs transcripts, and `othertone`, which doesn't."""
    from kokoro_gui.engine.runner import EngineRunner
    from tests.plugins import toneclone

    store = ReferenceStore("othertone", requires_transcript=False)

    class OtherModel(toneclone.ToneCloneModel):
        engine_id = "othertone"

        def resolve_voice_path(self, name, project_dir=None):
            return store.find_wav(name, project_dir) or os.path.basename(name or "")

        def cache_key_extra(self, config):
            return {}

    class OtherAdapter(toneclone.ToneCloneAdapter):
        id = "othertone"
        display_name = "OtherTone"
        voice_store = store

        def __init__(self, engine=None):
            super().__init__(engine if engine is not None else EngineRunner(OtherModel()))

    registry.register_engine("othertone", OtherAdapter, display_name="OtherTone")
    yield toneclone.STORE, store
    registry.unregister_engine("othertone")


@pytest.fixture
def pell(qt_app, clones, tmp_path):
    """Old Pell, cloned on toneclone, with a clip and a variant."""
    for name, level in (("pell", 0.1), ("pell loud", 0.3)):
        path = tmp_path / f"{name}.wav"
        sf.write(str(path), np.full(1600, level, dtype=np.float32), 16000)
        clones[0].save_reference(name, str(path), f"Words of {name}.")
    character = Character.from_preset_dict("Old Pell", {"voice": "pell"}, backend_id="toneclone")
    character.variants = {"loud": "pell loud"}
    qt_app.document.characters.append(character)
    qt_app.editor.textCursor().insertText("Mind the step.")
    qt_app.document.assign_character_to_range(0, 14, character.id)
    qt_app.on_characters_changed()
    return character


@pytest.fixture
def window(qt_app):
    qt_app.open_models_window()
    yield qt_app._models_window
    if qt_app._models_window is not None:
        qt_app._models_window.done(0)


@pytest.fixture
def played(monkeypatch):
    paths = []
    monkeypatch.setattr(playback, "play", paths.append)
    monkeypatch.setattr(playback, "stop", lambda: None)
    return paths


def _groups(window) -> dict:
    out, title = {}, None
    for row in range(window.list.count()):
        item = window.list.item(row)
        if item.data(models_window._ID_ROLE):
            out[title].append(item.data(models_window._ID_ROLE))
        else:
            title = item.text()
            out[title] = []
    return out


def _menu_ids(menu) -> list:
    return [a.data() for a in menu.actions() if a.data()]


def _more(menu):
    return next((a.menu() for a in menu.actions() if a.menu() is not None), None)


# -- the picker ------------------------------------------------------------------------


def test_the_picker_offers_favorites_then_more_and_never_the_hidden(qt_app, clones):
    combo = ModelCombo(qt_app)
    combo.fill(qt_app.engine_choices(), "kokoro")
    menu = combo.build_menu()
    assert _more(menu) is None  # no favorite yet: all of them, as before
    assert {"kokoro", "audio8", "toneclone"} <= set(_menu_ids(menu)) and "dummy" not in _menu_ids(menu)

    qt_app.set_model_state("toneclone", model_prefs.FAVORITE)
    qt_app.set_model_state("kokoro", model_prefs.FAVORITE)
    qt_app.set_model_state("othertone", model_prefs.HIDDEN)
    menu = combo.build_menu()
    assert _menu_ids(menu) == ["toneclone", "kokoro"]
    assert "audio8" in _menu_ids(_more(menu)) and "othertone" not in _menu_ids(_more(menu))
    assert combo.findData("othertone") >= 0  # still a choice, for a character that has it


def test_a_pick_fires_activated_and_the_wheel_and_keys_do_not_switch(qt_app, qtbot):
    combo = ModelCombo(qt_app)
    qtbot.addWidget(combo)
    combo.fill(qt_app.engine_choices(), "kokoro")
    picks = []
    combo.activated.connect(lambda _i: picks.append(combo.currentData()))
    next(a for a in combo.build_menu().actions() if a.data() == "audio8").trigger()
    assert picks == ["audio8"]
    qtbot.keyClick(combo, Qt.Key.Key_K)
    qtbot.keyClick(combo, Qt.Key.Key_PageDown)
    assert combo.currentData() == "audio8" and picks == ["audio8"]


def test_all_three_pickers_are_the_same_widget(qt_app):
    assert isinstance(qt_app.settings_dock.engine_combo, ModelCombo)
    qt_app.open_characters_dialog()
    assert isinstance(qt_app._characters_dialog.engine_combo, ModelCombo)
    qt_app._characters_dialog.accept()
    from kokoro_gui.qt.docks.voice_header import engine_header

    assert isinstance(engine_header(qt_app, "audio8")[1], ModelCombo)


def test_manage_models_opens_the_window_on_the_current_model(qt_app, qtbot):
    combo = ModelCombo(qt_app)
    combo.fill(qt_app.engine_choices(), "audio8")
    combo.build_menu().actions()[-1].trigger()
    qtbot.waitUntil(lambda: qt_app._models_window is not None)
    assert qt_app._models_window._current == "audio8"
    qt_app._models_window.done(0)
    assert qt_app._models_window is None


# -- the window ------------------------------------------------------------------------


def test_the_list_groups_and_a_star_moves_a_model(qt_app, window):
    assert _groups(window)["Hidden"] == ["dummy"] and "Favorites" not in _groups(window)
    window.delegate.starClicked.emit("pokka")
    window.select_model("audio8")
    window.favorite_btn.click()
    assert _groups(window)["Favorites"] == ["pokka", "audio8"]
    assert qt_app.settings["model_favorites"] == ["pokka", "audio8"]
    window.hide_btn.click()
    assert _groups(window)["Favorites"] == ["pokka"] and "audio8" in _groups(window)["Hidden"]
    assert window._current == "audio8" and window.hide_btn.text() == "Show in pickers"
    window.hide_btn.click()
    assert "audio8" in _groups(window)["More models"]


def test_find_narrows_by_name_or_kind(window):
    window.search_edit.setText("cloning")
    found = sum(_groups(window).values(), [])
    assert {"audio8", "luxtts", "pokka"} <= set(found) and "kokoro" not in found
    assert window.select_model("kokoro")  # a filtered one: the search gives way
    assert window.search_edit.text() == ""


def test_a_model_lists_its_characters_from_the_project_and_the_library(qt_app, pell, window):
    kept = Character.from_preset_dict("Inspector Vane", {"voice": "vane"}, backend_id="toneclone")
    qt_app.character_library.save(kept)
    window._seen = None
    window.sync()
    window.select_model("toneclone")
    rows = [(window.cast_list.item(r).text(), window.cast_list.item(r).data(models_window._SCOPE_ROLE),
             window.cast_list.item(r).data(models_window._COUNT_ROLE)) for r in range(window.cast_list.count())]
    assert rows == [("Old Pell", "This project", 1), ("Inspector Vane", "Library", 0)]
    window._open_character(window.cast_list.item(1))
    assert qt_app._characters_dialog is None
    window._open_character(window.cast_list.item(0))
    assert qt_app._characters_dialog._current is pell
    qt_app._characters_dialog.accept()
    window.select_model("othertone")
    assert window.cast_list.isHidden() and not window.empty_label.isHidden()


def test_a_model_that_is_not_installed_says_how_to_install_it(qt_app, window, monkeypatch):
    factory = registry.get_factory("pokka")
    registry.unregister_engine("pokka")
    registry.mark_unavailable("pokka", "Pokka (voice cloning)", "pokka-tts is missing")
    try:
        window._fill_list()
        window.select_model("pokka")
        assert not window.install_box.isHidden() and window.reason_label.text() == "pokka-tts is missing"
        assert "requirements-pokka.txt" in window.install_edit.toPlainText()
        assert window.compare.body.isHidden() and "Install this model" in window.compare.hint.text()
    finally:
        if factory is not None:
            registry.register_engine("pokka", factory, display_name=factory.display_name)


def test_an_unusual_link_from_a_plugin_is_not_shown(qt_app, clones, window, monkeypatch):
    from kokoro_gui.engines.catalog import ModelInfo

    for homepage in ("javascript:alert(1)", 'https://a"><img src=x>'):
        monkeypatch.setattr(registry.get_factory("toneclone"), "model_info",
                            ModelInfo(id="toneclone", name="T", homepage=homepage), raising=False)
        window._fill_list()
        window.select_model("kokoro")
        window.select_model("toneclone")
        assert window.link_label.text() == ""


def test_typing_does_not_rebuild_the_window(qt_app, pell, window, monkeypatch):
    calls = []
    monkeypatch.setattr(models_window, "speakers_by_engine", lambda app: calls.append(1) or {})
    qt_app.editor.textCursor().insertText("More words. ")
    qt_app.refresh_timeline()
    assert calls == []


# -- a cloned voice changes model ------------------------------------------------------------


def test_the_recording_and_the_variants_go_along(qt_app, clones, pell):
    assert qt_app.set_character_engine(pell, "othertone")
    assert (pell.backend_id, pell.preset_data["voice"], pell.variants) == ("othertone", "pell", {"loud": "pell loud"})
    assert clones[1].list_references() == ["pell", "pell loud"]
    assert clones[1].get_transcript("pell") == "Words of pell."
    assert clones[0].list_references() == ["pell", "pell loud"]


def test_another_voice_of_that_name_is_asked_about(qt_app, clones, pell, tmp_path, monkeypatch):
    sf.write(str(tmp_path / "x.wav"), np.zeros(800, dtype=np.float32), 16000)
    clones[1].save_reference("pell", str(tmp_path / "x.wav"), "")
    answers = [None, reference_moves.KEEP_BOTH]
    monkeypatch.setattr(reference_moves, "ask_clash", lambda *a: answers.pop(0))
    assert qt_app.set_character_engine(pell, "othertone") is False  # Cancel
    assert pell.backend_id == "toneclone" and clones[1].list_references() == ["pell"]
    assert qt_app.set_character_engine(pell, "othertone")
    assert pell.preset_data["voice"] == "pell (2)" and pell.variants == {"loud": "pell loud"}
    assert clones[1].list_references() == ["pell", "pell (2)", "pell loud"]


def test_a_transcript_the_new_model_needs_is_asked_for(qt_app, clones, pell, monkeypatch):
    pell.variants = {}
    assert qt_app.set_character_engine(pell, "othertone")
    clones[1].save_reference("pell", clones[1].find_wav("pell"), "")
    clones[0].delete_reference("pell")
    answers = ["", "Typed words."]
    monkeypatch.setattr(reference_moves.TranscriptDialog, "ask", classmethod(lambda cls, *a: answers.pop(0)))
    assert qt_app.set_character_engine(pell, "toneclone") is False
    assert pell.backend_id == "othertone" and "pell" not in clones[0].list_references()
    assert qt_app.set_character_engine(pell, "toneclone")
    assert clones[0].get_transcript("pell") == "Typed words."


def test_a_model_that_cannot_clone_is_confirmed(qt_app, pell, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.No))
    assert qt_app.set_character_engine(pell, "dummy") is False
    assert pell.backend_id == "toneclone"
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    assert qt_app.set_character_engine(pell, "dummy") and pell.preset_data["voice"] == "dummy"


def test_the_transcript_dialog_fills_in_from_the_recording(qt_app, qtbot, clones, pell, monkeypatch):
    from kokoro_gui.core import references
    from kokoro_gui.engine import asr

    monkeypatch.setattr(asr, "transcribe_wav", lambda *a, **k: "Mind the step.")
    move = references.plan_move("pell", clones[0], clones[1])
    dialog = reference_moves.TranscriptDialog(qt_app, move, "OtherTone")
    qtbot.addWidget(dialog)
    ok = dialog.buttons.button(dialog.buttons.StandardButton.Ok)
    assert not ok.isEnabled()
    assert dialog.transcribe()
    qtbot.waitUntil(lambda: dialog.text() == "Mind the step.")
    assert ok.isEnabled() and dialog.transcribe_btn.isEnabled()


# -- compare ---------------------------------------------------------------------------------


def _panel(window, engine_id="othertone", against="toneclone"):
    window.select_model(engine_id)
    panel = window.compare
    panel.other_combo.setCurrentIndex(panel.other_combo.findData(against))
    panel._refresh_rows()
    return panel


def test_the_line_starts_as_the_characters_own_and_can_be_typed(qt_app, pell, window, qtbot):
    panel = _panel(window)
    assert panel.character_combo.currentText() == "Old Pell"
    assert panel.line_edit.text() == "Mind the step." and not panel.reset_btn.isEnabled()
    panel.line_edit.clear()
    qtbot.keyClicks(panel.line_edit, "One two three four")
    window.select_model("toneclone")  # another model keeps the sentence
    assert panel.line_edit.text() == "One two three four"
    panel.reset_btn.click()
    assert panel.line_edit.text() == "Mind the step."


def test_both_models_speak_the_typed_line_and_nothing_is_kept(qt_app, clones, pell, window, qtbot, played):
    panel = _panel(window)
    panel.line_edit.clear()
    qtbot.keyClicks(panel.line_edit, "One two three four five")
    before = qt_app.document.clips[0].segments
    for engine_id in ("othertone", "toneclone"):
        assert panel.play(engine_id)
        qtbot.waitUntil(lambda: panel._playing == engine_id, timeout=10000)
        data, rate = sf.read(played[-1])
        assert rate == 16000 and len(data) == int(16000 * 0.02 * 5)  # the plugin's 20 ms a word
    assert panel.rows[1].play_btn.text() == "Stop"
    assert clones[1].list_references() == []
    assert pell.backend_id == "toneclone" and qt_app.document.clips[0].segments == before
    # Again: the same file, until the line changes.
    assert panel.play("othertone") and played[-1] == played[0] and len(played) == 3
    qtbot.keyClicks(panel.line_edit, " six")
    assert panel.rows[0].view._heights is None
    scratch = panel._scratch
    assert os.path.isdir(scratch)
    window.done(0)
    assert not os.path.exists(scratch)


def test_an_empty_line_has_nothing_to_play(pell, window, qtbot):
    panel = _panel(window)
    panel.line_edit.selectAll()
    qtbot.keyClick(panel.line_edit, Qt.Key.Key_Delete)
    assert not any(row.play_btn.isEnabled() for row in panel.rows)
    assert panel.play("othertone") is False


def test_a_failed_take_says_so_and_can_be_tried_again(qt_app, pell, window, qtbot, played, monkeypatch):
    from tests.plugins.toneclone import ToneCloneModel

    real = ToneCloneModel.synthesize
    monkeypatch.setattr(ToneCloneModel, "synthesize", lambda *a, **k: 1 / 0)
    panel = _panel(window)
    assert panel.play("othertone")
    qtbot.waitUntil(lambda: panel._job is None, timeout=10000)
    assert played == [] and panel.status_label.text() == "Preview failed."
    monkeypatch.setattr(ToneCloneModel, "synthesize", real)
    assert panel.play("othertone")
    qtbot.waitUntil(lambda: len(played) == 1, timeout=10000)


def test_a_model_that_cannot_load_says_so(qt_app, pell, window, qtbot, monkeypatch):
    panel = _panel(window)
    monkeypatch.setattr(qt_app, "load_state", lambda backend: "failed")
    assert panel.play("othertone")
    assert panel._job is None and "couldn't load" in panel.status_label.text()


def test_compare_waits_for_a_running_job(qt_app, pell, window, monkeypatch):
    panel = _panel(window)
    monkeypatch.setattr(qt_app, "is_busy", lambda: True)
    assert panel.play("othertone") is False and "current job" in panel.status_label.text()


def test_use_gives_the_character_the_model_with_its_recording(qt_app, clones, pell, window, monkeypatch):
    panel = _panel(window)
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda _p, _t, text, *a: asked.append(text) or QMessageBox.StandardButton.No))
    assert panel.rows[1].use_btn.text() == "In use" and not panel.rows[1].use_btn.isEnabled()
    assert panel.rows[0].use_btn.text() == "Use for Old Pell"
    panel.rows[0].use_btn.click()
    assert "1 clip has to be generated again." in asked[0] and pell.backend_id == "toneclone"
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
    panel.rows[0].use_btn.click()
    assert pell.backend_id == "othertone" and clones[1].list_references() == ["pell", "pell loud"]
    assert panel.rows[0].use_btn.text() == "In use"
    assert window.cast_list.item(0).text() == "Old Pell"  # listed under its new model


def test_the_panel_explains_when_there_is_nothing_to_compare(qt_app, clones, window):
    window.select_model("kokoro")
    assert window.compare.isHidden()
    window.select_model("toneclone")
    assert window.compare.body.isHidden() and "No character" in window.compare.hint.text()


def test_the_bar_view_reads_a_take(qtbot, tmp_path):
    view = model_compare.TakeView()
    qtbot.addWidget(view)
    path = tmp_path / "a.wav"
    sf.write(str(path), np.linspace(-0.5, 0.5, 4000, dtype=np.float32), 16000)
    view.show_take(str(path))
    assert view._heights.max() == pytest.approx(1.0) and len(view._heights) == model_compare.BARS
    view.show_take(str(tmp_path / "missing.wav"))
    assert view._heights is None
