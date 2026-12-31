"""Tests for the reshaped shell (Claude/PLAN_ui_shell_redesign.md section
1): menu bar, 2x2 dock grid, Transport dock, workspaces, theme, Options."""
import pytest
from PySide6.QtCore import Qt

from kokoro_gui.engines import audio8_tts
from kokoro_gui.qt import theme
from kokoro_gui.qt.workspace import ADVANCED, SIMPLE


def _menu_titles(app):
    return [a.text().replace("&", "") for a in app.menuBar().actions()]


def _action_texts(menu):
    return [a.text().replace("&", "") for a in menu.actions() if not a.isSeparator()]


def test_menu_bar_has_the_five_menus(qt_app):
    assert _menu_titles(qt_app) == ["File", "Edit", "Options", "Workspace", "Help"]


def test_file_menu_actions(qt_app):
    texts = _action_texts(qt_app.file_menu)
    assert texts == ["New", "New Subproject", "Add Subproject...", "New from Template...", "Open...", "Recent", "Welcome...", "Save", "Save As...",
                     "Save as Template...", "Show in Folder", "Import Text...",
                     "Import Subtitles...", "Import Audio...", "Import Source Track...", "Load Video...", "Add Credits...",
                     "Export...",
                     "Measure Loudness...", "Quit"]
    assert qt_app.import_audio_action.isEnabled() is True
    assert "music bed" in qt_app.import_audio_action.toolTip()


def test_edit_menu_actions(qt_app):
    assert _action_texts(qt_app.edit_menu) == ["Undo", "Redo", "Cut", "Copy", "Paste", "Find...", "Find and Replace...",
                                                  "Find Next", "Find Previous", "Split Clip at Playhead",
                                                  "Join with Next Clip", "Remove Filler Words...", "Attribute Dialogue...",
                                                  "Characters..."]


def test_options_menu_holds_settings_device_theme_and_toggles(qt_app):
    # No Engine menu: each character picks its engine (grill V3).
    texts = _action_texts(qt_app.options_menu)
    assert texts[:3] == ["Settings...", "Models...", "Device"]
    assert "Copy carries character/FX" in texts
    assert "Paste splits character/FX" in texts
    assert any(t.startswith("JIT streaming") for t in texts)
    assert set(qt_app.device_actions) == {"auto", "cpu", "cuda"}
    assert set(qt_app.theme_actions) == {"light", "dark"}


def test_no_toolbar_and_hidden_central_widget(qt_app):
    from PySide6.QtWidgets import QToolBar

    assert qt_app.findChildren(QToolBar) == []
    central = qt_app.centralWidget()
    assert central.isHidden()
    # Not fixed to 0x0: a fixed central widget caps the height of the row it
    # sits in, and the timeline could never be dragged taller.
    assert central.maximumHeight() > 0


def test_timeline_row_can_be_made_taller(qt_app, qtbot):
    qt_app.resize(1600, 1000)
    qt_app.show()
    qtbot.waitExposed(qt_app)
    qtbot.wait(50)  # let the first-show default-proportions pass run
    before = qt_app.timeline_dock.height()
    qt_app.resizeDocks([qt_app.transcript_dock, qt_app.timeline_dock], [300, 650], Qt.Orientation.Vertical)
    qtbot.wait(20)
    assert qt_app.timeline_dock.height() > before + 100


# A tab group takes the largest minimum of its tabs, hidden ones included,
# so one tall dock sets how short its whole column can get and with it how
# tall the timeline can be dragged. 200 px leaves the timeline most of a
# 1000 px window under any arrangement of the top row.
MAX_DOCK_MIN_HEIGHT_PX = 200


def _tall_docks(app):
    return {d.objectName(): d.minimumSizeHint().height() for d in app._all_docks()
            if d.minimumSizeHint().height() > MAX_DOCK_MIN_HEIGHT_PX}


def test_no_dock_needs_more_height_than_the_timeline_can_spare(qt_app, monkeypatch):
    assert qt_app.mixing_dock is not None
    assert _tall_docks(qt_app) == {}

    monkeypatch.setattr(audio8_tts, "_get_model", lambda: (object(), object()))
    assert qt_app.set_character_engine(qt_app.document.characters[0], "audio8")
    assert qt_app.voice_clone_dock is not None
    assert _tall_docks(qt_app) == {}


def test_timeline_can_take_most_of_the_window(qt_app, qtbot):
    qt_app.resize(1600, 1000)
    qt_app.show()
    qtbot.waitExposed(qt_app)
    qtbot.wait(50)
    for _ in range(3):
        qt_app.resizeDocks([qt_app.transcript_dock, qt_app.timeline_dock], [100, 900], Qt.Orientation.Vertical)
        qt_app.resizeDocks([qt_app.settings_dock, qt_app.timeline_dock], [100, 900], Qt.Orientation.Vertical)
        qtbot.wait(20)
    assert qt_app.timeline_dock.height() >= 600


def test_all_panels_are_docks_in_the_grid(qt_app):
    top, bottom = Qt.DockWidgetArea.TopDockWidgetArea, Qt.DockWidgetArea.LeftDockWidgetArea
    for dock in (qt_app.transcript_dock, qt_app.settings_dock, qt_app.fx_dock, qt_app.lexicon_dock):
        assert not dock.isFloating()
        assert qt_app.dockWidgetArea(dock) == top
    for dock in (qt_app.timeline_dock, qt_app.transport_dock):
        assert not dock.isFloating()
        assert qt_app.dockWidgetArea(dock) == bottom
    tabbed = qt_app.tabifiedDockWidgets(qt_app.settings_dock)
    assert qt_app.fx_dock in tabbed and qt_app.lexicon_dock in tabbed
    assert qt_app.outline_dock in tabbed and qt_app.outline_dock.windowTitle() == "Outline"
    assert qt_app.proof_dock in tabbed and qt_app.proof_dock.windowTitle() == "Proof"
    assert qt_app.proof_dock.objectName() == "dock_proof"
    assert qt_app.queue_dock in tabbed and qt_app.queue_dock.windowTitle() == "Queue"
    assert qt_app.queue_dock.objectName() == "dock_queue"
    assert qt_app.mixing_dock in tabbed  # Kokoro -> Mixing behind the "Voices" tab
    assert qt_app.mixing_dock.windowTitle() == "Voices"
    assert qt_app.mixing_dock.objectName() == "dock_voices"


def test_a_saved_layout_that_predates_the_outline_dock_still_shows_it(qt_app, qtbot):
    from kokoro_gui.qt import settings as qt_settings

    qt_app.show()
    qtbot.waitExposed(qt_app)
    qt_app.removeDockWidget(qt_app.outline_dock)  # a layout saved before the dock existed
    old_state = qt_app.saveState()
    qt_app.arrange_docks_default()
    qt_app.settings["workspaces"] = {ADVANCED: {"state": qt_settings.encode_bytes(old_state),
                                                "geometry": qt_settings.encode_bytes(qt_app.saveGeometry())}}

    qt_app.workspaces.activate(ADVANCED, save_outgoing=False)

    dock = qt_app.outline_dock
    assert dock.isVisible() and not dock.isFloating()
    assert dock in qt_app.tabifiedDockWidgets(qt_app.settings_dock)


def test_a_saved_layout_that_predates_the_queue_dock_still_shows_it(qt_app, qtbot):
    from kokoro_gui.qt import settings as qt_settings

    qt_app.show()
    qtbot.waitExposed(qt_app)
    qt_app.removeDockWidget(qt_app.queue_dock)  # a layout saved before the dock existed
    old_state = qt_app.saveState()
    qt_app.arrange_docks_default()
    qt_app.settings["workspaces"] = {ADVANCED: {"state": qt_settings.encode_bytes(old_state),
                                                "geometry": qt_settings.encode_bytes(qt_app.saveGeometry())}}

    qt_app.workspaces.activate(ADVANCED, save_outgoing=False)

    dock = qt_app.queue_dock
    assert not dock.isFloating()
    assert dock in qt_app.tabifiedDockWidgets(qt_app.settings_dock)


def test_voices_tab_keeps_its_title_across_engines(qt_app):
    character = qt_app.document.characters[0]
    assert qt_app.set_character_engine(character, "dummy")
    # Dummy has no voice editor: the tab stays on the last one (grill EN3),
    # so its Engine combo stays reachable.
    assert qt_app.voices_engine_id == "kokoro" and qt_app.mixing_dock is not None
    qt_app.set_voices_engine("audio8")
    assert qt_app.mixing_dock is None
    assert qt_app.voice_clone_dock.windowTitle() == "Voices"
    assert qt_app.set_character_engine(character, "kokoro")
    assert qt_app.mixing_dock.windowTitle() == "Voices"
    assert qt_app.mixing_dock in qt_app.tabifiedDockWidgets(qt_app.settings_dock)


def test_a_saved_voices_layout_restores_whichever_editor_is_shown(qt_app):
    qt_app.save_settings()  # captures the layout with the Mixing editor in it
    qt_app.set_voices_engine("audio8")

    qt_app.activate_workspace(ADVANCED)

    dock = qt_app.voice_clone_dock
    assert dock.objectName() == "dock_voices"
    assert not dock.isFloating()
    assert dock in qt_app.tabifiedDockWidgets(qt_app.settings_dock)


# -- transport dock -----------------------------------------------------------


def test_transport_dock_carries_generate_menu_and_status(qt_app):
    dock = qt_app.transport_dock
    assert [a.text() for a in dock.generate_menu.actions() if not a.isSeparator()] == [
        "Generate stale clips", "Generate stale clips in selection", "Auto-split then generate",
        "Split by paragraph",
    ]
    dock.set_status("Hello", "error")
    assert dock.status_text() == "Hello"
    assert dock.progress_bar.property("kind") == "error"
    dock.set_progress(42, "clip 3/5", elapsed=61, eta="00:10")
    assert dock.progress_bar.value() == 42
    assert "clip 3/5" in dock.progress_bar.format()
    assert "01:01" in dock.progress_bar.format()


def test_busy_state_disables_generate_and_enables_cancel(qt_app):
    qt_app.set_ui_state(True)
    assert qt_app.is_busy()
    assert not qt_app.transport_dock.generate_btn.isEnabled()
    assert qt_app.transport_dock.cancel_btn.isEnabled()
    qt_app.set_ui_state(False)
    assert not qt_app.is_busy()
    assert qt_app.transport_dock.generate_btn.isEnabled()


def test_split_by_paragraph_action_writes_the_setting(qt_app):
    qt_app.transport_dock.split_paragraph_action.setChecked(True)
    assert qt_app.settings["auto_split_by_paragraph"] is True
    qt_app.transport_dock.split_paragraph_action.setChecked(False)
    assert qt_app.settings["auto_split_by_paragraph"] is False


# -- workspaces ----------------------------------------------------------------


def test_default_workspace_is_advanced_with_timeline_visible(qt_app):
    assert qt_app.workspaces.active == ADVANCED
    assert qt_app.workspace_actions[ADVANCED].isChecked()
    assert not qt_app.timeline_dock.isHidden()


def test_simple_workspace_hides_the_timeline_only(qt_app):
    qt_app.activate_workspace(SIMPLE)
    assert qt_app.timeline_dock.isHidden()
    assert not qt_app.transport_dock.isHidden()
    assert not qt_app.transcript_dock.isHidden()
    assert qt_app.settings["active_workspace"] == SIMPLE
    assert qt_app.workspace_actions[SIMPLE].isChecked()

    qt_app.activate_workspace(ADVANCED)
    assert not qt_app.timeline_dock.isHidden()


def test_workspace_edits_are_captured_per_workspace_and_reset_forgets_them(qt_app):
    qt_app.timeline_dock.hide()  # a "drag edit" in Advanced
    qt_app.save_settings()
    assert qt_app.settings["workspaces"][ADVANCED]["state"]

    qt_app.activate_workspace(SIMPLE)
    qt_app.activate_workspace(ADVANCED)
    assert qt_app.timeline_dock.isHidden()  # the saved edit came back

    qt_app.reset_workspace()
    assert not qt_app.timeline_dock.isHidden()
    assert ADVANCED not in qt_app.settings["workspaces"] or qt_app.settings["workspaces"][ADVANCED]["state"]


def test_legacy_dock_state_keys_migrate_into_advanced(qt_app):
    from kokoro_gui.qt.workspace import WorkspaceManager

    settings = {"dock_state": "AAAA", "geometry": "BBBB"}
    WorkspaceManager(qt_app, settings)
    assert "dock_state" not in settings and "geometry" not in settings
    assert settings["workspaces"][ADVANCED] == {"state": "AAAA", "geometry": "BBBB"}
    assert settings["active_workspace"] == ADVANCED


def _bad_blobs(qt_app):
    """Blobs `saveState()` could never have written, plus two that start
    right but fall outside the size bounds."""
    import base64
    import os

    def _b64(raw):
        return base64.b64encode(raw).decode("ascii")

    good = bytes(qt_app.saveState())
    return {
        "random": _b64(os.urandom(64)),
        "short": _b64(bytes(1) * 3),
        "right prefix, too short": _b64(good[:4] + bytes(1) * 2),
        "right prefix, over 1 MB": _b64(good[:4] + bytes(1) * (1024 * 1024)),
    }


def test_a_state_blob_that_saveState_could_not_have_written_falls_back_to_the_default(qt_app, monkeypatch):
    from unittest.mock import MagicMock

    for label, blob in _bad_blobs(qt_app).items():
        qt_app.settings["workspaces"] = {ADVANCED: {"state": blob, "geometry": blob}}
        restore_state, restore_geometry = MagicMock(), MagicMock()
        monkeypatch.setattr(qt_app, "restoreState", restore_state)
        monkeypatch.setattr(qt_app, "restoreGeometry", restore_geometry)
        qt_app.timeline_dock.hide()
        qt_app.workspaces.restore_on_launch()
        assert not restore_state.called, label
        assert not restore_geometry.called, label
        assert not qt_app.timeline_dock.isHidden(), label  # the default layout


def test_a_blob_from_saveState_and_saveGeometry_still_restores(qt_app, monkeypatch):
    from unittest.mock import MagicMock

    from kokoro_gui.qt import settings as qt_settings

    qt_app.settings["workspaces"] = {ADVANCED: {"state": qt_settings.encode_bytes(qt_app.saveState()),
                                                "geometry": qt_settings.encode_bytes(qt_app.saveGeometry())}}
    restore_state = MagicMock(return_value=True)
    restore_geometry = MagicMock()
    monkeypatch.setattr(qt_app, "restoreState", restore_state)
    monkeypatch.setattr(qt_app, "restoreGeometry", restore_geometry)
    qt_app.workspaces.restore_on_launch()
    assert restore_state.called and restore_geometry.called


# -- theme --------------------------------------------------------------------------


def test_theme_switch_updates_palette_setting_and_signals(qt_app):
    fired = []
    qt_app.themeChanged.connect(lambda: fired.append(True))

    qt_app.set_theme("dark")

    assert qt_app.settings["theme"] == "dark"
    assert theme.current() is theme.DARK
    assert qt_app.theme_actions["dark"].isChecked()
    assert fired == [True]
    qt_app.set_theme("light")
    assert theme.current() is theme.LIGHT


def test_theme_tokens_are_complete_in_both_palettes():
    from dataclasses import fields

    for pal in (theme.LIGHT, theme.DARK):
        for f in fields(theme.Palette):
            value = getattr(pal, f.name)
            assert value, f"{pal.name}.{f.name} is empty"


# -- options ---------------------------------------------------------------------------


def test_device_action_writes_setting_and_reinitializes(qt_app):
    qt_app.engine.init_pipeline_async.reset_mock()
    qt_app.set_device("cpu")
    assert qt_app.settings["device"] == "cpu"
    assert qt_app.device_actions["cpu"].isChecked()
    qt_app.engine.init_pipeline_async.assert_called_with("a", device="cpu")


def test_copy_carries_toggle_controls_the_character_mime_type(qt_app):
    from PySide6.QtGui import QTextCursor

    editor = qt_app.editor
    cursor = editor.textCursor()
    cursor.insertText("hello world")
    alice = qt_app.document.characters[0]
    qt_app.document.assign_character_to_range(0, 5, alice.id)
    cursor = editor.textCursor()
    cursor.setPosition(0)
    cursor.setPosition(5, QTextCursor.MoveMode.KeepAnchor)
    editor.setTextCursor(cursor)

    assert editor.createMimeDataFromSelection().hasFormat(editor.CHARACTER_ID_MIME_TYPE)
    qt_app.copy_carries_action.setChecked(False)
    assert qt_app.settings["character_fx_copy"] is False
    assert not editor.createMimeDataFromSelection().hasFormat(editor.CHARACTER_ID_MIME_TYPE)


def test_space_shortcuts_toggle_the_transport(qt_app):
    toggles = []
    qt_app.transport.toggle = lambda: toggles.append(True)
    qt_app.space_shortcut.activated.disconnect()
    qt_app.ctrl_space_shortcut.activated.disconnect()
    qt_app.space_shortcut.activated.connect(qt_app.transport.toggle)
    qt_app.ctrl_space_shortcut.activated.connect(qt_app.transport.toggle)
    qt_app.space_shortcut.activated.emit()
    qt_app.ctrl_space_shortcut.activated.emit()
    assert toggles == [True, True]
    assert qt_app.space_shortcut.key().toString() == "Space"
    assert qt_app.ctrl_space_shortcut.key().toString() == "Ctrl+Space"


def test_window_title_names_the_project_and_marks_pending_saves(qt_app):
    assert qt_app.windowTitle() == "Untitled - KokoroGUI"
    qt_app.schedule_save()
    assert qt_app.windowTitle() == "Untitled* - KokoroGUI"
    qt_app.save_settings()  # nothing changed: the digest matches, so no star
    assert qt_app.windowTitle() == "Untitled - KokoroGUI"
    qt_app.document.text = "an edit"
    qt_app.save_settings()
    assert qt_app.windowTitle() == "Untitled* - KokoroGUI"


# -- level meter (plan 12) ----------------------------------------------------


def test_the_transport_signal_feeds_the_meter_and_repaints_it(qt_app):
    from PySide6.QtWidgets import QApplication

    qt_app.show()
    qt_app.transport_dock.show()
    meter = qt_app.transport_dock.level_meter
    QApplication.processEvents()
    meter.repaint()
    painted = meter.paint_count
    assert painted > 0 and meter.isVisible()

    qt_app.transport.levelsChanged.emit(0.5, 1.0, 0.25, 0.0)
    QApplication.processEvents()

    assert meter.paint_count > painted
    assert meter.peak_db[0] == pytest.approx(-6.02, abs=0.01) and meter.peak_db[1] == 0.0
    assert meter.rms_db[0] == pytest.approx(-12.04, abs=0.01) and meter.rms_db[1] == -60.0


def test_the_meter_holds_the_peak_for_a_second_and_a_half_then_drops(qt_app):
    from kokoro_gui.qt.docks.transport_dock import LevelMeter

    now = [100.0]
    meter = LevelMeter(clock=lambda: now[0])
    meter.set_levels(1.0, 1.0, 0.5, 0.5)
    now[0] += 1.0
    meter.set_levels(0.1, 0.1, 0.05, 0.05)
    assert meter.hold_db[0] == 0.0 and meter.peak_db[0] == pytest.approx(-20.0)
    now[0] += 1.0  # 2.0 s after the peak
    meter.set_levels(0.1, 0.1, 0.05, 0.05)
    assert meter.hold_db[0] == pytest.approx(-20.0)


def test_the_meter_is_empty_when_playback_stops(qt_app):
    meter = qt_app.transport_dock.level_meter
    qt_app.transport.levelsChanged.emit(0.5, 0.5, 0.25, 0.25)
    qt_app.transport_dock.set_playing(False)
    assert meter.peak_db == [-60.0, -60.0] and meter.hold_db == [-60.0, -60.0] and meter.rms_db == [-60.0, -60.0]


def test_the_meter_colors_come_from_both_themes():
    for pal in (theme.LIGHT, theme.DARK):
        assert len({pal.meter_ok, pal.meter_warn, pal.meter_clip}) == 3
