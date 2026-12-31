"""Highlighting and clicking in the transcript with real mouse events: a drag
keeps exactly what the pointer covered, and a click can move the timeline
(Options > Click moves timeline). The other selection tests set the cursor
in code, which never goes through a drag."""
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QTextCursor
from PySide6.QtWidgets import QApplication

from kokoro_gui.daw.models import Character, Segment

LINES = ("The door was open.", "Marta, are you there?", "In the kitchen.")
LEFT, NONE = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton


@pytest.fixture
def editor(qt_app):
    """Three lines, a character each, in a window big enough to click in."""
    document = qt_app.document
    document.characters.append(Character.from_preset_dict("Bob", {}))
    editor = qt_app.editor
    cursor = editor.textCursor()
    cursor.select(QTextCursor.SelectionType.Document)
    cursor.insertText("\n".join(LINES))
    start = 0
    for i, line in enumerate(LINES):
        document.assign_character_to_range(start, start + len(line), document.characters[i % 2].id)
        start += len(line) + 1
    qt_app.resize(1500, 950)
    qt_app.show()
    editor.rehighlight()
    qt_app.refresh_timeline()
    QApplication.processEvents()
    return editor


def _point(editor, offset, dx=0):
    cursor = QTextCursor(editor.document())
    cursor.setPosition(offset)
    rect = editor.cursorRect(cursor)
    return QPointF(rect.left() + dx, rect.center().y())


def _send(editor, kind, point, button, buttons, modifiers=Qt.KeyboardModifier.NoModifier):
    viewport = editor.viewport()
    QApplication.sendEvent(viewport, QMouseEvent(kind, point, QPointF(viewport.mapToGlobal(point.toPoint())),
                                                 button, buttons, modifiers))


def _drag(editor, start, *stops):
    """Presses at `start` and moves a character at a time through `stops`."""
    _send(editor, QEvent.Type.MouseButtonPress, _point(editor, start), LEFT, LEFT)
    at = start
    for stop in stops:
        while at != stop:
            at += 1 if stop > at else -1
            _send(editor, QEvent.Type.MouseMove, _point(editor, at), NONE, LEFT)
    _send(editor, QEvent.Type.MouseButtonRelease, _point(editor, at), LEFT, NONE)
    cursor = editor.textCursor()
    return cursor.selectionStart(), cursor.selectionEnd()


def _click(editor, offset, modifiers=Qt.KeyboardModifier.NoModifier):
    point = _point(editor, offset, dx=2)
    _send(editor, QEvent.Type.MouseButtonPress, point, LEFT, LEFT, modifiers)
    _send(editor, QEvent.Type.MouseButtonRelease, point, LEFT, NONE, modifiers)


A, B, C = 0, len(LINES[0]) + 1, len(LINES[0]) + len(LINES[1]) + 2
B_END, C_END = B + len(LINES[1]), C + len(LINES[2])


@pytest.mark.parametrize("stops", [
    (B + 3, B + 9), (B + 9, B + 3),            # inside one line, both ways
    (B + 12, C + 6),                           # across two characters
    (B_END, B_END - 6), (C_END, C_END - 8),    # from a line's end, leftward
    (B + 8, C + 4, B + 14),                    # into the next line and back
    (C + 9, B_END - 4, C + 3),                 # into the line above and back
    (C, B_END - 3, C + 6),                     # from a line's start, up and back
])
def test_a_drag_selects_what_the_pointer_covered(editor, stops):
    editor.app.selection.clear()
    assert _drag(editor, *stops) == (min(stops[0], stops[-1]), max(stops[0], stops[-1]))


def test_a_drag_still_tells_the_app_which_clips_it_covers(editor):
    clips = editor.app.document.clips
    _drag(editor, B + 12, C + 6)
    assert set(editor.app.selection.selected_clip_ids) == {clips[1].id, clips[2].id}
    _drag(editor, B_END, B_END - 6)
    assert editor.app.selection.selected_clip_ids == (clips[1].id,)


def test_a_clip_picked_elsewhere_still_highlights_its_text(editor):
    editor.app.selection.select_clip(editor.app.document.clips[1].id)
    cursor = editor.textCursor()
    assert (cursor.selectionStart(), cursor.selectionEnd()) == (B, B_END)


def test_the_header_follows_the_selection_once_after_many_focus_switches(editor, monkeypatch):
    dock = editor.app.transcript_dock
    for _ in range(3):
        dock.refresh_scope()
    seen = []
    monkeypatch.setattr(dock, "refresh_info_strip", lambda: seen.append(1))  # runs once per sync_header
    editor.app.selection.select_character(editor.app.document.characters[0].id)
    assert len(seen) == 1


# -- Options > Click moves timeline ------------------------------------------------


@pytest.fixture
def seeks(editor, monkeypatch):
    """The middle clip has word times; the seconds the transport is sent to."""
    app = editor.app
    clip = app.document.clips[1]
    words = [["Marta,", 0.0, 0.5], ["are", 0.6, 0.8], ["you", 0.9, 1.1], ["there?", 1.2, 2.0]]
    clip.segments = [Segment(text=LINES[1], audio_path="b.wav", duration=2.0, words=words)]
    app._rebuild_transport_schedule()
    out = []
    monkeypatch.setattr(app.transport, "seek", out.append)
    return out


def _start(app, index):
    return app.current_arrangement().by_clip_id()[app.document.clips[index].id].start_s


def test_a_click_leaves_the_timeline_alone_until_the_option_is_on(editor, seeks):
    _click(editor, B + 8)
    assert seeks == []
    editor.app.click_seeks_action.setChecked(True)
    assert editor.app.settings["transcript_click_seeks"] is True
    _click(editor, B + 8)  # "are"
    assert seeks == [pytest.approx(_start(editor.app, 1) + 0.6)]


def test_a_drag_never_moves_the_timeline(editor, seeks):
    editor.app.click_seeks_action.setChecked(True)
    _drag(editor, B + 3, B + 12)
    assert seeks == []


def test_ctrl_click_seeks_once_whether_or_not_the_option_is_on(editor, seeks):
    for on in (False, True):
        editor.app.click_seeks_action.setChecked(on)
        seeks.clear()
        _click(editor, B + 11, Qt.KeyboardModifier.ControlModifier)  # "you"
        assert seeks == [pytest.approx(_start(editor.app, 1) + 0.9)]


def test_the_end_of_a_line_and_a_gap_go_to_the_word_before(editor, seeks):
    app = editor.app
    assert app.seek_to_offset(B_END) and app.seek_to_offset(B + 6)
    assert seeks == [pytest.approx(_start(app, 1) + 1.2), pytest.approx(_start(app, 1))]


def test_a_clip_without_word_times_is_estimated_by_how_far_in_the_text_is(editor, seeks):
    app = editor.app
    placed = app.current_arrangement().by_clip_id()[app.document.clips[2].id]
    app.seek_to_offset(C + 5)
    assert seeks == [pytest.approx(placed.start_s + placed.duration_s * 5 / len(LINES[2]))]


def test_text_without_a_speaker_moves_nothing(editor, seeks):
    cursor = editor.textCursor()
    cursor.setPosition(0)
    cursor.insertText("Nobody.\n")
    assert editor.app.seek_to_offset(3) is False
    assert seeks == []
