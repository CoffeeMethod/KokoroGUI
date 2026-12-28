"""Enter in a dialog presses its default button, and Qt makes the first
QPushButton the default unless told otherwise. These dialogs have no button
Enter should press."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPushButton

from kokoro_gui.qt.attribution_dialog import AttributionDialog
from kokoro_gui.qt.characters_dialog import CharactersDialog
from kokoro_gui.qt.guide_take import GuideTakePanel


def _press_enter(qtbot, dialog, widget):
    clicked = []
    for button in dialog.findChildren(QPushButton):
        button.clicked.connect(lambda _checked=False, b=button: clicked.append(b.text()))
    dialog.show()
    widget.setFocus()
    qtbot.keyClick(widget, Qt.Key.Key_Return)
    return clicked


@pytest.mark.parametrize("target", ["dialog", "list", "name_edit", "color_edit", "voice_combo"])
def test_enter_in_the_characters_dialog_does_nothing(qt_app, qtbot, target):
    dialog = CharactersDialog(qt_app)
    dialog.add_character()
    before = [c.id for c in qt_app.document.characters]
    widget = dialog if target == "dialog" else getattr(dialog, target)

    assert _press_enter(qtbot, dialog, widget) == []
    assert [c.id for c in qt_app.document.characters] == before
    assert dialog.isVisible()


def test_enter_in_the_guide_take_panel_does_not_record(qt_app, qtbot, monkeypatch):
    monkeypatch.setattr(GuideTakePanel, "record", lambda self: pytest.fail("recording started"))
    panel = GuideTakePanel(qt_app, "no-such-clip")
    assert _press_enter(qtbot, panel, panel.preroll_spin) == []


def test_enter_in_the_attribution_review_does_not_cancel_it(qt_app, qtbot):
    qt_app.document.text = '"Hello," said Bob.'
    dialog = AttributionDialog(qt_app, qt_app.document, qt_app.editor)
    assert _press_enter(qtbot, dialog, dialog.only_uncertain) == []
    assert dialog.isVisible()
