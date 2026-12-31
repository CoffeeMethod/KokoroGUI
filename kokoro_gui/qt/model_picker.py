"""The model picker: a combo box that opens a short menu instead of a list of
every model.

`ModelCombo` holds every choice it is given (`findData`, `currentData` and
`setCurrentIndex` work as on any combo, so a character on a hidden model still
shows it). Its menu has the favorites, the others under More, and Manage
models, which opens Options > Models. It reads the settings each time it
opens, so starring a model needs no refresh. `activated` fires on a pick, as
with the plain combo.

The keys and the wheel don't step through the choices, since that would land
on a hidden model and switch a character to it; the arrows and Space open the
menu.
"""
from __future__ import annotations

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtWidgets import QComboBox, QMenu

from kokoro_gui.core import model_prefs
from kokoro_gui.i18n import tr


class ModelCombo(QComboBox):
    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.app = app
        self._menu: QMenu | None = None

    def fill(self, choices, current=None) -> None:
        """`[(label, engine id), ...]` (`app.engine_choices()`), on `current`."""
        self.clear()
        for label, engine_id in choices:
            self.addItem(label, engine_id)
        if current is not None:
            self.setCurrentIndex(max(0, self.findData(current)))

    def build_menu(self) -> QMenu:
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        current = self.currentData()
        first, more = model_prefs.picker_groups(
            self.app.settings, [self.itemData(i) for i in range(self.count())], current)
        self._add(menu, first, current)
        if more:
            menu.addSeparator()
            submenu = menu.addMenu(tr("More models"))
            submenu.setToolTipsVisible(True)
            self._add(submenu, more, current)
        menu.addSeparator()
        manage = menu.addAction(tr("Manage models..."))
        manage.setToolTip(tr("Pick your favorites, hide models and compare voices."))
        manage.triggered.connect(lambda _checked=False: QTimer.singleShot(
            0, lambda: self.app.open_models_window(current)))
        return menu

    def _add(self, menu: QMenu, engine_ids, current) -> None:
        for engine_id in engine_ids:
            index = self.findData(engine_id)
            # A doubled & is a plain one in a menu.
            action = menu.addAction(self.itemText(index).replace("&", "&&"))
            action.setData(engine_id)
            action.setCheckable(True)
            action.setChecked(engine_id == current)
            action.triggered.connect(lambda _checked=False, i=index: self._pick(i))

    def _pick(self, index: int) -> None:
        self.setCurrentIndex(index)
        self.activated.emit(index)

    def showPopup(self) -> None:  # noqa: N802 (Qt override)
        if self._menu is not None:
            self._menu.deleteLater()
        self._menu = self.build_menu()
        self._menu.setMinimumWidth(self.width())
        self._menu.popup(self.mapToGlobal(QPoint(0, self.height())))

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_Space, Qt.Key.Key_F4):
            self.showPopup()
            event.accept()
        else:
            event.ignore()  # Escape and Enter are the dialog's

    def wheelEvent(self, event) -> None:  # noqa: N802 (Qt override)
        event.ignore()
