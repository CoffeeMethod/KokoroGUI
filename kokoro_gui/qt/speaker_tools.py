"""The transcript's tools for saying who speaks and how, drawn over the page
by `TranscriptEditor`:

- `HighlightBar`: the characters, in a small bar at the highlighted text.
- `SpeakerPicker`: the list under a typed `@`.
- `ClipSettingsPanel`: speed, pitch, volume, FX and variant of the clips the
  context menu is about, inside that menu.

None of them takes the keyboard focus from the editor (the panel's fields do,
while its menu is open), so the highlight stays. They only ask: the editor and
the Transcript dock do the assigning and push the undoable commands.
"""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFormLayout, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMenu,
    QPushButton, QToolButton, QVBoxLayout, QWidget,
)

from kokoro_gui.i18n import tr
from kokoro_gui.qt import theme

# Characters the bar and the context menu show before the rest go in a menu.
BAR_CHARACTERS = 6
MENU_CHARACTERS = 8
_NAME_CHARS = 18
_DOT_PX = 16
_dots: dict = {}


def color_dot(color: Optional[str]) -> QIcon:
    """A character's color as a round icon; None is an empty ring."""
    key = (color, theme.current().name)
    if key not in _dots:
        pal = theme.current()
        pixmap = QPixmap(_DOT_PX * 2, _DOT_PX * 2)
        pixmap.setDevicePixelRatio(2)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(QColor(pal.text_muted), 1))
        if color:
            painter.setBrush(QColor(color))
        painter.drawEllipse(QRectF(3, 3, _DOT_PX - 6, _DOT_PX - 6))
        painter.end()
        _dots[key] = QIcon(pixmap)
    return _dots[key]


def short_name(name: str) -> str:
    return name if len(name) <= _NAME_CHARS else name[:_NAME_CHARS - 1].rstrip() + "…"


def exact_letters() -> bool:
    """Alt held: assign the letters as highlighted, not whole words."""
    return bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.AltModifier)


def add_character_actions(menu: QMenu, characters, current_id, pick, limit: Optional[int] = None) -> None:
    """One checkable entry per character, `pick(character_id)` when chosen.
    More than `limit` go into a Characters submenu."""
    target = menu
    if limit is not None and len(characters) > limit:
        target = menu.addMenu(tr("Characters"))
        target.setToolTipsVisible(True)
    for character in characters:
        action = target.addAction(color_dot(character.highlight_color), character.name.replace("&", "&&"))
        action.setToolTip(tr("{name} speaks this.", name=character.name))
        action.setCheckable(character.id == current_id)
        action.setChecked(character.id == current_id)
        if character.id == current_id:
            font = action.font()
            font.setBold(True)
            action.setFont(font)
        action.triggered.connect(lambda _checked=False, cid=character.id: pick(cid))


class HighlightBar(QFrame):
    """Emits `picked(character_id)` or `newRequested()`."""

    picked = Signal(str)
    newRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("highlight_bar")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(4, 3, 4, 3)
        self._layout.setSpacing(2)
        self._shown: Optional[tuple] = None
        self.buttons: dict = {}  # character id -> button
        self.hide()

    def show_characters(self, characters, current_id: Optional[str]) -> None:
        key = (theme.current().name, current_id, tuple((c.id, c.name, c.highlight_color) for c in characters))
        if key == self._shown:
            return
        self._shown = key
        while self._layout.count():
            widget = self._layout.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        self.buttons = {}
        for character in characters[:BAR_CHARACTERS]:
            button = self._button(short_name(character.name), color_dot(character.highlight_color),
                                  tr("Give the highlighted words to {name}. Hold Alt to take only the highlighted "
                                     "letters.", name=character.name))
            button.setProperty("current", character.id == current_id)
            button.clicked.connect(lambda _checked=False, cid=character.id: self.picked.emit(cid))
            self.buttons[character.id] = button
        if len(characters) > BAR_CHARACTERS:
            self.more_button = self._button(tr("More"), None, tr("The other characters."))
            menu = QMenu(self.more_button)
            menu.setToolTipsVisible(True)
            add_character_actions(menu, characters[BAR_CHARACTERS:], current_id, self.picked.emit)
            self.more_button.setMenu(menu)
            self.more_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.new_button = self._button(tr("New..."), None, tr("Make a new character for the highlighted words."))
        self.new_button.clicked.connect(lambda _checked=False: self.newRequested.emit())
        self.adjustSize()

    def _button(self, text: str, icon, tip: str) -> QToolButton:
        button = QToolButton()
        button.setText(text.replace("&", "&&"))
        if icon is not None:
            button.setIcon(icon)
            button.setIconSize(QSize(_DOT_PX, _DOT_PX))
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setAutoRaise(True)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setToolTip(tip)
        self._layout.addWidget(button)
        return button


class SpeakerPicker(QFrame):
    """The characters whose name matches what follows the `@`, those that
    start with it first, and a new character of that name when none has it.
    `choice()` is `("character", id)` or `("new", name)`."""

    picked = Signal(object)
    MAX_ROWS = 8

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("speaker_picker")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        self.list = QListWidget()
        self.list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.list.setToolTip(tr("Who speaks this line. Enter picks, Esc closes."))
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.itemClicked.connect(lambda item: self.picked.emit(item.data(Qt.ItemDataRole.UserRole)))
        layout.addWidget(self.list)
        self.hide()

    @staticmethod
    def matches(characters, query: str) -> list:
        """`(text, color, choice)` rows for `query`."""
        wanted = query.strip().casefold()
        first = [c for c in characters if c.name.casefold().startswith(wanted)]
        rest = [c for c in characters if wanted and c not in first and wanted in c.name.casefold()]
        rows = [(c.name, c.highlight_color, ("character", c.id)) for c in first + rest]
        if wanted and not any(c.name.casefold() == wanted for c in characters):
            name = query.strip()
            rows.append((tr('New character "{name}"', name=name), None, ("new", name)))
        return rows

    def show_matches(self, characters, query: str) -> bool:
        """False, and hidden, when nothing matches."""
        rows = self.matches(characters, query)
        if not rows:
            self.hide()
            return False
        self.list.clear()
        for text, color, choice in rows:
            item = QListWidgetItem(color_dot(color), text)
            item.setData(Qt.ItemDataRole.UserRole, choice)
            self.list.addItem(item)
        self.list.setCurrentRow(0)
        width = self.list.sizeHintForColumn(0) + 28
        height = self.list.sizeHintForRow(0) * min(len(rows), self.MAX_ROWS) + 6
        self.list.setFixedSize(max(170, min(width, 340)), height)
        self.adjustSize()
        return True

    def step(self, by: int) -> None:
        count = self.list.count()
        if count:
            self.list.setCurrentRow((self.list.currentRow() + by) % count)

    def choice(self):
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None


class ClipSettingsPanel(QWidget):
    """The clips' own speed, pitch, volume, FX and variant. A clip that sets
    none shows its character's. The spin boxes are collected and written once,
    `COMMIT_MS` after the last step or when the menu closes, so holding an
    arrow down is one undo step. `dock` is the Transcript dock, which writes
    them."""

    COMMIT_MS = 500

    def __init__(self, dock, clips, parent=None):
        super().__init__(parent)
        # app.py must be loaded before a dock module.
        from kokoro_gui.qt.docks.scope_fields import MIXED, MixedSpinBox, common_value, mark_mixed
        from kokoro_gui.qt.docks.transcript_dock import FX_NONE_LABEL, FX_TIP, VARIANT_DEFAULT_LABEL
        from kokoro_gui.qt.fx_presets import list_fx_preset_names
        from kokoro_gui.qt.transcript_editor import clip_fx_name

        self.dock, self.app = dock, dock.app
        self.clip_ids = [clip.id for clip in clips]
        self._pending: dict = {}
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(self.COMMIT_MS)
        self._timer.timeout.connect(self.commit)
        document = self.app.document
        form = QFormLayout(self)
        form.setContentsMargins(12, 2, 12, 4)
        form.setVerticalSpacing(4)

        def shared(getter):
            return common_value(clips, getter)

        self.spins: dict = {}
        fields = self.spin_fields(clips)
        for key, (label, tip, low, high, step, decimals, suffix, default) in fields.items():
            spin = MixedSpinBox()
            spin.setRange(low, high)
            spin.setSingleStep(step)
            spin.setDecimals(decimals)
            spin.setSuffix(suffix)
            spin.setToolTip(tip)
            value = shared(lambda c, k=key, d=default: document.effective_config_for_clip(c).get(k, d))
            spin.setValue(float(default if value is MIXED or value is None else value))
            if value is MIXED:
                mark_mixed(spin)
            spin.valueChanged.connect(lambda v, k=key: self._changed(k, v))
            self.spins[key] = spin
            form.addRow(label, spin)

        self.fx_combo = QComboBox()
        self.fx_combo.setToolTip(tr(FX_TIP))
        self.fx_combo.addItem(tr(FX_NONE_LABEL), "")
        for name in list_fx_preset_names(self.app.project_dir):
            self.fx_combo.addItem(name, name)
        fx = shared(lambda c: clip_fx_name(document, c) or "")
        if fx is MIXED:
            mark_mixed(self.fx_combo)
        else:
            if self.fx_combo.findData(fx) < 0:
                self.fx_combo.addItem(tr("custom") if fx == "custom" else fx, fx)
            self.fx_combo.setCurrentIndex(self.fx_combo.findData(fx))
        self.fx_combo.activated.connect(self._pick_fx)
        form.addRow(tr("FX:"), self.fx_combo)

        self.variant_combo = None
        character = document.get_character(clips[0].character_id)
        names = sorted((character.variants or {})) if character is not None else []
        if names and shared(lambda c: c.character_id) is not MIXED:
            self.variant_combo = QComboBox()
            self.variant_combo.setToolTip(tr("Which of the character's variants speaks this clip."))
            self.variant_combo.addItem(tr(VARIANT_DEFAULT_LABEL), "")
            for name in names:
                self.variant_combo.addItem(name, name)
            variant = shared(lambda c: (c.overrides or {}).get("variant") or "")
            if variant is MIXED:
                mark_mixed(self.variant_combo)
            else:
                self.variant_combo.setCurrentIndex(max(0, self.variant_combo.findData(variant)))
            self.variant_combo.activated.connect(self._pick_variant)
            form.addRow(tr("Variant:"), self.variant_combo)

        same = character is not None and shared(lambda c: c.character_id) is not MIXED
        self.reset_btn = QPushButton(tr("Use {name}'s settings", name=short_name(character.name)) if same
                                     else tr("Use the characters' settings"))
        self.reset_btn.setToolTip(tr("Take this clip's own speed, pitch, volume, FX and variant off, so it follows its "
                                     "character."))
        self.reset_btn.setAutoDefault(False)
        self.reset_btn.clicked.connect(self._reset)
        form.addRow(self.reset_btn)
        self._sync_reset()

    def spin_fields(self, clips) -> dict:
        """`{key: (label, tip, low, high, step, decimals, suffix, default)}`.
        Speed only for clips an engine speaks, in the range every one of
        their engines takes; a recording has its own."""
        settings = self.app.settings
        fields = {}
        ranges = []
        for clip in clips:
            field = None
            if not clip.has_placeholder and not self._is_recording(clip):
                schema = self.app.backend_for(clip).get_config_schema()
                field = next((f for f in schema if f.key == "speed"), None)
            ranges.append((field.min, field.max) if field is not None else None)
        if ranges and None not in ranges:
            fields["speed"] = (tr("Speed:"), tr("How fast the voice speaks. 1.0 is its own speed."),
                               max(r[0] for r in ranges), min(r[1] for r in ranges), 0.05, 2, "x",
                               settings.get("speed", 1.0))
        fields["pitch"] = (tr("Pitch:"), tr("Raise or lower the voice, in semitones."), -12, 12, 1, 1, tr(" st"),
                           settings.get("pitch", 0.0))
        fields["volume"] = (tr("Volume:"), tr("How loud the voice is. 1.00 leaves it as it was generated."),
                            0.1, 2.0, 0.1, 2, "", settings.get("volume", 1.0))
        return fields

    @staticmethod
    def _is_recording(clip) -> bool:
        from kokoro_gui.daw import imported

        return imported.is_recording_clip(clip)

    def _changed(self, key: str, value: float) -> None:
        self._pending[key] = round(float(value), 3)
        self._timer.start()

    def commit(self) -> None:
        """Writes the collected values, one undo step."""
        self._timer.stop()
        values, self._pending = self._pending, {}
        if values:
            self.dock.set_clip_overrides(self.clip_ids, values)
            self._sync_reset()

    def _pick_fx(self, index: int) -> None:
        name = self.fx_combo.itemData(index)
        if name is None or name == "custom":
            return
        self.commit()
        self.dock.apply_fx_preset_to_clips(self.clip_ids, name)
        self._sync_reset()

    def _pick_variant(self, index: int) -> None:
        name = self.variant_combo.itemData(index)
        if name is None:
            return
        self.commit()
        self.dock.set_clip_overrides(self.clip_ids, {"variant": name or None})
        self._sync_reset()

    def _reset(self) -> None:
        self._pending = {}
        self._timer.stop()
        self.dock.clear_clip_settings(self.clip_ids)
        menu = self.parent()
        while menu is not None and not isinstance(menu, QMenu):
            menu = menu.parent()
        if menu is not None:
            menu.close()

    def _sync_reset(self) -> None:
        clips = [c for c in map(self.app.document.get_clip, self.clip_ids) if c is not None]
        self.reset_btn.setEnabled(any(self.dock.own_settings(clip) for clip in clips))


def heading(text: str) -> QLabel:
    """A muted line of text over a group of menu entries."""
    label = QLabel(text)
    label.setProperty("muted", True)
    label.setContentsMargins(12, 4, 12, 2)
    return label
