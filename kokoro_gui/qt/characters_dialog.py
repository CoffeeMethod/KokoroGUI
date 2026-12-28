"""Edit > Characters... - the project's characters and their link to the
global character library (UI13: name, color, voice, FX; phase 3:
the library, grill WF4-WF7 and WF12).

Each row carries a scope badge: "Library" for a character linked to a
library entry (`Character.library_id`), "Local" for one that lives only in
this project, and "Library (not found here)" for a linked character whose
entry isn't in this machine's library (the inlined snapshot plays).

Editing a linked character's voice, FX, color or variants writes the
library entry too, then re-resolves the open document (the live link,
WF5). Renaming edits this project's name only; "Rename in library" copies
it to the entry. "Promote to Library" turns a local character into a new
entry (WF7). "Add" is a split button: a new local character, or a linked
copy of library entries not yet in the project.

A character on a cloning backend (Audio8) also gets a variants table:
variant name -> reference (`Character.variants`), which a clip picks with
the transcript's Variant combo.

The Preview button next to the Voice combo speaks a sample as the character
as it is in the dialog right now (the dialog edits the document's character
in place, so an unsaved voice or engine change counts), through
`app.preview_text`: the character's last clip in the open project (200
characters, cut at a sentence end), else the engine's stock sentence. A
character with variants gets a combo to hear one of them.

Edits `app.document.characters` directly. Adding a character makes no
`Track`; `Document.assign_character_to_range` makes one on first use
(grill PR4). Removing one is refused while any clip still uses it; the
library entry stays.

Export... and Import... (plan 40) move characters between machines as a share
file (`qt/share_dialogs.py`, `daw/share.py`). Import adds to the library; Add >
From library... brings an imported character into the project. Save Voices and
FX to Library (plan 41) copies what the selected character uses and only the
project holds into the library (`daw/library_copy.py`).

Every button calls a public method (`add_character`, `add_from_library`,
`promote_current`, `rename_in_library`, ...), so tests drive the dialog
without `exec()`.
"""
from __future__ import annotations

import copy

from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMenu, QMessageBox, QPushButton,
    QStyledItemDelegate, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

import playback
from kokoro_gui.daw import library as library_ops
from kokoro_gui.daw import library_copy
from kokoro_gui.daw.models import DEFAULT_HIGHLIGHT_PALETTE, Character
from kokoro_gui.engines.missing import MissingBackend
from kokoro_gui.engines.registry import DEFAULT_ENGINE_ID
from kokoro_gui.i18n import N_, tr
from kokoro_gui.qt import tips
from kokoro_gui.qt import share_dialogs, theme
from kokoro_gui.qt.fx_presets import list_fx_preset_names

# NP3's three scopes (phase 4): the global library, the project (a root
# character linked at project scope, which its subprojects follow), and
# this file only. A linked character neither store has on this machine plays
# its inlined snapshot.
SCOPE_LOCAL = N_("Local")
SCOPE_GLOBAL = N_("Global")
SCOPE_PROJECT = N_("Project")
SCOPE_MISSING = N_("Linked (not found here)")
SCOPE_LIBRARY = SCOPE_GLOBAL  # the phase 3 name
_SCOPE_LABELS = {"local": SCOPE_LOCAL, "global": SCOPE_GLOBAL, "project": SCOPE_PROJECT, "missing": SCOPE_MISSING}
_ID_ROLE = 0x0100
_SCOPE_ROLE = 0x0101

_FX_NONE = N_("(none)")
_VARIANT_DEFAULT = N_("(default)")

# Preview speaks at most this many characters of a clip's text.
PREVIEW_CHARS = 200
_SENTENCE_ENDS = ".!?。！？"


def cut_sample(text: str, limit: int = PREVIEW_CHARS) -> str:
    """`text` up to `limit` characters, cut after the last sentence end that
    fits, else at the last space, else hard. Text that fits is returned whole
    (whitespace collapsed)."""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    head = text[:limit]
    end = max(head.rfind(mark) for mark in _SENTENCE_ENDS)
    if end > 0:
        return head[:end + 1]
    space = head.rfind(" ")
    return head[:space] if space > 0 else head


def last_clip_text(document, character) -> str:
    """The text of `character`'s last clip in text order, "" when it has no
    clip with text in `document`."""
    best, best_start = "", -1
    for clip in document.clips:
        if clip.character_id != character.id:
            continue
        extent = document.clip_extent(clip.id)
        if extent is None or extent[0] <= best_start:
            continue
        text = document.clip_text(clip).strip()
        if text:
            best, best_start = text, extent[0]
    return best


class _ScopeBadgeDelegate(QStyledItemDelegate):
    """Paints the row's scope right-aligned in the muted text color."""

    def paint(self, painter, option, index) -> None:  # noqa: N802 (Qt override)
        super().paint(painter, option, index)
        scope = index.data(_SCOPE_ROLE)
        if not scope:
            return
        painter.save()
        painter.setPen(QColor(theme.current().text_muted))
        rect = QRect(option.rect).adjusted(0, 0, -6, 0)
        painter.drawText(rect, int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), tr(scope))
        painter.restore()


class CharactersDialog(QDialog):
    def __init__(self, app, parent=None):
        super().__init__(parent or app)
        self.app = app
        self.setWindowTitle(tr("Characters"))
        self.resize(560, 360)
        self._current: Character | None = None
        self._loading = False
        self._previewing = False
        self._played_timer = QTimer(self)  # clears "Playing preview." when the sound ends
        self._played_timer.setSingleShot(True)
        self._played_timer.timeout.connect(self._clear_playing_status)

        root = QHBoxLayout(self)

        left = QVBoxLayout()
        self.list = QListWidget()
        self.list.setToolTip(tr("The characters in this project. The word at the right says where each one is stored."))
        self.list.setItemDelegate(_ScopeBadgeDelegate(self.list))
        self.list.currentItemChanged.connect(self._on_current_changed)
        left.addWidget(self.list, 1)
        btn_row = QHBoxLayout()
        # Split button: the face adds a local character, the arrow offers
        # "From library...".
        self.add_btn = QToolButton()
        self.add_btn.setToolTip(tr("Add a new character, or one from the library."))
        self.add_btn.setText(tr("Add"))
        self.add_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.add_btn.clicked.connect(self.add_character)
        add_menu = QMenu(self.add_btn)
        add_menu.setToolTipsVisible(True)
        self.add_local_action = add_menu.addAction(tr("New local character"))
        self.add_local_action.setToolTip(tr("Add a character that only this project has."))
        self.add_local_action.triggered.connect(self.add_character)
        self.add_library_action = add_menu.addAction(tr("From library..."))
        self.add_library_action.setToolTip(tr("Add characters you keep in the library."))
        self.add_library_action.triggered.connect(self.pick_from_library)
        self.add_btn.setMenu(add_menu)
        self.remove_btn = QPushButton(tr("Remove"))
        self.remove_btn.setToolTip(tr("Remove this character from the project. Its clips must be reassigned first."))
        self.remove_btn.clicked.connect(self.remove_current)
        btn_row.addWidget(self.add_btn)
        btn_row.addWidget(self.remove_btn)
        left.addLayout(btn_row)
        self.promote_btn = QPushButton(tr("Promote to Library"))
        self.promote_btn.setToolTip(tr("Make this character a library entry, shared with every project."))
        self.promote_btn.clicked.connect(self.promote_current)
        left.addWidget(self.promote_btn)
        # Share files (plan 40): characters out to a `.kgshare`, and in.
        share_row = QHBoxLayout()
        self.export_btn = QPushButton(tr("Export..."))
        self.export_btn.setToolTip(tr("Save characters, with their FX and voice files, to a share file for another "
                                      "machine."))
        self.export_btn.clicked.connect(lambda _checked=False: self.export_characters())
        self.import_btn = QPushButton(tr("Import..."))
        self.import_btn.setToolTip(tr("Add the characters, FX and voices in a share file to the library."))
        self.import_btn.clicked.connect(lambda _checked=False: self.import_characters())
        share_row.addWidget(self.export_btn)
        share_row.addWidget(self.import_btn)
        left.addLayout(share_row)
        # Plan 41: keep what the project carried in (its voices, FX, impulse response).
        self.save_assets_btn = QPushButton(tr("Save Voices and FX to Library"))
        self.save_assets_btn.setToolTip(tr("Copy this character's voice files, FX and impulse response that only this "
                                           "project holds into your library, so other projects can use them."))
        self.save_assets_btn.clicked.connect(self.save_assets_to_library)
        left.addWidget(self.save_assets_btn)
        # In a subproject (NP3): share a character with the whole book.
        self.promote_project_btn = QPushButton(tr("Promote to Project"))
        self.promote_project_btn.setToolTip(tr("Make this character the top-level project's, shared by every "
                                               "subproject in it."))
        self.promote_project_btn.clicked.connect(self.promote_to_project)
        self.promote_project_btn.hide()
        left.addWidget(self.promote_project_btn)
        root.addLayout(left, 1)

        right = QWidget()
        form = QFormLayout(right)
        self.name_edit = QLineEdit()
        self.name_edit.setToolTip(tr("The name in this project. The library entry keeps its own."))
        self.name_edit.textEdited.connect(self._on_name_edited)
        form.addRow(tr("Name:"), self.name_edit)

        scope_row = QHBoxLayout()
        self.scope_label = QLabel()
        self.rename_in_library_btn = QPushButton(tr("Rename in library"))
        self.rename_in_library_btn.setToolTip(tr("Give the library entry this project's name for the character."))
        self.rename_in_library_btn.clicked.connect(self.rename_in_library)
        scope_row.addWidget(self.scope_label, 1)
        scope_row.addWidget(self.rename_in_library_btn)
        form.addRow(tr("Scope:"), scope_row)

        color_row = QHBoxLayout()
        self.color_btn = QPushButton()
        self.color_btn.setToolTip(tr("Pick the color that marks this character's text and clips."))
        self.color_btn.setFixedWidth(60)
        self.color_btn.clicked.connect(self._pick_color)
        self.color_edit = QLineEdit()
        self.color_edit.setToolTip(tr("The highlight color as #rrggbb."))
        self.color_edit.setPlaceholderText("#rrggbb")
        self.color_edit.editingFinished.connect(self._on_color_edited)
        color_row.addWidget(self.color_btn)
        color_row.addWidget(self.color_edit, 1)
        form.addRow(tr("Color:"), color_row)

        # The engine this character generates with (grill V3): each
        # character picks its own; the app keeps every engine in use
        # resident.
        self.engine_combo = QComboBox()
        self.engine_combo.setToolTip(tr("The engine that speaks this character."))
        for label, engine_id in self.app.engine_choices():
            self.engine_combo.addItem(label, engine_id)
        self.engine_combo.activated.connect(lambda _i: self._on_engine_picked())
        form.addRow(tr("Engine:"), self.engine_combo)

        self.voice_combo = QComboBox()
        self.voice_combo.setToolTip(tr("The voice this character speaks with. You can type a voice's name."))
        self.voice_combo.setEditable(True)
        self.voice_combo.currentTextChanged.connect(self._on_voice_changed)
        voice_row = QHBoxLayout()
        voice_row.addWidget(self.voice_combo, 1)
        # A cloning character's variants: hear one instead of its voice.
        self.preview_variant_combo = QComboBox()
        self.preview_variant_combo.setToolTip(tr("Hear this variant's reference instead of the character's voice."))
        voice_row.addWidget(self.preview_variant_combo)
        self.preview_btn = QPushButton(tr("Preview"))
        self.preview_btn.setToolTip(tr("Hear the character as it is now: a line from its last clip, else a sample "
                                       "sentence."))
        self.preview_btn.clicked.connect(self.preview_character)
        voice_row.addWidget(self.preview_btn)
        form.addRow(tr("Voice:"), voice_row)
        self.preview_status_label = QLabel("")
        self.preview_status_label.setWordWrap(True)
        form.addRow("", self.preview_status_label)
        self.app.previewFinished.connect(self._on_preview_finished)

        self.fx_combo = QComboBox()
        self.fx_combo.setToolTip(tr("The FX on this character's clips. A clip's own FX replace it."))
        self.fx_combo.addItem(tr(_FX_NONE))
        for name in list_fx_preset_names(self.app.project_dir):
            self.fx_combo.addItem(name)
        self.fx_combo.currentTextChanged.connect(self._on_fx_changed)
        form.addRow(tr("FX:"), self.fx_combo)

        self.variants_label = QLabel(tr("Variants:"))
        variants_box = QWidget()
        variants_layout = QVBoxLayout(variants_box)
        variants_layout.setContentsMargins(0, 0, 0, 0)
        self.variants_table = QTableWidget(0, 2)
        self.variants_table.setToolTip(tr("Named References for other ways this character speaks, such as a "
                                          "whisper. A clip picks one by name."))
        self.variants_table.setHorizontalHeaderLabels([tr("Variant"), tr("Reference")])
        self.variants_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.variants_table.verticalHeader().setVisible(False)
        self.variants_table.itemChanged.connect(lambda _item: self._commit_variants())
        variants_layout.addWidget(self.variants_table)
        variant_buttons = QHBoxLayout()
        self.add_variant_btn = QPushButton(tr("Add variant"))
        self.add_variant_btn.setToolTip(tr("Add a row for another variant."))
        self.add_variant_btn.clicked.connect(self.add_variant)
        self.remove_variant_btn = QPushButton(tr("Remove variant"))
        self.remove_variant_btn.setToolTip(tr("Remove the selected variant."))
        self.remove_variant_btn.clicked.connect(self.remove_variant)
        variant_buttons.addWidget(self.add_variant_btn)
        variant_buttons.addWidget(self.remove_variant_btn)
        variants_layout.addLayout(variant_buttons)
        self.variants_box = variants_box
        form.addRow(self.variants_label, variants_box)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.buttons.rejected.connect(self.accept)
        self.buttons.accepted.connect(self.accept)
        form.addRow(self.buttons)
        root.addWidget(right, 2)

        # No default button: Qt would make Remove one, and Enter anywhere in
        # the dialog would delete the character.
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)

        self.reload()
        tips.label_rows(self)

    # -- list ------------------------------------------------------------------

    @property
    def library(self):
        return self.app.character_library

    def scope_of(self, character: Character) -> str:
        return _SCOPE_LABELS[self.app.character_scope(character)]

    def _in_subproject(self) -> bool:
        focus = getattr(self.app, "focus", None)
        return focus is not None and focus.parent_id is not None

    def reload(self) -> None:
        self._loading = True
        try:
            self.list.clear()
            for character in self.app.document.characters:
                item = QListWidgetItem(character.name)
                item.setData(_ID_ROLE, character.id)
                item.setData(_SCOPE_ROLE, self.scope_of(character))
                item.setForeground(QColor(character.highlight_color))
                self.list.addItem(item)
        finally:
            self._loading = False
        if self.list.count():
            self.list.setCurrentRow(0)
        else:
            self._show(None)

    def _select(self, character: Character) -> None:
        for row in range(self.list.count()):
            if self.list.item(row).data(_ID_ROLE) == character.id:
                self.list.setCurrentRow(row)
                return

    def _on_current_changed(self, current, _previous) -> None:
        if self._loading:
            return
        cid = current.data(_ID_ROLE) if current is not None else None
        self._show(self.app.document.get_character(cid) if cid else None)

    def _show_scope(self, character: Character | None) -> None:
        scope = self.scope_of(character) if character is not None else ""
        self.scope_label.setText(tr(scope))
        self.promote_btn.setEnabled(scope in (SCOPE_LOCAL, SCOPE_PROJECT))
        self.promote_project_btn.setVisible(self._in_subproject())
        self.promote_project_btn.setEnabled(self._in_subproject() and scope == SCOPE_LOCAL)
        self.rename_in_library_btn.setEnabled(scope == SCOPE_GLOBAL)
        item = self.list.currentItem()
        if item is not None and character is not None:
            item.setData(_SCOPE_ROLE, scope)

    def _show(self, character: Character | None) -> None:
        self._current = character
        self._loading = True
        try:
            enabled = character is not None
            for w in (self.name_edit, self.color_btn, self.color_edit, self.engine_combo, self.voice_combo,
                      self.fx_combo, self.remove_btn):
                w.setEnabled(enabled)
            self.preview_btn.setEnabled(enabled and not self._previewing)
            self._show_scope(character)
            if character is None:
                self.name_edit.clear()
                self.color_edit.clear()
                self.color_btn.setStyleSheet("")
                self._fill_preview_variants(None)
                return
            self.name_edit.setText(character.name)
            self._set_color_widgets(character.highlight_color)
            index = self.engine_combo.findData(character.backend_id or DEFAULT_ENGINE_ID)
            self.engine_combo.setCurrentIndex(max(0, index))
            self._fill_voices(character)
            voice = character.preset_data.get("voice", "")
            if voice and self.voice_combo.findText(voice) < 0:
                self.voice_combo.addItem(voice)
            self.voice_combo.setCurrentText(voice or "")
            fx = character.preset_data.get("fx_preset") or tr(_FX_NONE)
            if fx == "Select FX Preset...":
                fx = tr(_FX_NONE)
            if self.fx_combo.findText(fx) < 0:
                self.fx_combo.addItem(fx)
            self.fx_combo.setCurrentText(fx)
            self._fill_variants(character)
            self._fill_preview_variants(character)
        finally:
            self._loading = False

    # -- variants (cloning backends) ---------------------------------------------

    def _supports_variants(self, character) -> bool:
        backend = self.app._backend_for(character.backend_id or DEFAULT_ENGINE_ID) if character is not None else None
        return bool(backend is not None and getattr(backend.capabilities, "supports_voice_cloning", False))

    def _reference_combo(self, value: str) -> QComboBox:
        combo = QComboBox()
        combo.setToolTip(tr("The Reference this variant speaks with."))
        combo.setEditable(True)
        for voice in self.app.get_all_voices(backend=self.app.backend_for_character(self._current)):
            combo.addItem(voice)
        if value and combo.findText(value) < 0:
            combo.addItem(value)
        combo.setCurrentText(value or "")
        combo.currentTextChanged.connect(lambda _t: self._commit_variants())
        return combo

    def _fill_variants(self, character) -> None:
        shown = self._supports_variants(character)
        self.variants_label.setVisible(shown)
        self.variants_box.setVisible(shown)
        self.variants_table.blockSignals(True)
        try:
            self.variants_table.setRowCount(0)
            for name, reference in sorted((character.variants or {}).items()):
                self._append_variant_row(name, reference)
        finally:
            self.variants_table.blockSignals(False)

    def _append_variant_row(self, name: str, reference: str) -> None:
        row = self.variants_table.rowCount()
        self.variants_table.insertRow(row)
        self.variants_table.setItem(row, 0, QTableWidgetItem(name))
        self.variants_table.setCellWidget(row, 1, self._reference_combo(reference))

    def variant_rows(self) -> dict:
        """The table as `{variant: reference}`, blank names or references
        left out."""
        out = {}
        for row in range(self.variants_table.rowCount()):
            item = self.variants_table.item(row, 0)
            combo = self.variants_table.cellWidget(row, 1)
            name = item.text().strip() if item is not None else ""
            reference = combo.currentText().strip() if combo is not None else ""
            if name and reference:
                out[name] = reference
        return out

    def _commit_variants(self) -> None:
        if self._loading or self._current is None:
            return
        variants = self.variant_rows()
        if variants != (self._current.variants or {}):
            self._current.variants = variants
            self._fill_preview_variants(self._current)
            self._changed()

    def add_variant(self) -> None:
        if self._current is None:
            return
        names = set(self.variant_rows())
        name, n = "variant", 2
        while name in names:
            name, n = f"variant {n}", n + 1
        self.variants_table.blockSignals(True)
        try:
            self._append_variant_row(name, self._current.preset_data.get("voice", ""))
        finally:
            self.variants_table.blockSignals(False)
        self._commit_variants()

    def remove_variant(self) -> None:
        row = self.variants_table.currentRow()
        if row < 0:
            row = self.variants_table.rowCount() - 1
        if row >= 0:
            self.variants_table.removeRow(row)
            self._commit_variants()

    # -- preview ------------------------------------------------------------------

    def _fill_preview_variants(self, character) -> None:
        """The Preview button's variant combo: shown while the character has
        variants on a cloning engine, keeping the choice if it still exists."""
        names = []
        if character is not None and self._supports_variants(character):
            names = sorted((character.variants or {}).keys())
        previous = self.preview_variant_combo.currentData()
        self.preview_variant_combo.blockSignals(True)
        try:
            self.preview_variant_combo.clear()
            self.preview_variant_combo.addItem(tr(_VARIANT_DEFAULT), "")
            for name in names:
                self.preview_variant_combo.addItem(name, name)
            index = self.preview_variant_combo.findData(previous or "")
            self.preview_variant_combo.setCurrentIndex(max(0, index))
        finally:
            self.preview_variant_combo.blockSignals(False)
        self.preview_variant_combo.setVisible(bool(names))

    def preview_sample(self, character) -> str:
        """What Preview speaks: `character`'s last clip in the open project,
        else its engine's stock sentence in the language it speaks."""
        text = cut_sample(last_clip_text(self.app.document, character))
        if text:
            return text
        backend = self.app.backend_for_character(character)
        return backend.preview_text(self.app.character_lang_code(character))

    def preview_character(self) -> bool:
        """Speaks the sample as the character in its current state, with the
        chosen variant's reference when one is picked. False when nothing
        started (no character, a missing engine, an engine still loading)."""
        character = self._current
        if character is None or self._previewing:
            return False
        backend = self.app.backend_for_character(character)
        if isinstance(backend, MissingBackend):
            self.preview_status_label.setText(tr("{message}: nothing to preview with.", message=backend.message))
            return False
        speaker = character
        variant = self.preview_variant_combo.currentData() or ""
        reference = (character.variants or {}).get(variant) if variant else None
        if reference:
            # A copy for this one call, so the character itself is untouched.
            speaker = copy.copy(character)
            speaker.preset_data = {**character.preset_data, "voice": reference}
        self._set_previewing(True)
        self.preview_status_label.setText(tr("Generating preview..."))
        if not self.app.preview_text(self.preview_sample(character), character=speaker):
            self._set_previewing(False)
            self.preview_status_label.setText(tr("Nothing to preview with yet."))
            return False
        return True

    def _set_previewing(self, on: bool) -> None:
        self._previewing = on
        self.preview_btn.setEnabled(not on and self._current is not None)

    def _on_preview_finished(self, success: bool, payload: str) -> None:
        if not self._previewing:
            return
        self._set_previewing(False)
        self.preview_status_label.setText(tr("Playing preview.") if success else payload)
        if success:
            self._played_timer.start(int(playback.duration_s(payload) * 1000))

    def _clear_playing_status(self) -> None:
        if self.preview_status_label.text() == tr("Playing preview."):
            self.preview_status_label.clear()

    def _set_color_widgets(self, color: str) -> None:
        self.color_edit.setText(color)
        self.color_btn.setStyleSheet(f"background-color: {color};")

    # -- edits -------------------------------------------------------------------

    def _on_name_edited(self, text: str) -> None:
        if self._loading or self._current is None:
            return
        self._current.name = text
        item = self.list.currentItem()
        if item is not None:
            item.setText(text)
        for track in self.app.document.tracks:
            if track.character_id == self._current.id:
                track.name = text
        # The project's name only (WF12); "Rename in library" is separate.
        self._changed(write_through=False)

    def _pick_color(self) -> None:
        if self._current is None:
            return
        for i, preset in enumerate(DEFAULT_HIGHLIGHT_PALETTE):
            QColorDialog.setCustomColor(i, QColor(preset))
        color = QColorDialog.getColor(QColor(self._current.highlight_color), self, tr("Highlight color"))
        if color.isValid():
            self.set_color(color.name())

    def _on_color_edited(self) -> None:
        if self._loading or self._current is None:
            return
        text = self.color_edit.text().strip()
        if QColor(text).isValid():
            self.set_color(QColor(text).name())

    def set_color(self, color: str) -> None:
        if self._current is None:
            return
        self._current.highlight_color = color
        self._set_color_widgets(color)
        item = self.list.currentItem()
        if item is not None:
            item.setForeground(QColor(color))
        self._changed()

    def refresh_voices(self) -> None:
        """A voice editor saved or deleted a voice: relist the current
        character's voices, keeping its choice."""
        if self._current is not None:
            self._show(self._current)

    def _fill_voices(self, character) -> None:
        """The voice list of the character's own engine."""
        self.voice_combo.clear()
        for voice in self.app.get_all_voices(backend=self.app.backend_for_character(character)):
            self.voice_combo.addItem(voice)

    def _on_engine_picked(self) -> None:
        engine_id = self.engine_combo.currentData()
        self.set_engine(engine_id)

    def set_engine(self, engine_id: str) -> bool:
        """Switches the current character to `engine_id` (and, when linked,
        its library entry): `app.set_character_engine`, which also picks the
        voice (grill EN2). Refused while a job runs."""
        character = self._current
        if character is None or not engine_id or engine_id == (character.backend_id or DEFAULT_ENGINE_ID):
            return False
        ok = self.app.set_character_engine(character, engine_id)
        self._show(character)
        return ok

    def _on_voice_changed(self, text: str) -> None:
        if self._loading or self._current is None:
            return
        if text:
            self._current.preset_data["voice"] = text
        else:
            self._current.preset_data.pop("voice", None)
        self._changed()

    def _on_fx_changed(self, text: str) -> None:
        if self._loading or self._current is None:
            return
        if text and text != tr(_FX_NONE):
            self._current.preset_data["fx_preset"] = text
        else:
            self._current.preset_data.pop("fx_preset", None)
        self._changed()

    def add_character(self) -> Character:
        """A new local character (WF6). No track until the transcript uses
        it (grill PR4)."""
        doc = self.app.document
        index = len(doc.characters)
        color = DEFAULT_HIGHLIGHT_PALETTE[index % len(DEFAULT_HIGHLIGHT_PALETTE)]
        base = "Character"
        names = {c.name for c in doc.characters}
        name = base
        n = 2
        while name in names:
            name = f"{base} {n}"
            n += 1
        character = self.app.make_character(name, color)
        doc.characters.append(character)
        self.reload()
        self.list.setCurrentRow(self.list.count() - 1)
        self._changed(write_through=False)
        return character

    # -- the library (phase 3) ----------------------------------------------------

    def library_entries_to_add(self) -> list:
        """Library entries no character in this project links to yet."""
        linked = {c.library_id for c in self.app.document.characters if c.library_id}
        return [entry for entry in self.library.list() if entry.library_id not in linked]

    def add_from_library(self, library_ids) -> list:
        """Inlines a linked copy of each entry (fresh document id,
        `library_id` set) and returns the new records."""
        added = []
        for library_id in library_ids:
            entry = self.library.get(library_id)
            if entry is None:
                continue
            record = library_ops.linked_copy(entry)
            self.app.document.characters.append(record)
            added.append(record)
        if added:
            self.reload()
            self._select(added[-1])
            self._changed(write_through=False)
        return added

    def pick_from_library(self) -> list:
        entries = self.library_entries_to_add()
        if not entries:
            QMessageBox.information(self, tr("Character library"),
                                    tr("Every library character is already in this project."))
            return []
        picker = QDialog(self)
        picker.setWindowTitle(tr("Add from library"))
        layout = QVBoxLayout(picker)
        listing = QListWidget()
        listing.setToolTip(tr("Characters in the library that this project doesn't use yet."))
        listing.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        for entry in entries:
            item = QListWidgetItem(entry.name)
            item.setData(_ID_ROLE, entry.library_id)
            item.setForeground(QColor(entry.highlight_color))
            listing.addItem(item)
        listing.itemDoubleClicked.connect(lambda _item: picker.accept())
        layout.addWidget(listing)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(picker.accept)
        buttons.rejected.connect(picker.reject)
        layout.addWidget(buttons)
        if picker.exec() != QDialog.DialogCode.Accepted:
            return []
        return self.add_from_library([item.data(_ID_ROLE) for item in listing.selectedItems()])

    def export_characters(self, path: str | None = None):
        """Asks which characters to put in a share file (the selected one is
        ticked) and writes it. Returns the `ExportReport` or None."""
        characters = list(self.app.document.characters)
        preselect = {self._current.id} if self._current is not None else set()
        return share_dialogs.export_to_file(self.app, self, characters=characters, preselect=preselect,
                                            title=tr("Export Characters"), path=path)

    def import_characters(self, path: str | None = None):
        """Reads a share file into the library (characters, and the FX and
        voice files they use). Returns the `ImportResult` or None."""
        result = share_dialogs.import_from_file(self.app, self, title=tr("Import Characters"), path=path)
        if result is not None:
            self.reload()
        return result

    def save_assets_to_library(self):
        """Copies what the selected character uses and only the project holds
        (voice, variants' voices, FX, impulse response) into the library (plan
        41). Returns the `CopyResult` or None."""
        character = self._current
        if character is None:
            return None
        items = library_copy.character_items(character, getattr(self.app, "project_dir", None),
                                             share_dialogs._fx_dir())
        return share_dialogs.save_items_to_library(self.app, self, items, title=tr("Save to library"))

    def promote_current(self) -> str | None:
        """WF7: saves a local character as a new library entry and links this
        record to it. A project-scope character (NP3) moves on to the
        library under the id it already has, so every subproject linked to
        it follows through the root's record."""
        character = self._current
        if character is None:
            return None
        scope = self.app.character_scope(character)
        if scope == "local":
            library_id = self.library.save(character)
            character.library_id = library_id
        elif scope == "project":
            root_record = next(c for c in self.app.root.document.characters
                               if c.library_id == character.library_id)
            library_id = self.library.save(root_record)
        else:
            return None
        self._show_scope(character)
        self._changed(write_through=False)
        return library_id

    def promote_to_project(self) -> str | None:
        """NP3, from a subproject: the local character becomes one of the
        top-level project's (a root record under a fresh project-scope
        `library_id`) and this record links to it."""
        from kokoro_gui.daw.models import _new_id

        character = self._current
        if character is None or character.library_id or not self._in_subproject():
            return None
        library_id = library_ops.new_project_scope_id()
        record = copy.deepcopy(character)
        record.id = _new_id()
        record.library_id = library_id
        self.app.root.document.characters.append(record)
        character.library_id = library_id
        self._show_scope(character)
        self._changed(write_through=False)
        return library_id

    def rename_in_library(self) -> bool:
        character = self._current
        if character is None or not character.library_id:
            return False
        entry = self.library.get(character.library_id)
        if entry is None:
            return False
        entry.name = character.name
        self.library.save(entry)
        return True

    def remove_current(self) -> None:
        character = self._current
        if character is None:
            return
        doc = self.app.document
        in_use = [c for c in doc.clips if c.character_id == character.id]
        if in_use:
            QMessageBox.warning(self, tr("In use"),
                                tr("{name} is used by {count} clip(s). Reassign them first.", name=character.name,
                                   count=len(in_use)))
            return
        doc.characters = [c for c in doc.characters if c.id != character.id]
        doc.tracks = [t for t in doc.tracks if t.character_id != character.id]
        for i, track in enumerate(sorted(doc.tracks, key=lambda t: t.order_index)):
            track.order_index = i
        self.reload()
        self._changed(write_through=False)

    def _changed(self, write_through: bool = True) -> None:
        """After an edit: `app.commit_character_edit` writes a linked
        character through to its library entry (WF5) and refreshes."""
        self.app.commit_character_edit(self._current, write_through=write_through)
