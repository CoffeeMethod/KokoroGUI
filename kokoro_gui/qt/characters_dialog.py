"""Edit > Characters: the project's characters and their link to the global
character library (UI13: name, color, voice, FX; phase 3: the library, grill
WF4-WF7 and WF12). A window of its own (PG38), open beside the transcript,
which stays usable; `app.open_characters_dialog` keeps one and `sync` follows
what changes outside it.

Left, a list with a search: each character's color and initial, its voice,
where it is stored and how many clips it speaks. Under it New character (the
arrow: From library...) and More: share files (`qt/share_dialogs.py`,
`daw/share.py`, plan 40) and Save Voices and FX to Library (plan 41,
`daw/library_copy.py`).

Right, the selected one: name, Preview, engine, voice, speed, pitch, volume,
FX, color, and on a cloning backend its variants, variant name -> Reference
(`Character.variants`), which a clip picks with the transcript's Variant
combo. Try voices... swaps the page for `VoicePage`, every voice of the
engine heard on one of the character's own lines.

Scopes: "Local" lives only in this project, "Global" is linked to a library
entry (`Character.library_id`), "Project" to the top-level project's, and
"Linked (not found here)" plays its inlined snapshot. Editing a linked
character's voice, FX, color or variants writes the library entry too, then
re-resolves the open document (the live link, WF5). Renaming edits this
project's name only; "Rename in library" copies it to the entry. "Promote to
Library" turns a local character into a new entry (WF7).

Edits happen as they are made, on `app.document.characters`, and rest for
`EDIT_REST_MS` before they become one undo step (`flush_edits`,
`CharacterFieldsCommand`). An engine change and adding a character are not
undoable. Adding makes no `Track`; `Document.assign_character_to_range` makes
one on first use (grill PR4). Removing one that has clips asks who speaks them
and is one undo step (`RemoveCharacterCommand`); the library entry stays.

The Preview button speaks a sample as the character as it is in the window
right now, through `app.preview_text`: the character's last clip in the open
project (200 characters, cut at a sentence end), else the engine's stock
sentence. A character with variants gets a combo to hear one of them.
"""
from __future__ import annotations

import copy
import re
from collections import Counter

from PySide6.QtCore import QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMenu, QMessageBox,
    QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QStyle, QStyledItemDelegate, QTableWidget,
    QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

import playback
from kokoro_gui.core import engines as core_engines
from kokoro_gui.daw import library as library_ops
from kokoro_gui.daw import library_copy
from kokoro_gui.daw.models import DEFAULT_HIGHLIGHT_PALETTE, Character
from kokoro_gui.daw.undo import CharacterFieldsCommand, RemoveCharacterCommand
from kokoro_gui.engines.missing import MissingBackend
from kokoro_gui.engines.registry import DEFAULT_ENGINE_ID
from kokoro_gui.i18n import N_, ntr, tr
from kokoro_gui.qt import icons, share_dialogs, theme, tips
from kokoro_gui.qt.fx_presets import list_fx_preset_names
from kokoro_gui.qt.model_picker import ModelCombo
from kokoro_gui.qt.speaker_tools import color_dot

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
_VOICE_ROLE = 0x0102
_COUNT_ROLE = 0x0103
_COLOR_ROLE = 0x0104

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


class CharacterRowDelegate(QStyledItemDelegate):
    """A character as two lines beside its initial: the name over its voice
    and scope, and how many clips it speaks at the right."""

    ROW_PX, AVATAR_PX = 46, 30

    def sizeHint(self, option, index) -> QSize:  # noqa: N802 (Qt override)
        return QSize(160, self.ROW_PX)

    def paint(self, painter, option, index) -> None:  # noqa: N802 (Qt override)
        pal = theme.current()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        row = QRect(option.rect).adjusted(2, 1, -2, -1)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        if selected or option.state & QStyle.StateFlag.State_MouseOver:
            back = QColor(pal.accent if selected else pal.hover)
            back.setAlpha(62 if selected else 255)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(back)
            painter.drawRoundedRect(row, 6, 6)
        circle = QRect(row.left() + 6, row.center().y() - self.AVATAR_PX // 2, self.AVATAR_PX, self.AVATAR_PX)
        draw_avatar(painter, circle, index.data(Qt.ItemDataRole.DisplayRole), index.data(_COLOR_ROLE), option.font)

        count = str(index.data(_COUNT_ROLE) or 0)
        small = QFont(option.font)
        small.setPointSizeF(max(7.0, option.font.pointSizeF() - 1))
        painter.setFont(small)
        painter.setPen(QColor(pal.text_muted))
        count_w = painter.fontMetrics().horizontalAdvance(count)
        painter.drawText(row.adjusted(0, 0, -8, 0), int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                         count)
        left = circle.right() + 9
        width = max(1, row.right() - 8 - count_w - 8 - left)
        under = ", ".join(t for t in (index.data(_VOICE_ROLE) or "", tr(index.data(_SCOPE_ROLE) or "")) if t)
        half = row.height() // 2
        painter.drawText(QRect(left, row.top() + half, width, half - 4), int(Qt.AlignmentFlag.AlignTop),
                         painter.fontMetrics().elidedText(under, Qt.TextElideMode.ElideRight, width))
        bold = QFont(option.font)
        bold.setBold(True)
        painter.setFont(bold)
        painter.setPen(QColor(pal.text))
        painter.drawText(QRect(left, row.top() + 3, width, half - 2), int(Qt.AlignmentFlag.AlignBottom),
                         painter.fontMetrics().elidedText(index.data(Qt.ItemDataRole.DisplayRole) or "",
                                                          Qt.TextElideMode.ElideRight, width))
        painter.restore()


def draw_avatar(painter, rect: QRect, name, color, font) -> None:
    """A ring in the character's color around the first letter of its name."""
    pal = theme.current()
    ring = QColor(color or pal.text_muted)
    fill = QColor(ring)
    fill.setAlpha(70)
    painter.setPen(QPen(ring, 2))
    painter.setBrush(fill)
    painter.drawEllipse(rect)
    letter = QFont(font)
    letter.setBold(True)
    letter.setPixelSize(max(9, int(rect.height() * 0.44)))
    painter.setFont(letter)
    painter.setPen(QColor(pal.text))
    painter.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), ((name or "").strip()[:1] or "?").upper())


class Avatar(QWidget):
    """The selected character's initial at the top of the window."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(52, 52)
        self._name, self._color = "", None

    def show_character(self, name: str, color) -> None:
        self._name, self._color = name, color
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        draw_avatar(painter, self.rect().adjusted(2, 2, -2, -2), self._name, self._color, self.font())


# What `voice_note` reads out of a Kokoro voice name: a language letter, then
# f or m ("bf_emma").
_VOICE_NAME = re.compile(r"^([a-z])([fm])_")
_FILTERS = (("all", N_("All")), ("f", N_("Female")), ("m", N_("Male")), ("own", N_("Your own")))
_FILTER_TIPS = {"all": N_("Show every voice."), "f": N_("Show female voices."), "m": N_("Show male voices."),
                "own": N_("Show the voices you made: Mixes and References.")}


def voice_note(backend, voice) -> str:
    """What a voice's name says about it, in words, "" when it says nothing."""
    if getattr(voice, "is_custom", False):
        return tr("Your own voice")
    match = _VOICE_NAME.match(voice.id)
    if match is None:
        return ""
    language = next((tr(label) for label, code in backend.get_languages() if code == match.group(1)), "")
    gender = tr("female") if match.group(2) == "f" else tr("male")
    return f"{language}, {gender}" if language else gender


def show_voice(combo: QComboBox, voice) -> None:
    """Selects `voice` in a voice list, adding a name the engine doesn't
    have (a deleted Mix, an old project's voice) so it still shows. No voice
    selects nothing."""
    if voice and combo.findText(voice) < 0:
        combo.addItem(voice)
    combo.setCurrentIndex(combo.findText(voice) if voice else -1)


class VoicePage(QWidget):
    """Try voices: every voice of the character's engine, each heard on the
    same line (the character's own last one to start with), and Use for the
    one that fits. The window does the previewing and the edit."""

    hearRequested = Signal(str)  # a voice name
    useRequested = Signal(str)
    doneRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel()
        self.title.setProperty("scopeTitle", True)
        layout.addWidget(self.title)
        layout.addWidget(QLabel(tr("Try voices on this line:")))
        self.sample_edit = QLineEdit()
        self.sample_edit.setMaxLength(PREVIEW_CHARS)
        self.sample_edit.setToolTip(tr("What each voice says when you hear it. Type any line."))
        layout.addWidget(self.sample_edit)
        row = QHBoxLayout()
        self.filter_group = QButtonGroup(self)
        self.filters: dict = {}
        for key, label in _FILTERS:
            button = QToolButton()
            button.setText(tr(label))
            button.setCheckable(True)
            button.setToolTip(tr(_FILTER_TIPS[key]))
            button.clicked.connect(self._apply_filter)
            self.filter_group.addButton(button)
            self.filters[key] = button
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)
        self.list = QListWidget()
        self.list.setToolTip(tr("The voices of this character's engine, for its language."))
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        layout.addWidget(self.list, 1)
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.done_btn = QPushButton(tr("Done"))
        self.done_btn.setToolTip(tr("Back to the character's settings."))
        self.done_btn.clicked.connect(lambda _checked=False: self.doneRequested.emit())
        layout.addWidget(self.done_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self.hear_buttons: dict = {}
        self.use_buttons: dict = {}
        self._kinds: dict = {}

    def show_voices(self, character, backend, voices: list, used_by: dict, sample: str) -> None:
        self.title.setText(tr("Voices for {name}", name=character.name))
        self.sample_edit.setText(sample)
        self.list.clear()
        self.hear_buttons, self.use_buttons, self._kinds = {}, {}, {}
        for voice in voices:
            match = _VOICE_NAME.match(voice.id)
            self._kinds[voice.id] = "own" if voice.is_custom else match.group(2) if match else ""
            notes = [voice_note(backend, voice)]
            others = [name for name in used_by.get(voice.id, []) if name != character.name]
            if others:
                notes.append(tr("used by {names}", names=", ".join(others)))
            self._add_row(voice.id, ", ".join(n for n in notes if n))
        kinds = set(self._kinds.values())
        for key, button in self.filters.items():
            button.setVisible(key == "all" or (key in kinds and len(kinds) > 1))
        self.filters["all"].setChecked(True)
        self._apply_filter()
        self.show_current(character.preset_data.get("voice"))

    def _add_row(self, voice_id: str, note: str) -> None:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(6, 4, 6, 4)
        hear = QToolButton()
        hear.setIcon(icons.icon("play", theme.current().text))
        hear.setToolTip(tr("Hear {voice}", voice=voice_id))
        hear.setAccessibleName(hear.toolTip())
        hear.clicked.connect(lambda _checked=False: self.hearRequested.emit(voice_id))
        layout.addWidget(hear)
        words = QVBoxLayout()
        words.setSpacing(0)
        name = QLabel(voice_id)
        name.setProperty("scopeTitle", True)
        words.addWidget(name)
        if note:
            about = QLabel(note)
            about.setProperty("muted", True)
            words.addWidget(about)
        layout.addLayout(words, 1)
        use = QPushButton(tr("Use"))
        use.setAutoDefault(False)
        use.setToolTip(tr("Make this the character's voice."))
        use.clicked.connect(lambda _checked=False: self.useRequested.emit(voice_id))
        layout.addWidget(use)
        item = QListWidgetItem(self.list)
        item.setData(_ID_ROLE, voice_id)
        item.setSizeHint(QSize(100, max(44, row.sizeHint().height())))
        self.list.setItemWidget(item, row)
        self.hear_buttons[voice_id], self.use_buttons[voice_id] = hear, use

    def show_current(self, voice_id) -> None:
        for name, button in self.use_buttons.items():
            button.setText(tr("In use") if name == voice_id else tr("Use"))
            button.setEnabled(name != voice_id)
        for row in range(self.list.count()):
            if self.list.item(row).data(_ID_ROLE) == voice_id:
                self.list.scrollToItem(self.list.item(row))

    def set_hearing(self, on: bool) -> None:
        for button in self.hear_buttons.values():
            button.setEnabled(not on)

    def _apply_filter(self, _checked: bool = False) -> None:
        wanted = next((key for key, button in self.filters.items() if button.isChecked()), "all")
        for row in range(self.list.count()):
            item = self.list.item(row)
            item.setHidden(wanted != "all" and self._kinds.get(item.data(_ID_ROLE)) != wanted)


class CharactersDialog(QDialog):
    # An edit is one undo step once it has rested this long.
    EDIT_REST_MS = 700

    def __init__(self, app, parent=None):
        super().__init__(parent or app)
        self.app = app
        self.setWindowTitle(tr("Characters"))
        self.resize(780, 640)
        self._current: Character | None = None
        self._loading = False
        self._previewing = False
        # The document whose characters are listed, the current one as the
        # fields show it (`sync`) and as the last undo step left it.
        self._document = None
        self._shown: dict | None = None
        self._baseline: dict | None = None
        self._played_timer = QTimer(self)  # clears "Playing preview." when the sound ends
        self._played_timer.setSingleShot(True)
        self._played_timer.timeout.connect(self._clear_playing_status)
        self._edit_timer = QTimer(self)
        self._edit_timer.setSingleShot(True)
        self._edit_timer.setInterval(self.EDIT_REST_MS)
        self._edit_timer.timeout.connect(self.flush_edits)

        root = QHBoxLayout(self)
        root.addLayout(self._build_list_side(), 2)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_settings_page())
        self.voice_page = VoicePage()
        self.voice_page.hearRequested.connect(self.hear_voice)
        self.voice_page.useRequested.connect(self.voice_combo.setCurrentText)
        self.voice_page.doneRequested.connect(self.close_voice_page)
        self.pages.addWidget(self.voice_page)
        root.addWidget(self.pages, 3)

        # No default button: Qt would make Remove one, and Enter anywhere in
        # the dialog would delete the character.
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)

        self.reload()
        tips.label_rows(self)
        # The menu's Ctrl+Z belongs to the main window. A field with its own
        # typing to undo takes the key first.
        QShortcut(QKeySequence(QKeySequence.StandardKey.Undo), self, self.app.undo)
        QShortcut(QKeySequence(QKeySequence.StandardKey.Redo), self, self.app.redo)
        if hasattr(app, "themeChanged"):
            app.themeChanged.connect(self._on_theme_changed)

    def _on_theme_changed(self) -> None:
        icon = icons.icon("play", theme.current().text)
        for button in (self.preview_btn, *self.voice_page.hear_buttons.values()):
            button.setIcon(icon)

    # -- building ----------------------------------------------------------------

    def _build_list_side(self) -> QVBoxLayout:
        left = QVBoxLayout()
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText(tr("Find a character"))
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setToolTip(tr("Show only the characters whose name or voice has this in it."))
        self.search_edit.textChanged.connect(self._filter_list)
        left.addWidget(self.search_edit)
        self.list = QListWidget()
        self.list.setMouseTracking(True)
        self.list.setToolTip(tr("The characters in this project: voice, where each one is stored, and how many clips "
                                "it speaks."))
        self.list.setItemDelegate(CharacterRowDelegate(self.list))
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.currentItemChanged.connect(self._on_current_changed)
        left.addWidget(self.list, 1)

        row = QHBoxLayout()
        # Split button: the face adds a local character, the arrow offers
        # "From library...".
        self.add_btn = QToolButton()
        self.add_btn.setToolTip(tr("Add a new character, or one from the library."))
        self.add_btn.setText(tr("New character"))
        self.add_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.add_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.add_btn.clicked.connect(lambda _checked=False: self.add_character())
        add_menu = QMenu(self.add_btn)
        add_menu.setToolTipsVisible(True)
        self.add_local_action = add_menu.addAction(tr("New local character"))
        self.add_local_action.setToolTip(tr("Add a character that only this project has."))
        self.add_local_action.triggered.connect(lambda _checked=False: self.add_character())
        self.add_library_action = add_menu.addAction(tr("From library..."))
        self.add_library_action.setToolTip(tr("Add characters you keep in the library."))
        self.add_library_action.triggered.connect(lambda _checked=False: self.pick_from_library())
        self.add_btn.setMenu(add_menu)
        row.addWidget(self.add_btn, 1)

        # What you need now and then: share files (plan 40) and keeping what
        # the project carried in (plan 41).
        self.more_btn = QToolButton()
        self.more_btn.setText(tr("More"))
        self.more_btn.setToolTip(tr("Move characters between machines, and keep their voices and FX."))
        self.more_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        more = QMenu(self.more_btn)
        more.setToolTipsVisible(True)
        self.export_action = more.addAction(tr("Export..."))
        self.export_action.setToolTip(tr("Save characters, with their FX and voice files, to a share file for another "
                                         "machine."))
        self.export_action.triggered.connect(lambda _checked=False: self.export_characters())
        self.import_action = more.addAction(tr("Import..."))
        self.import_action.setToolTip(tr("Add the characters, FX and voices in a share file to the library."))
        self.import_action.triggered.connect(lambda _checked=False: self.import_characters())
        more.addSeparator()
        self.save_assets_action = more.addAction(tr("Save Voices and FX to Library"))
        self.save_assets_action.setToolTip(tr("Copy this character's voice files, FX and impulse response that only "
                                              "this project holds into your library, so other projects can use them."))
        self.save_assets_action.triggered.connect(lambda _checked=False: self.save_assets_to_library())
        self.more_btn.setMenu(more)
        row.addWidget(self.more_btn)
        left.addLayout(row)
        return left

    def _build_settings_page(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(6, 0, 0, 0)

        top = QHBoxLayout()
        self.avatar = Avatar()
        top.addWidget(self.avatar)
        names = QVBoxLayout()
        names.setSpacing(2)
        self.name_edit = QLineEdit()
        self.name_edit.setAccessibleName(tr("Name"))
        self.name_edit.setToolTip(tr("The name in this project. The library entry keeps its own."))
        font = QFont(self.name_edit.font())
        font.setPointSizeF(font.pointSizeF() + 4)
        font.setBold(True)
        self.name_edit.setFont(font)
        self.name_edit.textEdited.connect(self._on_name_edited)
        names.addWidget(self.name_edit)
        scope_row = QHBoxLayout()
        self.usage_label = QLabel()
        self.usage_label.setProperty("muted", True)
        self.scope_label = QLabel()
        self.scope_label.setProperty("muted", True)
        self.scope_label.setToolTip(tr("Where this character is stored: in this project only, or in your library for "
                                       "every project."))
        self.rename_in_library_btn = QPushButton(tr("Rename in library"))
        self.rename_in_library_btn.setToolTip(tr("Give the library entry this project's name for the character."))
        self.rename_in_library_btn.clicked.connect(lambda _checked=False: self.rename_in_library())
        scope_row.addWidget(self.usage_label)
        scope_row.addWidget(self.scope_label, 1)
        scope_row.addWidget(self.rename_in_library_btn)
        names.addLayout(scope_row)
        top.addLayout(names, 1)
        outer.addLayout(top)

        hear = QHBoxLayout()
        self.preview_btn = QPushButton(tr("Preview"))
        self.preview_btn.setIcon(icons.icon("play", theme.current().text))
        self.preview_btn.setToolTip(tr("Hear the character as it is now: a line from its last clip, else a sample "
                                       "sentence."))
        self.preview_btn.clicked.connect(lambda _checked=False: self.preview_character())
        hear.addWidget(self.preview_btn)
        # A cloning character's variants: hear one instead of its voice.
        self.preview_variant_combo = QComboBox()
        self.preview_variant_combo.setToolTip(tr("Hear this variant's reference instead of the character's voice."))
        hear.addWidget(self.preview_variant_combo)
        self.preview_status_label = QLabel("")
        self.preview_status_label.setWordWrap(True)
        hear.addWidget(self.preview_status_label, 1)
        outer.addLayout(hear)
        self.app.previewFinished.connect(self._on_preview_finished)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        groups = QVBoxLayout(body)
        groups.setContentsMargins(0, 0, 6, 0)
        groups.addWidget(self._build_voice_group())
        groups.addWidget(self._build_look_group())
        groups.addWidget(self._build_variants_group())
        groups.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        outer.addWidget(self._build_handover())
        foot = QHBoxLayout()
        self.remove_btn = QPushButton(tr("Remove"))
        self.remove_btn.setToolTip(tr("Take this character out of the project. If it has clips, you pick who speaks "
                                      "them."))
        self.remove_btn.clicked.connect(lambda _checked=False: self.remove_current())
        foot.addWidget(self.remove_btn)
        self.promote_btn = QPushButton(tr("Promote to Library"))
        self.promote_btn.setToolTip(tr("Make this character a library entry, shared with every project."))
        self.promote_btn.clicked.connect(lambda _checked=False: self.promote_current())
        foot.addWidget(self.promote_btn)
        # In a subproject (NP3): share a character with the whole book.
        self.promote_project_btn = QPushButton(tr("Promote to Project"))
        self.promote_project_btn.setToolTip(tr("Make this character the top-level project's, shared by every "
                                               "subproject in it."))
        self.promote_project_btn.clicked.connect(lambda _checked=False: self.promote_to_project())
        self.promote_project_btn.hide()
        foot.addWidget(self.promote_project_btn)
        foot.addStretch(1)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.buttons.rejected.connect(self.accept)
        self.buttons.accepted.connect(self.accept)
        foot.addWidget(self.buttons)
        outer.addLayout(foot)
        return page

    def _build_voice_group(self) -> QGroupBox:
        group = QGroupBox(tr("Voice"))
        form = QFormLayout(group)
        # The engine this character generates with (grill V3): each
        # character picks its own; the app keeps every engine in use
        # resident.
        self.engine_combo = ModelCombo(self.app)
        self.engine_combo.setToolTip(tr("The model that speaks this character."))
        self.engine_combo.activated.connect(lambda _i: self._on_engine_picked())
        form.addRow(tr("Model:"), self.engine_combo)

        voice_row = QHBoxLayout()
        self.voice_combo = QComboBox()
        self.voice_combo.setToolTip(tr("The voice this character speaks with. The engine's current language comes "
                                       "first, then its other languages."))
        self.voice_combo.setMaxVisibleItems(20)
        self.voice_combo.currentTextChanged.connect(self._on_voice_changed)
        voice_row.addWidget(self.voice_combo, 1)
        self.try_voices_btn = QPushButton(tr("Try voices..."))
        self.try_voices_btn.setToolTip(tr("Hear every voice of this engine on one of the character's own lines."))
        self.try_voices_btn.clicked.connect(lambda _checked=False: self.open_voice_page())
        voice_row.addWidget(self.try_voices_btn)
        form.addRow(tr("Voice:"), voice_row)

        # Kept per character all along (`ALLOWED_PRESET_KEYS`); Voice & Clip
        # edits the same values in its character scope.
        self.speed_spin = self._spin(0.5, 2.0, 0.05, 2, "x", tr("How fast the voice speaks. 1.0 is its own speed."))
        self.pitch_spin = self._spin(-12, 12, 1, 1, tr(" st"), tr("Raise or lower the voice, in semitones."))
        self.volume_spin = self._spin(0.1, 2.0, 0.1, 2, "",
                                      tr("How loud the voice is. 1.00 leaves it as it was generated."))
        self.speed_label = QLabel(tr("Speed:"))
        form.addRow(self.speed_label, self.speed_spin)
        form.addRow(tr("Pitch:"), self.pitch_spin)
        form.addRow(tr("Volume:"), self.volume_spin)
        self._spins = {"speed": self.speed_spin, "pitch": self.pitch_spin, "volume": self.volume_spin}
        for key, spin in self._spins.items():
            spin.valueChanged.connect(lambda value, k=key: self._on_number_changed(k, value))
        return group

    @staticmethod
    def _spin(low, high, step, decimals, suffix, tip) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setSuffix(suffix)
        spin.setToolTip(tip)
        return spin

    def _build_look_group(self) -> QGroupBox:
        group = QGroupBox(tr("FX and color"))
        form = QFormLayout(group)
        self.fx_combo = QComboBox()
        self.fx_combo.setToolTip(tr("The FX on this character's clips. A clip's own FX replace it."))
        self.fx_combo.addItem(tr(_FX_NONE))
        for name in list_fx_preset_names(self.app.project_dir):
            self.fx_combo.addItem(name)
        self.fx_combo.currentTextChanged.connect(self._on_fx_changed)
        form.addRow(tr("FX:"), self.fx_combo)

        swatches = QHBoxLayout()
        swatches.setSpacing(5)
        self.swatches: dict = {}
        for color in DEFAULT_HIGHLIGHT_PALETTE:
            swatch = QToolButton()
            swatch.setFixedSize(26, 26)
            swatch.setCheckable(True)
            swatch.setToolTip(tr("Mark this character's text and clips with this color."))
            swatch.setAccessibleName(color)
            swatch.setStyleSheet(f"QToolButton {{ background: {color}; border: 2px solid transparent; border-radius: 13px; "
                                 f"padding: 0; min-height: 0; }} QToolButton:checked, QToolButton:focus {{ border-color: "
                                 f"{theme.current().text}; }}")
            swatch.clicked.connect(lambda _checked=False, c=color: self.set_color(c))
            self.swatches[color] = swatch
            swatches.addWidget(swatch)
        swatches.addSpacing(6)
        self.color_btn = QPushButton()
        self.color_btn.setToolTip(tr("Pick the color that marks this character's text and clips."))
        self.color_btn.setAccessibleName(tr("Pick a color"))
        self.color_btn.setFixedWidth(34)
        self.color_btn.clicked.connect(self._pick_color)
        self.color_edit = QLineEdit()
        self.color_edit.setToolTip(tr("The highlight color as #rrggbb."))
        self.color_edit.setPlaceholderText("#rrggbb")
        self.color_edit.setMaximumWidth(90)
        self.color_edit.editingFinished.connect(self._on_color_edited)
        swatches.addWidget(self.color_btn)
        swatches.addWidget(self.color_edit)
        swatches.addStretch(1)
        form.addRow(tr("Color:"), swatches)
        return group

    def _build_variants_group(self) -> QGroupBox:
        self.variants_box = QGroupBox(tr("Variants"))
        layout = QVBoxLayout(self.variants_box)
        layout.setContentsMargins(0, 4, 0, 0)
        self.variants_table = QTableWidget(0, 2)
        self.variants_table.setMinimumHeight(110)
        self.variants_table.setToolTip(tr("Named References for other ways this character speaks, such as a "
                                          "whisper. A clip picks one by name."))
        self.variants_table.setHorizontalHeaderLabels([tr("Variant"), tr("Reference")])
        self.variants_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.variants_table.verticalHeader().setVisible(False)
        self.variants_table.itemChanged.connect(lambda _item: self._commit_variants())
        layout.addWidget(self.variants_table)
        buttons = QHBoxLayout()
        self.add_variant_btn = QPushButton(tr("Add variant"))
        self.add_variant_btn.setToolTip(tr("Add a row for another variant."))
        self.add_variant_btn.clicked.connect(lambda _checked=False: self.add_variant())
        self.remove_variant_btn = QPushButton(tr("Remove variant"))
        self.remove_variant_btn.setToolTip(tr("Remove the selected variant."))
        self.remove_variant_btn.clicked.connect(lambda _checked=False: self.remove_variant())
        buttons.addWidget(self.add_variant_btn)
        buttons.addWidget(self.remove_variant_btn)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        return self.variants_box

    def _build_handover(self) -> QFrame:
        """Shown by Remove for a character that still has clips."""
        self.handover = QFrame()
        self.handover.setObjectName("handover")
        layout = QVBoxLayout(self.handover)
        self.handover_label = QLabel()
        self.handover_label.setWordWrap(True)
        layout.addWidget(self.handover_label)
        row = QHBoxLayout()
        layout.addLayout(row)
        self.handover_combo = QComboBox()
        self.handover_combo.setToolTip(tr("Who speaks these clips from now on."))
        row.addWidget(self.handover_combo, 1)
        self.handover_btn = QPushButton(tr("Move and remove"))
        self.handover_btn.setToolTip(tr("Give the clips to this character and remove the other one, as one undo step."))
        self.handover_btn.clicked.connect(lambda _checked=False: self.hand_over_and_remove())
        row.addWidget(self.handover_btn)
        self.keep_btn = QPushButton(tr("Keep"))
        self.keep_btn.setToolTip(tr("Leave the character in the project."))
        self.keep_btn.clicked.connect(lambda _checked=False: self.handover.hide())
        row.addWidget(self.keep_btn)
        self.handover.hide()
        return self.handover

    # -- list ------------------------------------------------------------------

    @property
    def library(self):
        return self.app.character_library

    def scope_of(self, character: Character) -> str:
        return _SCOPE_LABELS[self.app.character_scope(character)]

    def _in_subproject(self) -> bool:
        focus = getattr(self.app, "focus", None)
        return focus is not None and focus.parent_id is not None

    def _clip_counts(self) -> dict:
        return Counter(clip.character_id for clip in self.app.document.clips)

    def _fill_row(self, item: QListWidgetItem, character: Character, counts: dict) -> None:
        for role, value in ((Qt.ItemDataRole.DisplayRole, character.name), (_SCOPE_ROLE, self.scope_of(character)),
                            (_COLOR_ROLE, character.highlight_color), (_COUNT_ROLE, counts.get(character.id, 0)),
                            (_VOICE_ROLE, character.preset_data.get("voice") or "")):
            if item.data(role) != value:
                item.setData(role, value)

    def reload(self) -> None:
        """Lists the open document's characters again, on the one that was
        selected if it is still there."""
        self.flush_edits()
        keep = self._current.id if self._current is not None else None
        self._document = self.app.document
        counts = self._clip_counts()
        self._loading = True
        try:
            self.list.clear()
            for character in self._document.characters:
                item = QListWidgetItem()
                item.setData(_ID_ROLE, character.id)
                self._fill_row(item, character, counts)
                self.list.addItem(item)
        finally:
            self._loading = False
        self._filter_list()
        if not self.select_character(keep):
            if self.list.count():
                self.list.setCurrentRow(0)
                self._on_current_changed(self.list.currentItem(), None)
            else:
                self._show(None)

    def _filter_list(self, _text: str = "") -> None:
        wanted = self.search_edit.text().strip().casefold()
        for row in range(self.list.count()):
            item = self.list.item(row)
            found = f"{item.text()} {item.data(_VOICE_ROLE)}".casefold()
            item.setHidden(bool(wanted) and wanted not in found)

    def select_character(self, character_id) -> bool:
        """Shows this character's settings. False when the list lacks it."""
        for row in range(self.list.count()):
            item = self.list.item(row)
            if item.data(_ID_ROLE) == character_id:
                if item.isHidden():
                    self.search_edit.clear()
                if self.list.currentRow() == row:
                    if self._current is None or self._current.id != character_id:
                        self._on_current_changed(item, None)
                else:
                    self.list.setCurrentRow(row)
                return True
        return False

    def _select(self, character: Character) -> None:
        self.select_character(character.id)

    def sync(self) -> None:
        """The transcript, an undo or a switch to another project may have
        changed what this window shows. The app calls it after every such
        change; fields the user is editing here already match and stay."""
        if self._loading:
            return
        document = self.app.document
        listed = [self.list.item(row).data(_ID_ROLE) for row in range(self.list.count())]
        if document is not self._document or listed != [c.id for c in document.characters]:
            self.reload()
            return
        counts = self._clip_counts()
        for row, character in enumerate(document.characters):
            self._fill_row(self.list.item(row), character, counts)
        if self._current is not None:
            self._show_usage(self._current)
            now = CharacterFieldsCommand.snapshot(self._current)
            if now != self._shown:
                if not self._edit_timer.isActive():
                    self._baseline = now
                self._show(self._current, keep_page=True)

    # -- one undo step per edit ------------------------------------------------

    def flush_edits(self) -> None:
        """Puts what changed since the last step on the undo stack. Every
        edit has already happened (the text and the timeline follow as you
        type); this is what makes Ctrl+Z take it back."""
        self._edit_timer.stop()
        character, before = self._current, self._baseline
        if character is None or before is None or self._document is None:
            return
        after = CharacterFieldsCommand.snapshot(character)
        self._baseline = self._shown = after
        if after == before or after["backend_id"] != before["backend_id"] \
                or self._document.get_character(character.id) is not character:
            return
        self._document.undo_stack.push(CharacterFieldsCommand(character.id, before, after))
        self.app.reload_selection_docks()

    def done(self, result: int) -> None:
        """Every way of closing the window ends here."""
        self.flush_edits()
        self._played_timer.stop()
        super().done(result)

    def _on_current_changed(self, current, _previous) -> None:
        if self._loading:
            return
        self.flush_edits()
        cid = current.data(_ID_ROLE) if current is not None else None
        self._show(self.app.document.get_character(cid) if cid else None)

    def _show_usage(self, character: Character) -> None:
        count = sum(1 for clip in self.app.document.clips if clip.character_id == character.id)
        self.usage_label.setText(ntr("{n} clip", "{n} clips", count) + ",")

    def _show_scope(self, character: Character | None) -> None:
        scope = self.scope_of(character) if character is not None else ""
        self.scope_label.setText(tr(scope))
        self.promote_btn.setEnabled(scope in (SCOPE_LOCAL, SCOPE_PROJECT))
        self.promote_project_btn.setVisible(self._in_subproject())
        self.promote_project_btn.setEnabled(self._in_subproject() and scope == SCOPE_LOCAL)
        self.rename_in_library_btn.setEnabled(scope == SCOPE_GLOBAL)
        self.rename_in_library_btn.setVisible(scope == SCOPE_GLOBAL)
        item = self.list.currentItem()
        if item is not None and character is not None:
            item.setData(_SCOPE_ROLE, scope)

    def _show(self, character: Character | None, keep_page: bool = False) -> None:
        self._current = character
        self._loading = True
        try:
            self.handover.hide()
            enabled = character is not None
            for w in (self.name_edit, self.color_btn, self.color_edit, self.engine_combo, self.voice_combo,
                      self.fx_combo, self.remove_btn, self.try_voices_btn, *self._spins.values(),
                      *self.swatches.values()):
                w.setEnabled(enabled)
            self.preview_btn.setEnabled(enabled and not self._previewing)
            self._show_scope(character)
            if character is None:
                self._shown = self._baseline = None
                self.name_edit.clear()
                self.color_edit.clear()
                self.color_btn.setStyleSheet("")
                self.usage_label.clear()
                self.avatar.show_character("", None)
                self.variants_box.hide()
                self._fill_preview_variants(None)
                self.pages.setCurrentIndex(0)
                return
            if self.name_edit.text() != character.name:
                self.name_edit.setText(character.name)
            self._show_usage(character)
            self._set_color_widgets(character.highlight_color)
            self._fill_engines(character)
            self._fill_voices(character)
            show_voice(self.voice_combo, character.preset_data.get("voice"))
            self._fill_numbers(character)
            fx = character.preset_data.get("fx_preset") or tr(_FX_NONE)
            if fx == "Select FX Preset...":
                fx = tr(_FX_NONE)
            if self.fx_combo.findText(fx) < 0:
                self.fx_combo.addItem(fx)
            self.fx_combo.setCurrentText(fx)
            self._fill_variants(character)
            self._fill_preview_variants(character)
            self._shown = CharacterFieldsCommand.snapshot(character)
            if not keep_page or self._baseline is None:
                self._baseline = self._shown
        finally:
            self._loading = False
        if self.pages.currentIndex() == 1:
            if keep_page:
                self.voice_page.show_current(character.preset_data.get("voice"))
            else:
                self.open_voice_page()

    def _fill_engines(self, character) -> None:
        self.engine_combo.fill(self.app.engine_choices(), character.backend_id or DEFAULT_ENGINE_ID)

    def _fill_numbers(self, character) -> None:
        """Speed, pitch and volume; one the character doesn't set shows the
        app's default. Speed is hidden for an engine that has none."""
        schema = self.app.backend_for_character(character).get_config_schema()
        speed = next((f for f in schema if f.key == "speed"), None)
        self.speed_label.setVisible(speed is not None)
        self.speed_spin.setVisible(speed is not None)
        if speed is not None and speed.min is not None and speed.max is not None:
            self.speed_spin.setRange(speed.min, speed.max)
        for key, default in (("speed", 1.0), ("pitch", 0.0), ("volume", 1.0)):
            value = character.preset_data.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                value = self.app.settings.get(key, default)
            self._spins[key].setValue(float(value))

    # -- trying voices -----------------------------------------------------------

    def open_voice_page(self) -> None:
        """The voice list in place of the settings, each voice on one line."""
        character = self._current
        if character is None:
            return
        backend = self.app.backend_for_character(character)
        used_by: dict = {}
        for other in self.app.document.characters:
            if other.backend_id == character.backend_id:
                used_by.setdefault(other.preset_data.get("voice"), []).append(other.name)
        voices = [] if isinstance(backend, MissingBackend) else backend.get_voices(
            self.app.character_lang_code(character))
        self.voice_page.show_voices(character, backend, voices, used_by, self.preview_sample(character))
        self.voice_page.set_hearing(self._previewing)
        self.pages.setCurrentIndex(1)

    def close_voice_page(self) -> None:
        self.pages.setCurrentIndex(0)

    def hear_voice(self, voice: str) -> bool:
        """Speaks the page's line as the character with `voice`."""
        if self._current is None:
            return False
        speaker = copy.copy(self._current)
        speaker.preset_data = {**self._current.preset_data, "voice": voice}
        return self._speak(speaker, self.voice_page.sample_edit.text().strip() or self.preview_sample(self._current))

    # -- variants (cloning backends) ---------------------------------------------

    def _supports_variants(self, character) -> bool:
        backend = self.app._backend_for(character.backend_id or DEFAULT_ENGINE_ID) if character is not None else None
        return bool(backend is not None and getattr(backend.capabilities, "supports_voice_cloning", False))

    def _reference_combo(self, value: str) -> QComboBox:
        combo = QComboBox()
        combo.setToolTip(tr("The Reference this variant speaks with."))
        combo.setMaxVisibleItems(20)
        self._list_voices(combo, self._current)
        show_voice(combo, value)
        combo.currentTextChanged.connect(lambda _t: self._commit_variants())
        return combo

    def _fill_variants(self, character) -> None:
        shown = self._supports_variants(character)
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
        if character is None:
            return False
        speaker = character
        variant = self.preview_variant_combo.currentData() or ""
        reference = (character.variants or {}).get(variant) if variant else None
        if reference:
            # A copy for this one call, so the character itself is untouched.
            speaker = copy.copy(character)
            speaker.preset_data = {**character.preset_data, "voice": reference}
        return self._speak(speaker, self.preview_sample(character))

    def _say(self, text: str) -> None:
        """How the preview is going, on both pages."""
        self.preview_status_label.setText(text)
        self.voice_page.status_label.setText(text)

    def _speak(self, speaker, text: str) -> bool:
        if self._previewing:
            return False
        backend = self.app.backend_for_character(speaker)
        if isinstance(backend, MissingBackend):
            self._say(tr("{message}: nothing to preview with.", message=backend.message))
            return False
        self._set_previewing(True)
        self._say(tr("Generating preview..."))
        if not self.app.preview_text(text, character=speaker):
            self._set_previewing(False)
            self._say(tr("Nothing to preview with yet."))
            return False
        return True

    def _set_previewing(self, on: bool) -> None:
        self._previewing = on
        self.preview_btn.setEnabled(not on and self._current is not None)
        self.voice_page.set_hearing(on)

    def _on_preview_finished(self, success: bool, payload: str) -> None:
        if not self._previewing:
            return
        self._set_previewing(False)
        self._say(tr("Playing preview.") if success else payload)
        if success:
            self._played_timer.start(int(playback.duration_s(payload) * 1000))

    def _clear_playing_status(self) -> None:
        if self.preview_status_label.text() == tr("Playing preview."):
            self._say("")

    def _set_color_widgets(self, color: str) -> None:
        self.color_edit.setText(color)
        self.color_btn.setStyleSheet(f"background-color: {color};")
        for value, swatch in self.swatches.items():
            swatch.setChecked(value.lower() == color.lower())
        self.avatar.show_character(self._current.name if self._current is not None else "", color)

    # -- edits -------------------------------------------------------------------

    def _on_name_edited(self, text: str) -> None:
        if self._loading or self._current is None:
            return
        self._current.name = text
        self.avatar.show_character(text, self._current.highlight_color)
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
        self._changed()

    def refresh_voices(self) -> None:
        """A voice editor saved or deleted a voice: relist the current
        character's voices, keeping its choice."""
        if self._current is not None:
            self._show(self._current)

    def _fill_voices(self, character) -> None:
        """The voice list of the character's own engine."""
        self.voice_combo.clear()
        self._list_voices(self.voice_combo, character)

    def _list_voices(self, combo: QComboBox, character) -> None:
        """Every voice of the character's engine: the ones for the language
        it speaks and the user's own, then, after a line, the other
        languages'. Picking one is the only way in, so none is left out."""
        backend = self.app.backend_for_character(character)
        first = core_engines.voice_names(backend, self.app.character_lang_code(character))
        combo.addItems(first)
        rest = [name for name in core_engines.voice_names(backend, None) if name not in first]
        if first and rest:
            combo.insertSeparator(combo.count())
        combo.addItems(rest)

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
        self.flush_edits()
        ok = self.app.set_character_engine(character, engine_id, parent=self)
        self._show(character)
        return ok

    def _on_voice_changed(self, text: str) -> None:
        if self._loading or self._current is None:
            return
        if text:
            self._current.preset_data["voice"] = text
        else:
            self._current.preset_data.pop("voice", None)
        self.voice_page.show_current(text)
        self._changed()

    def _on_number_changed(self, key: str, value: float) -> None:
        if self._loading or self._current is None:
            return
        self._current.preset_data[key] = round(float(value), 3)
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
        """A new local character (`app.add_character`), ready to be named."""
        character = self.app.add_character()
        self.reload()
        self.select_character(character.id)
        self.close_voice_page()
        self.name_edit.setFocus()
        self.name_edit.selectAll()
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
        """Remove. A character with clips asks first who speaks them
        (`hand_over_and_remove`)."""
        character = self._current
        if character is None:
            return
        document = self.app.document
        count = sum(1 for clip in document.clips if clip.character_id == character.id)
        if not count:
            self._remove(character, None)
            return
        others = [c for c in document.characters if c is not character]
        if not others:
            QMessageBox.warning(self, tr("In use"),
                                ntr("{name} speaks {n} clip. Add another character to take it over first.",
                                    "{name} speaks {n} clips. Add another character to take them over first.", count,
                                    name=character.name))
            return
        self.handover_label.setText(ntr("{name} speaks {n} clip. Who takes it over?",
                                        "{name} speaks {n} clips. Who takes them over?", count, name=character.name))
        self.handover_combo.clear()
        for other in others:
            self.handover_combo.addItem(color_dot(other.highlight_color), other.name, other.id)
        self.handover.show()

    def hand_over_and_remove(self) -> None:
        if self._current is not None and self.handover_combo.currentData():
            self._remove(self._current, self.handover_combo.currentData())

    def _remove(self, character: Character, new_character_id) -> None:
        self.flush_edits()
        self._current = self._baseline = self._shown = None
        self.app.document.undo_stack.push(RemoveCharacterCommand(character.id, new_character_id))
        self.reload()
        if new_character_id:
            self.select_character(new_character_id)
        self.app.commit_character_edit(None, write_through=False)
        self.app.set_status(tr("Removed {name}. Undo brings it back.", name=character.name))

    def _changed(self, write_through: bool = True) -> None:
        """After an edit: `app.commit_character_edit` writes a linked
        character through to its library entry (WF5) and refreshes."""
        self._shown = CharacterFieldsCommand.snapshot(self._current) if self._current is not None else None
        self._edit_timer.start()
        # The settings are a dict changed in place, which moves no counter.
        self.app.document.touch()
        self.app.commit_character_edit(self._current, write_through=write_through)
