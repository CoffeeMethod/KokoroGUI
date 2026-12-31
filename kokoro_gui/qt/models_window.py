"""Options > Models: every model this install knows, one window beside the
main one (grill PG41).

Left, the models in three groups: favorites, which the pickers offer first
(`qt/model_picker.py`), the others, and the hidden ones, which only this
window lists. A click on a star, or the Favorite and Hide buttons, moves one
(`app.set_model_state`, stored in the app settings, never in a project).

Right, the selected one: what it is (its `ModelInfo`, `engines/catalog.py`),
how to install it when it isn't, the characters that speak with it in the open
projects and the library, and `ComparePanel`.

A new model needs nothing here. It shows up once the catalog has an entry for
it, or a plugin registers it.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QPointF, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QPlainTextEdit, QPushButton, QScrollArea, QStyle, QStyledItemDelegate, QVBoxLayout, QWidget,
)

from kokoro_gui.core import model_prefs
from kokoro_gui.engines import registry
from kokoro_gui.i18n import N_, tr
from kokoro_gui.qt import theme, tips
from kokoro_gui.qt.characters_dialog import (
    _COLOR_ROLE, _COUNT_ROLE, _ID_ROLE, _SCOPE_ROLE, _VOICE_ROLE, CharacterRowDelegate,
)
from kokoro_gui.qt.model_compare import ComparePanel
from kokoro_gui.qt.scope_target import muted_label

_KIND_ROLE = 0x0105
_STATE_ROLE = 0x0106

_GROUPS = ((model_prefs.FAVORITE, N_("Favorites")), (model_prefs.MORE, N_("More models")),
           (model_prefs.HIDDEN, N_("Hidden")))
_WHERE = {model_prefs.FAVORITE: N_("Shown first"), model_prefs.MORE: N_("Under More models"),
          model_prefs.HIDDEN: N_("Hidden")}

# Star outline on a 16 px square.
_STAR = ((8, 1.6), (10, 5.7), (14.4, 6.3), (11.2, 9.4), (12, 13.8), (8, 11.7), (4, 13.8), (4.8, 9.4), (1.6, 6.3),
         (6, 5.7))


def voices_text(info) -> str:
    """How a model gets its voices, short, for the list and the search."""
    if info.clones and info.builtin_voices:
        return tr("Own voices, cloning")
    if info.clones:
        return tr("Cloning")
    return tr("Own voices") if info.builtin_voices else ""


@dataclass(frozen=True)
class Speaker:
    """A character that speaks with a model, and where it was found."""
    id: str
    name: str
    voice: str
    color: str
    place: str
    clips: int
    here: bool  # in the project on screen, so the Characters window can show it


def speakers_by_engine(app) -> dict:
    """`{engine id: [Speaker, ...]}`: the open projects' characters, the one
    on screen first, then the library's. One linked in several places is
    listed once."""
    out: dict = {}
    seen = set()

    def add(character, place, clips, here):
        key = character.library_id or character.id
        if key in seen:
            return
        seen.add(key)
        out.setdefault(character.backend_id or registry.DEFAULT_ENGINE_ID, []).append(Speaker(
            character.id, character.name, (character.preset_data or {}).get("voice") or "",
            character.highlight_color, place, clips, here))

    projects = sorted(app.open_projects(), key=lambda p: p.document is not app.document)
    for project in projects:
        here = project.document is app.document
        counts = Counter(clip.character_id for clip in project.document.clips)
        for character in project.document.characters:
            add(character, tr("This project") if here else project.title(), counts.get(character.id, 0), here)
    for character in app.character_library.list():
        add(character, tr("Library"), 0, False)
    return out


class ModelRowDelegate(QStyledItemDelegate):
    """A model on one line: its star, name, how it gets its voices, and how
    many characters use it. A click on the star is `starClicked`."""

    starClicked = Signal(str)
    ROW_PX, STAR_PX = 34, 30

    def sizeHint(self, option, index) -> QSize:  # noqa: N802 (Qt override)
        return QSize(200, self.ROW_PX if index.data(_ID_ROLE) else 28)

    def paint(self, painter, option, index) -> None:  # noqa: N802 (Qt override)
        pal = theme.current()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        row = QRect(option.rect).adjusted(2, 1, -2, -1)
        name = index.data(Qt.ItemDataRole.DisplayRole) or ""
        if not index.data(_ID_ROLE):
            bold = QFont(option.font)
            bold.setBold(True)
            painter.setFont(bold)
            painter.setPen(QColor(pal.text_muted))
            painter.drawText(row.adjusted(8, 0, -8, 0), int(Qt.AlignmentFlag.AlignBottom), name)
            painter.restore()
            return
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        if selected or option.state & QStyle.StateFlag.State_MouseOver:
            back = QColor(pal.accent if selected else pal.hover)
            back.setAlpha(62 if selected else 255)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(back)
            painter.drawRoundedRect(row, 6, 6)
        favorite = index.data(_STATE_ROLE) == model_prefs.FAVORITE
        left, top = row.left() + 8, row.center().y() - 8
        painter.setPen(QPen(QColor(pal.fit_over if favorite else pal.text_muted), 1.3))
        painter.setBrush(QColor(pal.fit_over) if favorite else Qt.BrushStyle.NoBrush)
        painter.drawPolygon(QPolygonF([QPointF(left + x, top + y) for x, y in _STAR]))

        text = row.adjusted(self.STAR_PX, 0, -8, 0)
        middle = int(Qt.AlignmentFlag.AlignVCenter)
        painter.setPen(QColor(pal.text_muted))
        metrics = painter.fontMetrics()
        count = index.data(_COUNT_ROLE) or 0
        if count:
            painter.drawText(text, middle | int(Qt.AlignmentFlag.AlignRight), str(count))
        kind = index.data(_KIND_ROLE) or ""
        beside = text.adjusted(0, 0, -30, 0)
        painter.drawText(beside, middle | int(Qt.AlignmentFlag.AlignRight), kind)
        width = max(1, beside.width() - metrics.horizontalAdvance(kind) - 10)
        hidden = index.data(_STATE_ROLE) == model_prefs.HIDDEN
        painter.setPen(QColor(pal.text_muted if hidden else pal.text))
        painter.drawText(QRect(text.left(), text.top(), width, text.height()), middle,
                         metrics.elidedText(name, Qt.TextElideMode.ElideRight, width))
        painter.restore()

    def editorEvent(self, event, model, option, index) -> bool:  # noqa: N802 (Qt override)
        engine_id = index.data(_ID_ROLE)
        if engine_id and event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                                          QEvent.Type.MouseButtonDblClick) \
                and event.position().x() < option.rect.left() + self.STAR_PX:
            if event.type() == QEvent.Type.MouseButtonRelease:
                self.starClicked.emit(engine_id)
            return True
        return super().editorEvent(event, model, option, index)


class ModelsWindow(QDialog):
    ROWS_SHOWN = 5  # characters before their list scrolls

    def __init__(self, app, parent=None):
        super().__init__(parent or app)
        self.app = app
        self.setWindowTitle(tr("Models"))
        self.resize(900, 640)
        self._current: str | None = None
        self._loading = False
        self._seen = None  # what the lists were last built from

        root = QHBoxLayout(self)
        left = QVBoxLayout()
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText(tr("Find a model"))
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setToolTip(tr("Show only the models with this in their name or description, such as "
                                       "\"cloning\"."))
        self.search_edit.textChanged.connect(lambda _t: self._fill_list())
        left.addWidget(self.search_edit)
        self.list = QListWidget()
        self.list.setMouseTracking(True)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setToolTip(tr("Every model, how it gets its voices, and how many characters use it. "
                                "Click a star to make it a favorite."))
        self.delegate = ModelRowDelegate(self.list)
        self.delegate.starClicked.connect(self.toggle_favorite)
        self.list.setItemDelegate(self.delegate)
        self.list.currentItemChanged.connect(self._on_current_changed)
        left.addWidget(self.list, 1)
        root.addLayout(left, 2)
        root.addWidget(self._build_page(), 3)

        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        tips.label_rows(self)
        if hasattr(app, "themeChanged"):
            app.themeChanged.connect(self.list.viewport().update)
        self.sync()
        self.select_model(app.backend.id)

    # -- building ----------------------------------------------------------------

    def _build_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 0, 8, 0)
        scroll.setWidget(page)

        top = QHBoxLayout()
        self.title = QLabel()
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        font = QFont(self.title.font())
        font.setPointSizeF(font.pointSizeF() + 5)
        font.setBold(True)
        self.title.setFont(font)
        top.addWidget(self.title, 1)
        self.favorite_btn = QPushButton()
        self.favorite_btn.setToolTip(tr("Favorites come first when you pick a character's model."))
        self.favorite_btn.clicked.connect(lambda _checked=False: self.toggle_favorite(self._current))
        top.addWidget(self.favorite_btn)
        self.hide_btn = QPushButton()
        self.hide_btn.setToolTip(tr("A hidden model is only listed here. Characters that use it keep working."))
        self.hide_btn.clicked.connect(lambda _checked=False: self.toggle_hidden(self._current))
        top.addWidget(self.hide_btn)
        layout.addLayout(top)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.facts = QFormLayout()
        self.voices_label, self.languages_label = muted_label(), muted_label()
        self.where_label, self.license_label = muted_label(), muted_label()
        self.link_label = QLabel()
        self.link_label.setOpenExternalLinks(True)
        self.link_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        for text, label in ((tr("Voices:"), self.voices_label), (tr("Languages:"), self.languages_label),
                            (tr("In pickers:"), self.where_label), (tr("License:"), self.license_label),
                            (tr("Page:"), self.link_label)):
            self.facts.addRow(text, label)
        layout.addLayout(self.facts)

        self.install_box = QGroupBox(tr("Not installed"))
        install = QVBoxLayout(self.install_box)
        install.setContentsMargins(0, 4, 0, 0)
        self.reason_label = muted_label()
        install.addWidget(self.reason_label)
        self.install_edit = QPlainTextEdit()
        self.install_edit.setReadOnly(True)
        self.install_edit.setFixedHeight(62)
        self.install_edit.setToolTip(tr("Run this in the app's folder, in its Python environment, then restart the "
                                        "app."))
        install.addWidget(self.install_edit)
        self.copy_btn = QPushButton(tr("Copy"))
        self.copy_btn.setToolTip(tr("Copy the install commands."))
        self.copy_btn.clicked.connect(
            lambda _checked=False: QGuiApplication.clipboard().setText(self.install_edit.toPlainText()))
        install.addWidget(self.copy_btn, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.install_box)

        characters = QGroupBox(tr("Characters on this model"))
        cast = QVBoxLayout(characters)
        cast.setContentsMargins(0, 4, 0, 0)
        self.cast_list = QListWidget()
        self.cast_list.setItemDelegate(CharacterRowDelegate(self.cast_list))
        self.cast_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.cast_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.cast_list.setToolTip(tr("Who speaks with this model, in the open projects and your library. "
                                     "Double-click one in this project to edit it."))
        self.cast_list.itemActivated.connect(self._open_character)
        cast.addWidget(self.cast_list)
        self.empty_label = muted_label(tr("No character uses this model yet."))
        cast.addWidget(self.empty_label)
        layout.addWidget(characters)

        self.compare = ComparePanel(self.app, self)
        layout.addWidget(self.compare)
        layout.addStretch(1)
        return scroll

    # -- the list ------------------------------------------------------------------

    def _matches(self, info, wanted: str) -> bool:
        return wanted in " ".join((info.name, info.label, voices_text(info), tr(info.summary))).casefold()

    def _fill_list(self) -> None:
        wanted = self.search_edit.text().strip().casefold()
        settings = self.app.settings
        infos = {e: registry.get_model_info(e) for e in registry.list_all_engines()}
        infos = {e: info for e, info in infos.items() if self._matches(info, wanted)}
        favorites = [e for e in model_prefs.clean_ids(settings.get(model_prefs.FAVORITES_KEY)) if e in infos]
        rest = sorted((e for e in infos if e not in favorites), key=lambda e: infos[e].label.casefold())
        self._loading = True
        try:
            self.list.clear()
            for state, title in _GROUPS:
                ids = [e for e in (*favorites, *rest) if model_prefs.state_of(settings, e) == state]
                if not ids:
                    continue
                header = QListWidgetItem(tr(title), self.list)
                header.setFlags(Qt.ItemFlag.NoItemFlags)
                for engine_id in ids:
                    info = infos[engine_id]
                    item = QListWidgetItem(info.label, self.list)
                    installed = registry.is_registered(engine_id)
                    for role, value in ((_ID_ROLE, engine_id), (_STATE_ROLE, state),
                                        (_KIND_ROLE, voices_text(info) if installed else tr("Not installed")),
                                        (_COUNT_ROLE, len(self._speakers.get(engine_id, ())))):
                        item.setData(role, value)
                    if engine_id == self._current:
                        self.list.setCurrentItem(item)
        finally:
            self._loading = False

    def select_model(self, engine_id: str) -> bool:
        """Shows this model's page. False for one the list doesn't have."""
        for _attempt in range(2):
            for row in range(self.list.count()):
                if self.list.item(row).data(_ID_ROLE) == engine_id:
                    self.list.setCurrentRow(row)
                    return True
            self.search_edit.clear()
        return False

    def _on_current_changed(self, current, _previous) -> None:
        if self._loading or current is None:
            return
        self._current = current.data(_ID_ROLE)
        self._show_page()

    def toggle_favorite(self, engine_id) -> None:
        self._toggle(engine_id, model_prefs.FAVORITE)

    def toggle_hidden(self, engine_id) -> None:
        self._toggle(engine_id, model_prefs.HIDDEN)

    def _toggle(self, engine_id, state: str) -> None:
        if engine_id:
            now = model_prefs.state_of(self.app.settings, engine_id)
            self.app.set_model_state(engine_id, model_prefs.MORE if now == state else state)

    def sync(self) -> None:
        """Characters, the open projects, the library or the favorites may
        have changed. The app calls it after every such change, also while
        text is typed, so nothing is rebuilt when nothing here is different."""
        app = self.app
        now = (id(app.document), app.character_library.mtime(),
               [repr(app.settings.get(k)) for k in (model_prefs.FAVORITES_KEY, model_prefs.HIDDEN_KEY)],
               [(p.project_id, len(p.document.clips),
                 [(c.id, c.name, c.backend_id, c.highlight_color, repr(c.preset_data), repr(c.variants))
                  for c in p.document.characters]) for p in app.open_projects()])
        if now == self._seen:
            return
        self._seen = now
        self._speakers = speakers_by_engine(app)
        self._fill_list()
        if self._current is not None:
            self._show_page()

    # -- the page ------------------------------------------------------------------

    def _show_page(self) -> None:
        engine_id = self._current
        info = registry.get_model_info(engine_id)
        state = model_prefs.state_of(self.app.settings, engine_id)
        self.title.setText(info.label)
        self.favorite_btn.setText(tr("Remove favorite") if state == model_prefs.FAVORITE else tr("Favorite"))
        self.hide_btn.setText(tr("Show in pickers") if state == model_prefs.HIDDEN else tr("Hide from pickers"))
        self.summary.setText(tr(info.summary) if info.summary else "")
        self.summary.setVisible(bool(info.summary))

        schema = registry.get_config_schema(engine_id)
        languages = [tr(label) for label, _code in
                     next((f.choices for f in schema if f.key == "lang_code"), None) or ()]
        # An address from a plugin is shown only as a plain https link.
        link = info.homepage if info.homepage.startswith("https://") and not set(info.homepage) & set("\"'<> ") else ""
        for label, text in ((self.voices_label, voices_text(info)), (self.languages_label, ", ".join(languages)),
                            (self.where_label, tr(_WHERE[state])), (self.license_label, info.license)):
            label.setText(text)
            self.facts.setRowVisible(label, bool(text))
        self.link_label.setText(f'<a href="{link}">{link.removeprefix("https://")}</a>' if link else "")
        self.facts.setRowVisible(self.link_label, bool(link))

        installed = registry.is_registered(engine_id)
        self.install_box.setVisible(not installed)
        self.reason_label.setText(registry.unavailable_reason(engine_id) or "")
        self.install_edit.setPlainText(info.install)
        self.install_edit.setVisible(bool(info.install))
        self.copy_btn.setVisible(bool(info.install))
        self._fill_cast(self._speakers.get(engine_id, []))
        self.compare.show_model(engine_id)

    def _fill_cast(self, speakers) -> None:
        self.cast_list.clear()
        for speaker in speakers:
            item = QListWidgetItem(speaker.name, self.cast_list)
            for role, value in ((_ID_ROLE, speaker.id if speaker.here else None), (_SCOPE_ROLE, speaker.place),
                                (_COLOR_ROLE, speaker.color), (_COUNT_ROLE, speaker.clips),
                                (_VOICE_ROLE, speaker.voice)):
                item.setData(role, value)
        self.cast_list.setVisible(bool(speakers))
        self.empty_label.setVisible(not speakers)
        self.cast_list.setFixedHeight(min(len(speakers), self.ROWS_SHOWN) * CharacterRowDelegate.ROW_PX + 6)

    def _open_character(self, item) -> None:
        character_id = item.data(_ID_ROLE)
        if character_id:
            self.app.open_characters_dialog(character_id)

    def done(self, result: int) -> None:
        """Every way of closing the window ends here."""
        self.compare.close_down()
        super().done(result)
