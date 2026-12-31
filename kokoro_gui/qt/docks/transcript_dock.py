"""Transcript dock: the panel a user stares at most (top-left of the 2x2
grid, Claude/PLAN_ui_shell_redesign.md section 2). Replaces the old
`GenerationDock` ("Generate Audio"), whose Input Source tabs, file-path row,
legacy preset row and Auto-Split row all moved out: Load File is File >
Import Text, the legacy `presets/*.json` combo is gone (Characters replaced
it), auto-split is an option on the Transport dock's Generate menu.

What's left is a header row with two combos above the editor:

- Character: reflects the run under the caret (or the selection's first
  run); changing it assigns that character to the selection, or to the
  caret's whole clip when nothing is selected, or to the caret's line for
  untagged text. "Manage characters..." at the bottom opens the Edit >
  Characters dialog.
- FX: lists `presets/fx/*.json` plus "(none)" and "Edit in FX tab...".
  Changing it sets the caret clip's `fx_override` (resolved values) and
  records the preset name in `clip.overrides["fx_preset"]` through
  `SetClipFxCommand`, so the choice is undoable and the gutter can name it.
- Variant: shown only when the caret clip's character has variants
  (`Character.variants`, a cloning backend's alternate references). Sets
  `clip.overrides["variant"]` through `SetFieldCommand`; "(default)" clears
  it.

"Characters..." at the right opens the same window as the Character combo's
last entry. Colors and Click moves timeline switch the Options menu's entries
of those names. An empty transcript shows a line under the header with a link to
File > Import Text (`empty_state`).
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDockWidget, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)

from kokoro_gui.daw.undo import CompositeCommand, SetClipFxCommand, SetFieldCommand
from kokoro_gui.engine import presets
from kokoro_gui.engine.presets import filter_fx_preset_values
from kokoro_gui.i18n import N_, tr
from kokoro_gui.qt.empty_state import EmptyState
from kokoro_gui.qt.find_bar import FindBar
from kokoro_gui.qt.fx_presets import list_fx_preset_names
from kokoro_gui.qt.speaker_tools import color_dot
from kokoro_gui.qt.transcript_editor import TranscriptEditor, clip_fx_name, own_settings

FX_NONE_LABEL = N_("(none)")
FX_EDIT_LABEL = N_("Edit in FX tab...")
CHARACTER_MANAGE_LABEL = N_("Manage characters...")
_MIXED_LABEL = N_("(mixed)")
NO_CHARACTER_LABEL = N_("(no character)")
VARIANT_DEFAULT_LABEL = N_("(default)")
FX_TIP = N_("The FX of the caret's clip.")
FX_NO_CLIP_TIP = N_("Put the caret in a clip to pick its FX.")
EMPTY_TEXT = N_('The transcript is empty. Type or paste text here, or <a href="import">import a text file</a>.')


class TranscriptDock(QDockWidget):
    def __init__(self, app, parent=None):
        super().__init__(tr("Transcript"), parent)
        self.setObjectName("dock_transcript")
        self.app = app
        self._syncing = False

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Phase 4 (NP1): shown while the transcript shows a subproject the
        # timeline isn't in.
        self.scope_bar = QWidget()
        scope_layout = QHBoxLayout(self.scope_bar)
        scope_layout.setContentsMargins(0, 0, 0, 0)
        self.scope_label = QLabel()
        self.scope_back_btn = QPushButton(tr("Back"))
        self.scope_back_btn.setToolTip(tr("Show the project the timeline is in."))
        self.scope_back_btn.clicked.connect(lambda: self.app.set_focus(self.app.level))
        scope_layout.addWidget(self.scope_label, 1)
        scope_layout.addWidget(self.scope_back_btn)
        self.scope_bar.hide()
        layout.addWidget(self.scope_bar)

        self.toolbar = QFrame()
        self.toolbar.setObjectName("transcript_toolbar")
        header = QHBoxLayout(self.toolbar)
        header.setContentsMargins(8, 3, 8, 3)
        header.setSpacing(4)
        self.character_combo = QComboBox()
        self.character_combo.setAccessibleName(tr("Character"))
        self.character_combo.setMinimumWidth(110)
        self.character_combo.setMaximumWidth(260)
        self.character_combo.setToolTip(tr("The character of the selected text, else of the caret's clip, else of its "
                                           "line. Picking one assigns it."))
        header.addWidget(self.character_combo, 2)
        self.manage_btn = QToolButton()
        self.manage_btn.setText(tr("Characters..."))
        self.manage_btn.setAutoRaise(True)
        self.manage_btn.setToolTip(tr("Add, edit and remove characters (Edit > Characters)"))
        self.manage_btn.setAccessibleName(tr("Manage characters"))
        self.manage_btn.clicked.connect(lambda _checked=False: self.app.open_characters_dialog())
        header.addWidget(QLabel(tr("FX:")))
        self.fx_combo = QComboBox()
        self.fx_combo.setMinimumWidth(90)
        header.addWidget(self.fx_combo, 1)
        self.variant_label = QLabel(tr("Variant:"))
        self.variant_combo = QComboBox()
        self.variant_combo.setToolTip(tr("Which of the character's variants speaks this clip."))
        self.variant_combo.setMinimumWidth(90)
        header.addWidget(self.variant_label)
        header.addWidget(self.variant_combo, 1)
        header.addStretch(1)
        # The two page options, as buttons for the Options menu's entries.
        self.colors_btn = self._option_button(tr("Colors"), self.app.transcript_colors_action)
        self.click_seeks_btn = self._option_button(tr("Click moves timeline"), self.app.click_seeks_action)
        header.addWidget(self.colors_btn)
        header.addWidget(self.click_seeks_btn)
        header.addWidget(self.manage_btn)
        layout.addWidget(self.toolbar)

        self.empty_state = EmptyState({"import": lambda: self.app.import_text_action.trigger()})
        layout.addWidget(self.empty_state)

        self.editor = TranscriptEditor(self.app)
        layout.addWidget(self.editor, 1)
        self.editor.textChanged.connect(self.refresh_empty_state)
        self.refresh_empty_state()

        # Edit > Find / Find and Replace (plan 34); hidden until asked for.
        self.find_bar = FindBar(self.app, self.editor)
        layout.addWidget(self.find_bar)

        # Transcript details (grill TE10): one line on the caret's clip,
        # shown while details and Clip info are on.
        self.info_strip = QLabel()
        self.info_strip.setProperty("muted", True)
        self.info_strip.setTextFormat(Qt.TextFormat.PlainText)
        self.info_strip.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.info_strip.hide()
        layout.addWidget(self.info_strip)
        self.setWidget(content)

        self.refresh_character_choices()
        self.refresh_fx_choices()
        self.character_combo.activated.connect(self._on_character_activated)
        self.fx_combo.activated.connect(self._on_fx_activated)
        self.variant_combo.activated.connect(self._on_variant_activated)
        self.editor.cursorPositionChanged.connect(self.sync_header)
        self.app.selection.changed.connect(self.sync_header)

    @staticmethod
    def _option_button(text: str, action) -> QToolButton:
        """A button that shows and switches a checkable menu entry."""
        button = QToolButton()
        button.setText(text)
        button.setAutoRaise(True)
        button.setCheckable(True)
        button.setChecked(action.isChecked())
        button.setToolTip(action.toolTip())
        button.toggled.connect(action.setChecked)
        action.toggled.connect(button.setChecked)
        return button

    def refresh_empty_state(self) -> None:
        self.empty_state.show_message(tr(EMPTY_TEXT) if self.editor.document().isEmpty() else "")

    def show_find(self, replace: bool = False) -> None:
        """Edit > Find or Find and Replace: shows the dock and opens the bar."""
        self.show()
        self.raise_()
        self.find_bar.open(replace=replace)

    def find_step(self, forward: bool = True) -> None:
        """F3 and Shift+F3; a closed bar opens first."""
        if not self.find_bar.is_open():
            self.show_find()
        self.find_bar.find_next() if forward else self.find_bar.find_previous()

    def refresh_scope(self) -> None:
        """The subproject bar: its title and a way back to the level."""
        text = self.app.scope_text() if hasattr(self.app, "scope_text") else None
        self.scope_bar.setVisible(bool(text))
        if text:
            self.scope_label.setText(text)
            self.scope_back_btn.setText(tr("Back to {title}", title=self.app.level.title()))
        self.find_bar.on_busy_changed()
        self.sync_header()

    # -- combo contents ----------------------------------------------------

    def refresh_character_choices(self) -> None:
        self._syncing = True
        try:
            self.character_combo.clear()
            self.character_combo.addItem(tr(_MIXED_LABEL), None)
            for character in self.app.document.characters:
                self.character_combo.addItem(color_dot(character.highlight_color), character.name, character.id)
            self.character_combo.insertSeparator(self.character_combo.count())
            self.character_combo.addItem(tr(CHARACTER_MANAGE_LABEL), "__manage__")
        finally:
            self._syncing = False
        self.sync_header()

    def refresh_fx_choices(self) -> None:
        self._syncing = True
        try:
            self.fx_combo.clear()
            self.fx_combo.addItem(tr(FX_NONE_LABEL), "")
            for name in list_fx_preset_names(self.app.project_dir):
                self.fx_combo.addItem(name, name)
            self.fx_combo.insertSeparator(self.fx_combo.count())
            self.fx_combo.addItem(tr(FX_EDIT_LABEL), "__edit__")
        finally:
            self._syncing = False
        self.sync_header()

    # -- header <- caret ---------------------------------------------------

    def sync_header(self) -> None:
        """Reflect the caret's clip in both combos without firing their
        change handlers."""
        if self._syncing:
            return
        clip = self.editor.current_clip()
        self._syncing = True
        try:
            character_id = clip.character_id if clip is not None else None
            if character_id is None:
                waiting = self.editor.pending_speaker()[1]
                character_id = waiting.id if waiting is not None else None
            index = self.character_combo.findData(character_id) if character_id else 0
            speakers = {c.character_id for c in self.editor.target_clips()}
            if len(speakers) > 1:
                index = 0
            self.character_combo.setItemText(0, tr(_MIXED_LABEL) if len(speakers) > 1 else tr(NO_CHARACTER_LABEL))
            self.character_combo.setCurrentIndex(index if index >= 0 else 0)

            fx_name = clip_fx_name(self.app.document, clip) if clip is not None else None
            self.fx_combo.setEnabled(clip is not None)
            self.fx_combo.setToolTip(tr(FX_TIP) if clip is not None else tr(FX_NO_CLIP_TIP))
            if not fx_name or fx_name == "custom":
                fx_index = 0 if not fx_name else -1
                if fx_name == "custom":
                    # Resolved values with no recorded name: show as none
                    # (the gutter says "FX: custom").
                    fx_index = 0
            else:
                fx_index = self.fx_combo.findData(fx_name)
            self.fx_combo.setCurrentIndex(fx_index if fx_index >= 0 else 0)
            self._sync_variants(clip)
        finally:
            self._syncing = False
        self.refresh_info_strip()

    def refresh_info_strip(self) -> None:
        """The caret strip: `app.clip_info_text` for the clip under the
        caret, shown while details and Clip info are on."""
        flags = self.app.details_flags() if hasattr(self.app, "details_flags") else {}
        clip = self.editor.current_clip() if flags.get("details_clip_info") else None
        text = ""
        if clip is not None:
            try:
                text = self.app.clip_info_text(clip, self.editor.textCursor().position())
            except Exception:
                text = ""
        self.info_strip.setText(text)
        self.info_strip.setToolTip(text)
        self.info_strip.setVisible(bool(flags.get("details_clip_info")))

    def _sync_variants(self, clip) -> None:
        character = self.app.document.get_character(clip.character_id) if clip is not None else None
        variants = sorted((character.variants or {}).keys()) if character is not None else []
        self.variant_combo.clear()
        self.variant_combo.addItem(tr(VARIANT_DEFAULT_LABEL), "")
        for name in variants:
            self.variant_combo.addItem(name, name)
        current = (clip.overrides or {}).get("variant", "") if clip is not None else ""
        index = self.variant_combo.findData(current or "")
        self.variant_combo.setCurrentIndex(index if index >= 0 else 0)
        self.variant_label.setVisible(bool(variants))
        self.variant_combo.setVisible(bool(variants))

    # -- header -> document ------------------------------------------------

    def _on_character_activated(self, index: int) -> None:
        if self._syncing:
            return
        data = self.character_combo.itemData(index)
        if data == "__manage__":
            self.sync_header()
            self.app.open_characters_dialog()
            return
        if not data:
            return
        self.editor.set_speaker(data)
        self.sync_header()
        self.editor.setFocus()

    def _on_fx_activated(self, index: int) -> None:
        if self._syncing:
            return
        data = self.fx_combo.itemData(index)
        if data == "__edit__":
            self.sync_header()
            self.app.raise_fx_tab()
            return
        clip = self.editor.current_clip()
        if clip is None:
            return
        self.apply_fx_preset_to_clip(clip.id, data or "")

    def _on_variant_activated(self, index: int) -> None:
        if self._syncing:
            return
        clip = self.editor.current_clip()
        if clip is None:
            return
        self.set_clip_variant(clip.id, self.variant_combo.itemData(index) or None)

    def set_clip_variant(self, clip_id: str, variant) -> None:
        """Undoable `clip.overrides["variant"]`; None clears it. A variant
        is a generation input (a different reference), so the clip goes
        stale."""
        clip = self.app.document.get_clip(clip_id)
        if clip is None or (clip.overrides or {}).get("variant") == variant:
            return
        self.app.document.undo_stack.push(SetFieldCommand("clip", clip_id, "overrides", variant, key="variant"))
        self.editor.rehighlight()
        self.app.schedule_save()
        self.app.refresh_timeline()
        self.sync_header()

    # -- the context menu's clip settings ------------------------------------

    @staticmethod
    def own_settings(clip) -> list:
        return own_settings(clip)

    def _push_clip_commands(self, commands: list) -> None:
        """One undo step, then everything that shows a clip's settings."""
        if not commands:
            return
        self.app.document.undo_stack.push(commands[0] if len(commands) == 1 else CompositeCommand(commands))
        self.editor.rehighlight()
        self.app.schedule_save()
        self.app.refresh_timeline()
        self.sync_header()
        self.app.reload_selection_docks()

    def set_clip_overrides(self, clip_ids, values: dict) -> None:
        """Sets each `values` key in every clip's `overrides`; None takes the
        clip's own value off."""
        clips = [c for c in map(self.app.document.get_clip, clip_ids) if c is not None]
        self._push_clip_commands([SetFieldCommand("clip", clip.id, "overrides", value, key=key)
                                  for key, value in values.items() for clip in clips
                                  if (clip.overrides or {}).get(key) != value])

    def clear_clip_settings(self, clip_ids) -> None:
        """The clips follow their characters again."""
        commands = []
        for clip in (c for c in map(self.app.document.get_clip, clip_ids) if c is not None):
            own = own_settings(clip)
            commands += [SetFieldCommand("clip", clip.id, "overrides", None, key=key)
                         for key in own if key != "fx_preset"]
            if "fx_preset" in own:
                commands.append(SetClipFxCommand(clip.id, None))
        self._push_clip_commands(commands)

    def apply_fx_preset_to_clips(self, clip_ids, preset_name: str) -> None:
        values = None
        if preset_name:
            preset = presets.load_fx_preset(preset_name, self.app.project_dir)
            values = filter_fx_preset_values(preset) if preset else None
        self._push_clip_commands([SetClipFxCommand(clip_id, values, preset_name=preset_name or None)
                                  for clip_id in clip_ids if self.app.document.get_clip(clip_id) is not None])

    def apply_fx_preset_to_clip(self, clip_id: str, preset_name: str) -> None:
        """Shared with the timeline's FX menu (`TimelineDock.on_fx_preset_requested`
        delegates here). Empty `preset_name` clears the override."""
        clip = self.app.document.get_clip(clip_id)
        if clip is None:
            return
        if not preset_name:
            fx_values = None
        else:
            preset = presets.load_fx_preset(preset_name, self.app.project_dir)
            fx_values = filter_fx_preset_values(preset) if preset else None
        self.app.document.undo_stack.push(SetClipFxCommand(clip_id, fx_values, preset_name=preset_name or None))
        self.editor.rehighlight()
        self.app.schedule_save()
        self.app.refresh_timeline()
        self.sync_header()
        if self.app.fx_dock is not None:
            self.app.fx_dock.refresh_for_selection()
