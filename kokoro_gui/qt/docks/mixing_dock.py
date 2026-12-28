"""Custom Voice (mixing) dock: blends two voice tensors via the Voices
tab's engine (`app.voices_backend()`, its `SupportsVoiceMixing.mix_voices`)
and previews/saves the result. Shown only when that engine has
`capabilities.supports_voice_mixing` - see app.py's `_sync_mixing_dock`. An
Engine row on top picks another engine's editor (grill EN3).

The saved mixes are the engine's `voice_store` (an `EmbeddingStore`). The list
shows the global store's, then the open project's own that the library lacks,
tagged "in this project" with no delete button; right-click a row for Save to
library (plan 41).

Preview blends the two voices in memory (`mix_tensor`) and speaks the
tensor, so it writes no `.pt` into the voice store; only Create && Save does.
With Live checked, letting go of the ratio slider, or changing a voice, a
language or the operation (after `LIVE_DEBOUNCE_MS`), previews the first
sentence of the stock text. Each request bumps `_preview_gen`: a result that
isn't the latest is dropped, its temp file deleted, and the playback of the
one before it is stopped.
"""
from __future__ import annotations

import os
import re
import tempfile

import playback
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDockWidget, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QSlider,
    QVBoxLayout, QWidget,
)

from kokoro_gui.daw import library_copy
from kokoro_gui.i18n import N_, tr
from kokoro_gui.qt import share_dialogs
from kokoro_gui.qt.docks.scrolling import scrollable
from kokoro_gui.qt.docks.voice_header import engine_header

# (label, the engine's name for it): how two voices are combined.
OPERATIONS = ((N_("mix"), "mix"), (N_("add"), "add"), (N_("subtract"), "subtract"), (N_("multiply"), "multiply"),
              (N_("divide"), "divide"))
# How long a keyboard or wheel change to the slider (or a combo) waits for
# the next one before a live preview starts.
LIVE_DEBOUNCE_MS = 400
_SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s*")


def first_sentence(text: str) -> str:
    """`text` up to its first sentence end (the whole text when it has none)."""
    text = (text or "").strip()
    head = _SENTENCE_END.split(text, maxsplit=1)[0] if text else ""
    return head or text


class MixingDock(QDockWidget):
    # (request number, success, error, the request's temp file)
    previewFinished = Signal(int, bool, str, str)
    mixFinished = Signal(bool, str)

    def __init__(self, app, parent=None):
        super().__init__(tr("Voices"), parent)
        self.setObjectName("dock_mixing")
        self.app = app
        # The engine this editor was built for; app.py rebuilds the dock when
        # the Voices tab moves to another mixing engine.
        self.backend_id = app.voices_backend().id
        self._preview_path: str | None = None
        self._preview_gen = 0
        self._live_key: tuple | None = None
        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(LIVE_DEBOUNCE_MS)
        self._live_timer.timeout.connect(self._run_live)
        self._played_timer = QTimer(self)  # clears "Playing preview..." when the sound ends
        self._played_timer.setSingleShot(True)
        self._played_timer.timeout.connect(self._clear_playing_status)
        self.previewFinished.connect(self._on_preview_finished)
        self.mixFinished.connect(self._on_mix_finished)

        content = QWidget()
        layout = QVBoxLayout(content)
        engine_row, self.engine_combo = engine_header(app, self.backend_id)
        layout.addLayout(engine_row)

        lang_items = list(self.backend.get_languages())

        sel_grid = QGridLayout()
        sel_grid.addWidget(QLabel(tr("Voice A:")), 0, 0)
        self.lang_a_combo = QComboBox()
        self.lang_a_combo.setToolTip(tr("Show only the voices of this language for voice A."))
        self.voice_a_combo = QComboBox()
        self.voice_a_combo.setToolTip(tr("The first voice of the mix."))
        for label, code in lang_items:
            self.lang_a_combo.addItem(tr(label), code)
        self.lang_a_combo.currentIndexChanged.connect(lambda _i: self._refresh_voice_list(self.lang_a_combo, self.voice_a_combo))
        self.lang_a_combo.currentIndexChanged.connect(self._queue_live)
        self.voice_a_combo.currentTextChanged.connect(self._queue_live)
        sel_grid.addWidget(self.lang_a_combo, 0, 1)
        sel_grid.addWidget(self.voice_a_combo, 0, 2)

        sel_grid.addWidget(QLabel(tr("Voice B:")), 1, 0)
        self.lang_b_combo = QComboBox()
        self.lang_b_combo.setToolTip(tr("Show only the voices of this language for voice B."))
        self.voice_b_combo = QComboBox()
        self.voice_b_combo.setToolTip(tr("The second voice of the mix."))
        for label, code in lang_items:
            self.lang_b_combo.addItem(tr(label), code)
        self.lang_b_combo.setCurrentIndex(0)
        self.lang_b_combo.currentIndexChanged.connect(lambda _i: self._refresh_voice_list(self.lang_b_combo, self.voice_b_combo))
        self.lang_b_combo.currentIndexChanged.connect(self._queue_live)
        self.voice_b_combo.currentTextChanged.connect(self._queue_live)
        sel_grid.addWidget(self.lang_b_combo, 1, 1)
        sel_grid.addWidget(self.voice_b_combo, 1, 2)
        layout.addLayout(sel_grid)
        self._refresh_voice_list(self.lang_a_combo, self.voice_a_combo)
        self._refresh_voice_list(self.lang_b_combo, self.voice_b_combo)
        if self.voice_b_combo.count() > 1:
            self.voice_b_combo.setCurrentIndex(1)

        op_row = QHBoxLayout()
        op_row.addWidget(QLabel(tr("Operation:")))
        self.op_combo = QComboBox()
        self.op_combo.setToolTip(tr("How the two voices are combined. Mix blends them. The others are experiments."))
        for label, op in OPERATIONS:
            self.op_combo.addItem(tr(label), op)
        self.op_combo.currentTextChanged.connect(self._update_ratio_label)
        self.op_combo.currentTextChanged.connect(self._queue_live)
        op_row.addWidget(self.op_combo)
        op_row.addStretch(1)
        layout.addLayout(op_row)

        self.ratio_label = QLabel(tr("Mix: 50% A / 50% B"))
        layout.addWidget(self.ratio_label)
        self.ratio_slider = QSlider(Qt.Orientation.Horizontal)
        self.ratio_slider.setToolTip(tr("How much of each voice goes into the mix."))
        self.ratio_slider.setRange(0, 100)
        self.ratio_slider.setValue(50)
        self.ratio_slider.valueChanged.connect(self._update_ratio_label)
        self.ratio_slider.valueChanged.connect(self._on_ratio_changed)
        self.ratio_slider.sliderReleased.connect(self._run_live)
        layout.addWidget(self.ratio_slider)
        self._update_ratio_label()

        prev_row = QHBoxLayout()
        prev_row.addWidget(QLabel(tr("Preview Language:")))
        self.preview_lang_combo = QComboBox()
        self.preview_lang_combo.setToolTip(tr("The language the preview is spoken in."))
        for label, code in lang_items:
            self.preview_lang_combo.addItem(label, code)
        self.preview_lang_combo.currentIndexChanged.connect(self._queue_live)
        prev_row.addWidget(self.preview_lang_combo)
        preview_btn = QPushButton(tr("\U0001F50A Preview"))
        preview_btn.setToolTip(tr("Hear the mix without saving it."))
        preview_btn.clicked.connect(lambda _checked=False: self.preview_mix())
        prev_row.addWidget(preview_btn)
        self.live_check = QCheckBox(tr("Live"))
        self.live_check.setToolTip(tr("Preview again when you let go of the slider or change a voice, "
                                      "a language or the operation."))
        self.live_check.toggled.connect(self._on_live_toggled)
        prev_row.addWidget(self.live_check)
        prev_row.addStretch(1)
        layout.addLayout(prev_row)

        save_row = QHBoxLayout()
        save_row.addWidget(QLabel(tr("Mix name:")))
        self.mix_name_edit = QLineEdit()
        self.mix_name_edit.setToolTip(tr("A name for the Mix: letters, digits, - and _."))
        save_row.addWidget(self.mix_name_edit, 1)
        save_btn = QPushButton(tr("Create && Save"))
        save_btn.setToolTip(tr("Save the mix as a voice that characters can use."))
        save_btn.clicked.connect(self.mix_voice_action)
        save_row.addWidget(save_btn)
        layout.addLayout(save_row)

        self.mix_status_label = QLabel("")
        layout.addWidget(self.mix_status_label)

        layout.addWidget(QLabel(tr("<b>Mixes:</b>")))
        self.list_scroll = QScrollArea()
        self.list_scroll.setWidgetResizable(True)
        self.list_scroll.setMinimumHeight(120)
        self._list_container = QWidget()
        self._list_layout = QVBoxLayout(self._list_container)
        self.list_scroll.setWidget(self._list_container)
        layout.addWidget(self.list_scroll, 1)

        self.setWidget(scrollable(content))
        self.refresh_voice_lists()

    @property
    def backend(self):
        """The engine whose voices this dock mixes: the Voices tab's engine."""
        return self.app.voices_backend()

    def _ratio_value(self) -> float:
        return self.ratio_slider.value() / 100.0

    def _update_ratio_label(self, *_args) -> None:
        p = self.ratio_slider.value()
        op = self.op_combo.currentData()
        if op == "mix":
            self.ratio_label.setText(tr("Mix: {a}% A / {b}% B", a=100 - p, b=p))
        elif op == "divide":
            self.ratio_label.setText(tr("Op: Divide | Influence: {percent}% (unstable and VERY LOUD)", percent=p))
        else:
            self.ratio_label.setText(tr("Op: {capitalize} | Influence: {p}%", capitalize=op.capitalize(), p=p))

    def _refresh_voice_list(self, lang_combo: QComboBox, voice_combo: QComboBox) -> None:
        code = lang_combo.currentData()
        voices = self.app.get_all_voices(code, backend=self.backend)
        current = voice_combo.currentText()
        voice_combo.blockSignals(True)
        voice_combo.clear()
        voice_combo.addItems(voices)
        if current in voices:
            voice_combo.setCurrentText(current)
        elif voices:
            voice_combo.setCurrentIndex(0)
        voice_combo.blockSignals(False)

    def refresh_voice_lists(self) -> None:
        self.app.refresh_voice_choices()
        self._refresh_voice_list(self.lang_a_combo, self.voice_a_combo)
        self._refresh_voice_list(self.lang_b_combo, self.voice_b_combo)

        while self._list_layout.count():
            item = self._list_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

        store = self.backend.voice_store
        saved = sorted(store.list_voices())
        project_only = [n for n in sorted(store.list_voices(self._project_dir())) if n not in saved]
        if not saved and not project_only:
            self._list_layout.addWidget(QLabel(tr("No Mixes yet.")))
        else:
            for cv in saved + project_only:
                row = QFrame()
                row_layout = QHBoxLayout(row)
                row_layout.addWidget(QLabel(cv))
                row_layout.addStretch(1)
                if self._library_item(cv).status != library_copy.NOT_LOCAL:
                    tag = QLabel(tr("in this project"))
                    tag.setToolTip(tr("This Mix came with the project. Right-click to save it to the library."))
                    row_layout.addWidget(tag)
                if cv in saved:
                    del_btn = QPushButton("X")
                    del_btn.setToolTip(tr("Delete this Mix."))
                    del_btn.clicked.connect(lambda _c=False, v=cv: self.delete_custom_voice(v))
                    row_layout.addWidget(del_btn)
                row.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                row.customContextMenuRequested.connect(lambda pos, r=row, v=cv: self._show_mix_menu(r, v, pos))
                self._list_layout.addWidget(row)

    def _project_dir(self):
        return getattr(self.app, "project_dir", None)

    def _library_item(self, name: str):
        """What the open project carries under `name` (`library_copy.LibraryItem`)."""
        return library_copy.voice_item(self.backend.voice_store, self.backend.id, name, self._project_dir())

    def save_to_library(self, name: str):
        """Copies the project's own copy of Mix `name` into the library (plan 41).
        Returns the `CopyResult` or None."""
        return share_dialogs.save_items_to_library(self.app, self, [self._library_item(name)],
                                                   title=tr("Save Mix to library"))

    def mix_menu(self, name: str):
        """The right-click menu of a Mix row."""
        return share_dialogs.library_menu(self, [self._library_item(name)], lambda: self.save_to_library(name))

    def _show_mix_menu(self, row, name: str, pos) -> None:
        self.mix_menu(name).exec(row.mapToGlobal(pos))

    def delete_custom_voice(self, name: str) -> None:
        if QMessageBox.question(self, tr("Confirm"), tr("Delete Mix '{name}'?",
                                                        name=name)) != QMessageBox.StandardButton.Yes:
            return
        try:
            self.backend.voice_store.delete(name)
            self.refresh_voice_lists()
        except Exception as e:
            QMessageBox.critical(self, tr("Error"), tr("Failed to delete: {error}", error=e))

    # -- preview --------------------------------------------------------------

    def _live_on(self) -> bool:
        live = getattr(self, "live_check", None)  # absent while the dock is built
        return live is not None and live.isChecked()

    def _live_signature(self) -> tuple:
        return (self.voice_a_combo.currentText(), self.voice_b_combo.currentText(), self._ratio_value(),
                self.op_combo.currentData(), self.preview_lang_combo.currentData())

    def _on_live_toggled(self, on: bool) -> None:
        self._live_timer.stop()
        if on:
            self._live_key = None  # turning it on speaks the Mix as it is
            self._run_live()

    def _on_ratio_changed(self, _value: int) -> None:
        # A drag previews on release (`sliderReleased`); a key, the wheel or
        # a click in the groove has no release, so it waits for the next change.
        if not self.ratio_slider.isSliderDown():
            self._queue_live()

    def _queue_live(self, *_args) -> None:
        if self._live_on():
            self._live_timer.start()

    def _run_live(self) -> None:
        """A live preview of the dock as it is now, unless the last one
        already was (a release that follows a debounced change, say)."""
        self._live_timer.stop()
        if not self._live_on() or self._live_signature() == self._live_key:
            return
        self.preview_mix(live=True)

    def preview_mix(self, live: bool = False) -> None:
        """Speaks the blend of Voice A and B. `live` previews just the first
        sentence and stops the sound of the one before. Any request makes the
        ones still running stale: only the latest result plays."""
        v1 = self.voice_a_combo.currentText()
        v2 = self.voice_b_combo.currentText()
        ratio = self._ratio_value()
        op = self.op_combo.currentData()
        preview_lang = self.preview_lang_combo.currentData()
        backend = self.backend

        text = backend.preview_text(preview_lang)
        if live:
            text = first_sentence(text)
            playback.stop()
        self._live_key = self._live_signature()
        self._preview_gen += 1
        gen = self._preview_gen
        tmp_voice_name = "_tmp_mix_preview"
        self.remove_preview_file()
        fd, tmp_audio_path = tempfile.mkstemp(suffix=".wav", prefix="kokorogui-mixpreview-")
        os.close(fd)
        self._preview_path = tmp_audio_path

        self.mix_status_label.setText(tr("Generating preview..."))

        async def _run_preview():
            # In memory: nothing lands in the voice store.
            success, msg, tensor = await backend.mix_tensor(v1, v2, ratio, op=op)
            if not success:
                return False, msg
            success = await backend.preview_mix(tensor, tmp_voice_name, text, tmp_audio_path, preview_lang)
            return success, "" if success else tr("The engine made no audio.")

        def _done(future):
            try:
                success, err = future.result()
            except Exception as e:
                success, err = False, str(e)
            self.previewFinished.emit(gen, bool(success), err, tmp_audio_path)

        future = backend.run(_run_preview())
        future.add_done_callback(_done)

    def retire(self) -> None:
        """Called by `QtTTSApp._drop_voices_dock` when this editor is replaced."""
        self._live_timer.stop()
        self._preview_gen += 1  # a preview still running is stale
        self.remove_preview_file()

    def remove_preview_file(self) -> None:
        """Deletes the last preview's temp file. The next preview, a dock
        rebuild and the app's `closeEvent` call it; `playback.play` returns
        before the sound ends, so nothing deletes the file right after."""
        path, self._preview_path = self._preview_path, None
        self._remove_file(path)

    @staticmethod
    def _remove_file(path) -> None:
        if path:
            try:
                os.remove(path)
            except OSError:
                pass

    def _on_preview_finished(self, gen: int, success: bool, err: str, path: str) -> None:
        if gen != self._preview_gen:
            # Superseded while it ran: it doesn't play and leaves no file.
            if path != self._preview_path:
                self._remove_file(path)
            return
        if success:
            self.mix_status_label.setText(tr("Playing preview..."))
            playback.stop()
            playback.play(path)
            self._played_timer.start(int(playback.duration_s(path) * 1000))
        else:
            self.mix_status_label.setText(tr("Preview failed: {error}", error=err))

    def _clear_playing_status(self) -> None:
        if self.mix_status_label.text() == tr("Playing preview..."):
            self.mix_status_label.clear()

    def mix_voice_action(self) -> None:
        v1 = self.voice_a_combo.currentText()
        v2 = self.voice_b_combo.currentText()
        ratio = self._ratio_value()
        op = self.op_combo.currentData()
        name = self.mix_name_edit.text().strip()

        if not name:
            QMessageBox.warning(self, tr("Error"), tr("Please enter a name for the new Mix."))
            return
        if not re.match(r"^[a-zA-Z0-9_-]+$", name):
            QMessageBox.warning(self, tr("Error"), tr("Invalid name. Use alphanumeric, _, - only."))
            return
        if name in self.app.get_all_voices(backend=self.backend):
            if QMessageBox.question(self, tr("Overwrite"), tr("Mix '{name}' exists. Overwrite?",
                                                              name=name)) != QMessageBox.StandardButton.Yes:
                return

        self.mix_status_label.setText(tr("Mixing..."))
        self.app.set_ui_state(True)
        self._pending_name = name

        def _done(future):
            try:
                success, msg, _tensor = future.result()
            except Exception as e:
                success, msg = False, str(e)
            self.mixFinished.emit(success, msg)

        backend = self.backend
        future = backend.run(backend.mix_voices(v1, v2, ratio, name, op=op))
        future.add_done_callback(_done)

    def _on_mix_finished(self, success: bool, msg: str) -> None:
        self.app.set_ui_state(False)
        if success:
            self.mix_status_label.setText(tr("Saved: {pending_name}", pending_name=self._pending_name))
            self.refresh_voice_lists()
        else:
            self.mix_status_label.setText(tr("Error: {msg}", msg=msg))
