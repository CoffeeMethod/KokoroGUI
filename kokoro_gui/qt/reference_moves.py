"""Taking a character's cloned voice along when it changes model: the
questions around `core/references.py`'s copy.

`carry_voices` runs before `app.set_character_engine` changes anything, so a
Cancel leaves the character as it was. `ask_clash` and `TranscriptDialog.ask`
are the two modal questions, each on its own so a test can answer it.
"""
from __future__ import annotations

import os
import threading

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout,
)

from kokoro_gui.core import references
from kokoro_gui.engine import asr
from kokoro_gui.engines import registry
from kokoro_gui.i18n import tr
from kokoro_gui.qt import asr_prompt
from kokoro_gui.qt.scope_target import muted_label

USE_THERE, KEEP_BOTH = "use", "keep"


def ask_clash(parent, name: str, model: str):
    """The target model has another voice called `name`: `USE_THERE`,
    `KEEP_BOTH` (copied under a new name) or None for Cancel."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle(tr("Voice name in use"))
    box.setText(tr("{model} already has a different voice called {name}.", model=model, name=name))
    box.setInformativeText(tr("Keep both saves this recording under a new name, and the character uses it."))
    keep = box.addButton(tr("Keep both"), QMessageBox.ButtonRole.AcceptRole)
    use = box.addButton(tr("Use the other voice"), QMessageBox.ButtonRole.ActionRole)
    box.addButton(tr("Cancel"), QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(keep)
    box.exec()
    return {keep: KEEP_BOTH, use: USE_THERE}.get(box.clickedButton())


class TranscriptDialog(QDialog):
    """What is said in a Reference, for a model that needs to know. Typed, or
    filled in by the ASR engine Voices uses."""

    transcribed = Signal(bool, str)

    def __init__(self, app, move, model: str, parent=None):
        super().__init__(parent or app)
        self.app = app
        self._wav = move.wav
        self.setWindowTitle(tr("Transcript needed"))
        self.resize(460, 260)
        layout = QVBoxLayout(self)
        intro = QLabel(tr("{model} needs to know what is said in the recording {name}.", model=model, name=move.name))
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.edit = QPlainTextEdit()
        self.edit.setToolTip(tr("What is said in the recording, word for word."))
        self.edit.textChanged.connect(self._sync)
        layout.addWidget(self.edit, 1)
        row = QHBoxLayout()
        self.transcribe_btn = QPushButton(tr("Auto-Transcribe"))
        self.transcribe_btn.setToolTip(tr("Fill in the transcript from the recording."))
        self.transcribe_btn.setAutoDefault(False)
        self.transcribe_btn.clicked.connect(lambda _checked=False: self.transcribe())
        row.addWidget(self.transcribe_btn)
        self.status_label = muted_label()
        row.addWidget(self.status_label, 1)
        layout.addLayout(row)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.transcribed.connect(self._on_transcribed)
        self._sync()

    def _sync(self) -> None:
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(bool(self.text()))

    def text(self) -> str:
        return self.edit.toPlainText().strip()

    def transcribe(self) -> bool:
        engine = self.app.settings.get("asr_engine", "whisper")
        if engine == "whisper":
            choice, _downloading = asr_prompt.confirm_whisper_download(self)
            if choice != asr_prompt.PROCEED:
                if choice == asr_prompt.OTHER_ENGINE:
                    self.status_label.setText(tr("Pick another engine in the Voices tab, or type the transcript."))
                return False
        self.transcribe_btn.setEnabled(False)
        self.status_label.setText(tr("Transcribing..."))
        model_path = asr.get_vosk_model_path() if engine == "vosk" else None
        wav = self._wav

        def work():
            try:
                outcome = True, asr.transcribe_wav(wav, engine=engine, model_path=model_path or None)
            except Exception as e:  # noqa: BLE001 - shown in the dialog
                outcome = False, str(e)
            try:
                self.transcribed.emit(*outcome)
            except RuntimeError:
                pass  # the dialog closed meanwhile

        threading.Thread(target=work, name="reference-transcript", daemon=True).start()
        return True

    def _on_transcribed(self, ok: bool, text: str) -> None:
        self.transcribe_btn.setEnabled(True)
        if ok:
            self.edit.setPlainText(text)
        self.status_label.setText(tr("Check it against the recording.") if ok else text)

    @classmethod
    def ask(cls, app, move, model: str, parent=None) -> str:
        """The transcript, "" for Cancel."""
        dialog = cls(app, move, model, parent)
        try:
            return dialog.text() if dialog.exec() == QDialog.DialogCode.Accepted else ""
        finally:
            dialog.deleteLater()


def carry_voices(app, character, backend, transcripts=None, parent=None):
    """Copies the References `character` speaks with (its voice and its
    variants) into `backend`'s store and returns `{old name: new name}`, or
    None when the user backed out. Empty when there is nothing to carry.
    `transcripts` is `{name: text}` for what a comparison already asked.

    Asks everything before it copies anything."""
    source = references.reference_store(character.backend_id)
    if source is None or character.backend_id == backend.id:
        return {}
    parent = parent or app
    label = registry.get_model_info(backend.id).label
    project_dir = app.project_dir
    target = references.reference_store(backend.id)
    if target is None:
        if references.cloned_voice(character, project_dir) is None:
            return {}
        answer = QMessageBox.question(
            parent, tr("Change model"),
            tr("{model} can't clone a voice, so {name} will speak with one of its own voices. The recording stays "
               "in Voices. Change the model?", model=label, name=character.name))
        return {} if answer == QMessageBox.StandardButton.Yes else None

    builtin = {v.id for v in backend.builtin_voices(None)}
    names, copies, taken = {}, [], set()
    for name in references.voice_names(character):
        move = references.plan_move(name, source, target, project_dir, builtin)
        if move is None:
            continue
        if move.status == references.SAME:
            names[name] = name
            continue
        choice = KEEP_BOTH
        if move.status == references.CLASH:
            choice = ask_clash(parent, name, label)
            if choice is None:
                return None
            if choice == USE_THERE:
                names[name] = name
                continue
        transcript = (transcripts or {}).get(name, "")
        if move.needs_transcript and not transcript:
            transcript = TranscriptDialog.ask(app, move, label, parent)
            if not transcript:
                return None
        clean = references.clean_stem(name)
        new = name if move.status == references.NEW and clean else \
            references.free_name(name, target, project_dir, builtin | taken)
        taken.add(new)
        names[name] = new
        copies.append((move, new, transcript))
    try:
        for move, new, transcript in copies:
            references.copy_reference(move, target, new, transcript)
    except (OSError, ValueError) as e:
        QMessageBox.warning(parent, tr("Change model"),
                            tr("Couldn't copy the recording {name}: {error}",
                               name=os.path.basename(move.wav), error=e))
        return None
    return names
