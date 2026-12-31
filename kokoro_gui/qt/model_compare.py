"""The Models window's compare: one cloned voice, one line, two models.

The line starts as the character's last clip (`characters_dialog.cut_sample`)
and is a plain text field, so any sentence can be tried. Play makes a model's
take the first time and plays the same audio after that, until the line, the
character or the model's settings change (`_take_key`).

A take goes through the preview path (`app.render_sample`), one at a time. The
Reference is staged in a scratch folder that stands in for the project dir
(`core/references.stage`), so listening copies nothing into a voice store, the
project or the segment cache. Use for a character is `app.set_character_engine`,
which does copy it.
"""
from __future__ import annotations

import copy
import itertools
import os
import shutil
import tempfile
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

import playback
from kokoro_gui.core import model_prefs, references
from kokoro_gui.engines import registry
from kokoro_gui.i18n import ntr, tr
from kokoro_gui.qt import reference_moves, theme
from kokoro_gui.qt.characters_dialog import cut_sample, last_clip_text
from kokoro_gui.qt.scope_target import library_note, muted_label, shorten
from kokoro_gui.qt.waveform_data import load_peaks_from_file

LINE_CHARS = 500  # what a preview speaks at most
BARS = 90


class TakeView(QWidget):
    """A take's shape, or a flat line before there is one."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(34)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._heights = None
        self._playing = False

    def show_take(self, path) -> None:
        self._heights = None
        if path:
            try:
                peaks = np.abs(load_peaks_from_file(path, BARS)[0]).max(axis=1)
                self._heights = peaks / max(float(peaks.max()), 1e-6)
            except (OSError, RuntimeError, ValueError):
                pass  # a picture only
        self.update()

    def set_playing(self, on: bool) -> None:
        self._playing = on
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt override)
        pal = theme.current()
        painter = QPainter(self)
        middle, step = self.height() / 2, self.width() / BARS
        color = QColor(pal.accent if self._playing else pal.text_muted)
        heights = self._heights if self._heights is not None else np.zeros(BARS)
        for i, height in enumerate(heights):
            half = max(0.5, float(height) * (middle - 2))
            painter.fillRect(int(i * step), int(middle - half), max(1, int(step) - 1), max(1, int(half * 2)), color)


@dataclass(frozen=True)
class Job:
    """One take being made. Everything it needs is in here, so picking
    another character meanwhile doesn't change what it says."""
    number: int
    engine_id: str
    key: tuple
    speaker: object
    line: str
    move: references.ReferenceMove
    transcript: str
    folder: str

    @property
    def path(self) -> str:
        return os.path.join(self.folder, "take.wav")


class TakeRow:
    """One model's Play, shape and Use, as a row of the panel's grid."""

    def __init__(self, panel, grid: QGridLayout, row: int):
        self.engine_id: str | None = None
        self.name = QLabel()
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        self.play_btn = QPushButton()
        self.play_btn.setAutoDefault(False)
        self.play_btn.setToolTip(tr("Hear the line on this model. The first time, it has to be made."))
        self.play_btn.clicked.connect(lambda _checked=False: panel.play(self.engine_id))
        self.view = TakeView()
        self.use_btn = QPushButton()
        self.use_btn.setAutoDefault(False)
        self.use_btn.setToolTip(tr("Give the character this model."))
        self.use_btn.clicked.connect(lambda _checked=False: panel.use(self.engine_id))
        for column, widget in enumerate((self.play_btn, self.name, self.view, self.use_btn)):
            grid.addWidget(widget, row, column)


class ComparePanel(QGroupBox):
    POLL_MS = 300  # how often a loading model is asked whether it is ready

    rendered = Signal(int, bool, str)  # job number, success, error text

    def __init__(self, app, parent=None):
        super().__init__(tr("Compare a cloned voice"), parent)
        self.app = app
        self._engine_id: str | None = None
        self._character = None
        self._line_edited = False
        self._scratch: str | None = None
        self._takes: dict = {}  # `_take_key` -> audio path
        self._transcripts: dict = {}  # wav path -> what the user said is in it
        self._jobs = itertools.count(1)
        self._job: Job | None = None  # while a take is made
        self._playing: str | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        self.hint = muted_label()
        layout.addWidget(self.hint)
        self.body = QWidget()
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.body)

        picks = QHBoxLayout()
        picks.addWidget(QLabel(tr("Voice of:")))
        self.character_combo = QComboBox()
        self.character_combo.setToolTip(tr("Whose cloned voice to hear. Lists this project's characters that speak "
                                           "with a Reference."))
        self.character_combo.activated.connect(lambda _i: self._on_character_picked())
        picks.addWidget(self.character_combo, 1)
        picks.addWidget(QLabel(tr("Against:")))
        self.other_combo = QComboBox()
        self.other_combo.setToolTip(tr("The other model. Lists the installed ones that clone voices."))
        self.other_combo.activated.connect(lambda _i: self._refresh_rows())
        picks.addWidget(self.other_combo, 1)
        body.addLayout(picks)

        line = QHBoxLayout()
        line.addWidget(QLabel(tr("Says:")))
        self.line_edit = QLineEdit()
        self.line_edit.setMaxLength(LINE_CHARS)
        self.line_edit.setToolTip(tr("What both models say. Type any sentence."))
        self.line_edit.textEdited.connect(self._on_line_edited)
        self.line_edit.returnPressed.connect(lambda: self.play(self._engine_id))
        line.addWidget(self.line_edit, 1)
        self.reset_btn = QPushButton(tr("Reset"))
        self.reset_btn.setAutoDefault(False)
        self.reset_btn.setToolTip(tr("Go back to the character's own last line."))
        self.reset_btn.clicked.connect(lambda _checked=False: self.reset_line())
        line.addWidget(self.reset_btn)
        body.addLayout(line)

        grid = QGridLayout()
        grid.setColumnStretch(2, 1)
        self.rows = [TakeRow(self, grid, 0), TakeRow(self, grid, 1)]
        body.addLayout(grid)
        self.status_label = muted_label()
        body.addWidget(self.status_label)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(self.POLL_MS)
        self._poll_timer.timeout.connect(self._advance)
        self._played_timer = QTimer(self)
        self._played_timer.setSingleShot(True)
        self._played_timer.timeout.connect(self._on_played)
        self.rendered.connect(self._on_rendered)

    # -- what is compared ------------------------------------------------------------

    def _candidates(self) -> list:
        """This project's characters with a cloned voice, the active one first."""
        active = self.app.active_character()
        found = [c for c in self.app.document.characters
                 if references.cloned_voice(c, self.app.project_dir) is not None]
        return sorted(found, key=lambda c: active is None or c.id != active.id)

    def _others(self) -> list:
        """The installed cloning models apart from the shown one: favorites
        first, a hidden one only while the character uses it."""
        ids = [e for e in registry.list_engines() if e != self._engine_id and references.reference_store(e)]
        first, more = model_prefs.picker_groups(self.app.settings, ids, self._character.backend_id)
        return first + more

    def show_model(self, engine_id: str) -> None:
        """The panel for this model, keeping the character and the typed line."""
        self._engine_id = engine_id
        info = registry.get_model_info(engine_id)
        self.setVisible(info.clones)
        if not info.clones:
            self._character = None
            return
        candidates = self._candidates()
        keep = self.character_combo.currentData()
        self._character = next((c for c in candidates if c.id == keep), candidates[0] if candidates else None)
        others = self._others() if self._character is not None else []
        if references.reference_store(engine_id) is None:
            hint = tr("Install this model to compare it.")
        elif self._character is None:
            hint = tr("No character in this project speaks with a Reference yet. Save one in the Voices tab and use it "
                      "for a character.")
        elif not others:
            hint = tr("Install another model that clones voices to compare.")
        else:
            hint = ""
        self.hint.setText(hint)
        self.hint.setVisible(bool(hint))
        self.body.setVisible(not hint)
        if hint:
            return
        self.character_combo.clear()
        for character in candidates:
            self.character_combo.addItem(character.name, character.id)
        self.character_combo.setCurrentIndex(self.character_combo.findData(self._character.id))
        self._fill_others(others)
        if not self._line_edited:
            self.reset_line()
        self._refresh_rows()

    def _fill_others(self, others) -> None:
        keep = self.other_combo.currentData()
        self.other_combo.clear()
        for engine_id in others:
            self.other_combo.addItem(registry.get_model_info(engine_id).label, engine_id)
        for wanted in (keep, self._character.backend_id):
            if wanted in others:
                self.other_combo.setCurrentIndex(others.index(wanted))
                break

    def _on_character_picked(self) -> None:
        self._character = self.app.document.get_character(self.character_combo.currentData())
        if self._character is None:
            return
        self._fill_others(self._others())
        if not self._line_edited:
            self.reset_line()
        self._refresh_rows()

    # -- the line ----------------------------------------------------------------------

    def _own_line(self) -> str:
        text = cut_sample(last_clip_text(self.app.document, self._character))
        return text or self.app.backend_for_character(self._character).preview_text(
            self.app.character_lang_code(self._character))

    def reset_line(self) -> None:
        self._line_edited = False
        if self._character is not None:
            self.line_edit.setText(self._own_line())
        self._refresh_rows()

    def _on_line_edited(self, _text: str) -> None:
        self._line_edited = True
        self._refresh_rows()

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        # The transcript may have been edited since the window was last used.
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow() and not self._line_edited \
                and self._character is not None and not self.body.isHidden() \
                and self.line_edit.text() != self._own_line():
            self.reset_line()
        super().changeEvent(event)

    # -- the two rows ------------------------------------------------------------------

    def _speaker(self, engine_id: str):
        """The character as it would be on `engine_id`. A language of its own
        goes along only when that model has it."""
        speaker = copy.copy(self._character)
        speaker.backend_id = engine_id
        speaker.preset_data = dict(self._character.preset_data)
        backend = self.app.backend_for_character(speaker)
        if speaker.preset_data.get("lang_code") not in {code for _label, code in backend.get_languages()}:
            speaker.preset_data.pop("lang_code", None)
        return speaker

    def _take_key(self, engine_id: str):
        wav = references.cloned_voice(self._character, self.app.project_dir)
        try:
            stamp = os.stat(wav).st_mtime_ns if wav else 0
        except OSError:
            stamp = 0
        return (engine_id, self.line_edit.text().strip(), self._character.id, repr(self._character.preset_data),
                wav, stamp, self._transcripts.get(wav), repr(sorted(self.app.engine_settings(engine_id).items(), key=str)))

    def _refresh_rows(self) -> None:
        if self._character is None or self.body.isHidden():
            return
        pair = (self._engine_id, self.other_combo.currentData())
        has_line = bool(self.line_edit.text().strip())
        self.reset_btn.setEnabled(self._line_edited)
        name = shorten(self._character.name, 18)
        for row, engine_id in zip(self.rows, pair):
            row.engine_id = engine_id
            row.name.setText(registry.get_model_info(engine_id).label)
            playing = self._playing == engine_id
            row.play_btn.setText(tr("Stop") if playing else tr("Play"))
            row.play_btn.setEnabled(playing or (has_line and self._job is None))
            row.view.show_take(self._takes.get(self._take_key(engine_id)))
            row.view.set_playing(playing)
            current = self._character.backend_id == engine_id
            row.use_btn.setText(tr("In use") if current else tr("Use for {name}", name=name).replace("&", "&&"))
            row.use_btn.setEnabled(not current and self._job is None)
            row.use_btn.setToolTip(tr("{name} speaks with this model now.", name=name) if current else
                                   tr("Give {name} this model. The recording goes along.", name=name))

    def _say(self, text: str) -> None:
        self.status_label.setText(text)

    # -- making and playing a take -------------------------------------------------------

    def play(self, engine_id) -> bool:
        """Plays `engine_id`'s take, making it first when it has to. A
        second press stops it. False when nothing started."""
        if self._playing == engine_id:
            self.stop()
            return False
        line = self.line_edit.text().strip()
        if self._job is not None or self._character is None or not line:
            return False
        path = self._takes.get(self._take_key(engine_id))
        if path and os.path.isfile(path):
            self._play_file(engine_id, path)
            return True
        if self.app.is_busy():
            self._say(tr("Wait for the current job to finish, or cancel it."))
            return False
        move = self._move_to(engine_id)
        if move is None:
            self._say(tr("The recording for this voice isn't on this machine."))
            return False
        if move.needs_transcript and not self._transcripts.get(move.wav):
            text = reference_moves.TranscriptDialog.ask(self.app, move, registry.get_model_info(engine_id).label,
                                                        self.window())
            if not text:
                return False
            self._transcripts[move.wav] = text
        self.stop()
        if self._scratch is None:
            self._scratch = tempfile.mkdtemp(prefix="kokorogui-compare-")
        number = next(self._jobs)
        self._job = Job(number, engine_id, self._take_key(engine_id), self._speaker(engine_id), line, move,
                        self._transcripts.get(move.wav, ""), os.path.join(self._scratch, str(number)))
        backend = self.app.backend_for_character(self._job.speaker)
        if self.app.load_state(backend) == "failed":
            self.app.load_state(backend)  # an earlier try; this press is a new one
        self._refresh_rows()
        self._advance()
        return True

    def _move_to(self, engine_id: str):
        source = references.reference_store(self._character.backend_id)
        target = references.reference_store(engine_id)
        if source is None or target is None:
            return None
        return references.plan_move(self._character.preset_data.get("voice"), source, target, self.app.project_dir)

    def _advance(self) -> None:
        """Starts the take once its model is loaded."""
        job = self._job
        if job is None:
            self._poll_timer.stop()
            return
        label = registry.get_model_info(job.engine_id).label
        state = self.app.load_state(self.app.backend_for_character(job.speaker))
        if state == "loading":
            self._say(tr("Loading {model}. The first time, it may have to download.", model=label))
            self._poll_timer.start()
            return
        self._poll_timer.stop()
        if state == "failed":
            self._end_job(tr("{model} couldn't load. The status line and the log say why.", model=label))
            return
        self._say(tr("Generating with {model}...", model=label))
        try:
            self._render(job)
        except Exception as e:  # noqa: BLE001 - shown under the rows
            self._end_job(tr("Preview error: {error}", error=e))

    def _render(self, job: Job) -> None:
        voice = references.stage(job.folder, job.move, references.reference_store(job.engine_id), job.transcript)
        future = self.app.render_sample(job.line, job.speaker, job.path, voice, job.folder)

        def done(finished):
            try:
                outcome = bool(finished.result()), ""
            except Exception as e:  # noqa: BLE001 - shown under the rows
                outcome = False, str(e)
            try:
                self.rendered.emit(job.number, *outcome)
            except RuntimeError:
                pass  # the window closed meanwhile

        future.add_done_callback(done)

    def _on_rendered(self, number: int, ok: bool, error: str) -> None:
        job = self._job
        if job is None or job.number != number:
            return
        if not ok or not os.path.isfile(job.path):
            self._end_job(tr("Preview error: {error}", error=error) if error else tr("Preview failed."))
            return
        self._takes[job.key] = job.path
        self._end_job("")
        if self._character is not None and self._take_key(job.engine_id) == job.key \
                and job.engine_id in [row.engine_id for row in self.rows]:
            self._play_file(job.engine_id, job.path)

    def _end_job(self, text: str) -> None:
        self._job = None
        self._say(text)
        self._refresh_rows()

    def _play_file(self, engine_id: str, path: str) -> None:
        playback.play(path)
        self._playing = engine_id
        self._say("")
        self._played_timer.start(int(playback.duration_s(path) * 1000))
        self._refresh_rows()

    def _on_played(self) -> None:
        self._playing = None
        self._refresh_rows()

    def stop(self) -> None:
        if self._playing is not None:
            playback.stop()
            self._played_timer.stop()
            self._on_played()

    # -- using one -----------------------------------------------------------------------

    def use(self, engine_id) -> bool:
        """Gives the character this model, after saying what that costs."""
        character = self._character
        if character is None or engine_id == character.backend_id:
            return False
        clips = sum(1 for clip in self.app.document.clips if clip.character_id == character.id)
        parts = [tr("{name} will speak with {model}.", name=character.name,
                    model=registry.get_model_info(engine_id).label)]
        if clips:
            parts.append(ntr("{n} clip has to be generated again.", "{n} clips have to be generated again.", clips))
        parts.append(library_note(self.app, character))
        answer = QMessageBox.question(self.window(), tr("Change model"), " ".join(p for p in parts if p))
        if answer != QMessageBox.StandardButton.Yes:
            return False
        self.stop()
        wav = references.cloned_voice(character, self.app.project_dir)
        known = {character.preset_data.get("voice"): self._transcripts[wav]} if wav in self._transcripts else None
        ok = self.app.set_character_engine(character, engine_id, transcripts=known, parent=self.window())
        if ok:
            self._say(tr("{name} speaks with {model} now.", name=character.name,
                         model=registry.get_model_info(engine_id).label))
        self._refresh_rows()
        return ok

    def close_down(self) -> None:
        """The window closes: silence, and the takes go."""
        self.stop()
        self._poll_timer.stop()
        self._job = None
        self._takes.clear()
        if self._scratch is not None:
            shutil.rmtree(self._scratch, ignore_errors=True)
            self._scratch = None
