"""Options > Storage...: how much disk the two derived caches take, a Clear
button for each, and the size limit the generated audio cache is trimmed to.

The project working copies (`cache/projects/`) are listed so the size is no
surprise, but they have no button: the app manages them, and an open
project's unsaved work lives there. All the file work is in
`engine/cache_admin.py`, which only ever deletes top-level files named like
a cache entry.

Sizes are measured on a worker thread (a directory scan can be long on a
big cache), and so is Clear. The folders are resolved on the GUI thread
before the worker starts.
"""
from __future__ import annotations

import threading
import time
from typing import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSpinBox, QVBoxLayout,
)

from kokoro_gui.engine import cache_admin
from kokoro_gui.i18n import N_, tr
from kokoro_gui.qt.reveal import reveal

LIMIT_SETTING = "segment_cache_max_mb"
MAX_LIMIT_MB = 1_000_000

SEGMENTS = "segments"
REFS = "refs"
PROJECTS = "projects"

ROWS = (
    (SEGMENTS, N_("Generated audio cache (whole-document and JIT)")),
    (REFS, N_("Audio8 reference codes")),
    (PROJECTS, N_("Project working copies (managed automatically)")),
)

MEASURING = N_("Measuring...")


def trim_in_background(max_mb, folder: str, report: Callable[[str], None] = print) -> threading.Thread | None:
    """Trims the generated audio cache in `folder` to `max_mb` on a daemon
    thread and returns it. None when the limit is off (0 or not a number).
    `report` gets one line when something was removed or the trim failed."""
    if isinstance(max_mb, bool) or not isinstance(max_mb, (int, float)) or not max_mb > 0:
        return None

    def _work():
        try:
            removed = cache_admin.trim_to_setting(max_mb, folder)
        except Exception as e:  # noqa: BLE001 - a trim must never take the app down
            report(tr("Couldn't trim the generated audio cache: {error}", error=e))
            return
        if removed.count:
            report(tr("Trimmed the generated audio cache to {max_mb} MB: removed {describe}.", max_mb=max_mb,
                      describe=cache_admin.describe(removed)))

    thread = threading.Thread(target=_work, name="cache-trim", daemon=True)
    thread.start()
    return thread


class StorageDialog(QDialog):
    # (what was asked, its result or None, the error or None), from the worker.
    _workDone = Signal(object)

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.setWindowTitle(tr("Storage"))
        self.setObjectName("storage_dialog")
        self.resize(640, 260)
        self._thread: threading.Thread | None = None
        self.size_labels: dict[str, QLabel] = {}
        self.clear_buttons: dict[str, QPushButton] = {}
        self._usage: dict[str, cache_admin.Usage] = {}
        # What was asked for while the worker or the confirm question was up.
        self._pending_clear: str | None = None
        self._pending_limit = False
        self._asking = False

        layout = QVBoxLayout(self)
        grid = QGridLayout()
        grid.setColumnStretch(0, 1)
        for row, (key, title) in enumerate(ROWS):
            grid.addWidget(QLabel(tr(title)), row, 0)
            size = QLabel(tr(MEASURING))
            size.setObjectName(f"storage_size_{key}")
            grid.addWidget(size, row, 1)
            self.size_labels[key] = size
            if key != PROJECTS:
                button = QPushButton(tr("Clear..."))
                button.setToolTip(tr("Delete the files in this row. Asks first."))
                button.setObjectName(f"storage_clear_{key}")
                button.clicked.connect(lambda _checked=False, k=key: self.clear(k))
                grid.addWidget(button, row, 2)
                self.clear_buttons[key] = button
        layout.addLayout(grid)

        limit_row = QHBoxLayout()
        limit_row.addWidget(QLabel(tr("Keep the generated audio cache under")))
        self.limit_spin = QSpinBox()
        self.limit_spin.setObjectName("storage_limit")
        self.limit_spin.setRange(0, MAX_LIMIT_MB)
        self.limit_spin.setSingleStep(256)
        self.limit_spin.setSuffix(tr(" MB"))
        self.limit_spin.setSpecialValueText(tr("No limit"))
        self.limit_spin.setToolTip(tr("When the cache is over this, the least recently used audio is deleted: "
                                      "at launch and after a whole-document or JIT generate. 0 keeps everything."))
        limit = app.settings.get(LIMIT_SETTING, cache_admin.DEFAULT_MAX_MB)
        self.limit_spin.setValue(limit if isinstance(limit, int) and not isinstance(limit, bool) else 0)
        # The limit the cache was last trimmed to (the app trims at launch).
        self._trimmed_mb: int | None = self.limit_spin.value()
        self.limit_spin.valueChanged.connect(self._on_limit_changed)
        self.limit_spin.editingFinished.connect(self.apply_limit)
        limit_row.addWidget(self.limit_spin)
        limit_row.addStretch(1)
        layout.addLayout(limit_row)

        self.note = QLabel("")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        layout.addStretch(1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        self.show_folder_button = QPushButton(tr("Show cache folder"))
        self.show_folder_button.clicked.connect(self.show_cache_folder)
        buttons.addButton(self.show_folder_button, QDialogButtonBox.ButtonRole.ActionRole)
        layout.addWidget(buttons)
        # Enter in the size box must not press a button.
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)

        self._workDone.connect(self._on_work_done)
        self.refresh()

    # -- the worker ------------------------------------------------------------

    def is_working(self) -> bool:
        return self._thread is not None

    def wait_idle(self, timeout_s: float = 30.0) -> None:
        """Blocks until the worker, and any work it leads to, has finished
        and its result has been applied. For tests and scripts."""
        from PySide6.QtWidgets import QApplication

        deadline = time.monotonic() + timeout_s
        while self._thread is not None and time.monotonic() < deadline:
            self._thread.join(0.02)
            QApplication.processEvents()
        QApplication.processEvents()

    def _start(self, what: str, work: Callable[[], object]) -> bool:
        if self._thread is not None:
            return False

        def _target():
            result = error = None
            try:
                result = work()
            except Exception as e:  # noqa: BLE001 - shown in the dialog
                error = e
            try:
                self._workDone.emit((what, result, error))
            except RuntimeError:  # the dialog was closed while it worked
                pass

        self._thread = threading.Thread(target=_target, name=f"storage-{what}", daemon=True)
        self._sync_buttons()
        self._thread.start()
        return True

    def _on_work_done(self, payload) -> None:
        what, result, error = payload
        self._thread = None
        if error is not None:
            if what == "trim":
                self._trimmed_mb = None
            self.note.setText(tr("Couldn't finish: {error}", error=error))
        elif what == "measure":
            self._usage = result
            for key, usage in result.items():
                self.size_labels[key].setText(cache_admin.describe(usage))
        elif what == "trim":
            self.note.setText(tr("Removed {describe} of the least recently used audio.",
                                 describe=cache_admin.describe(result))
                              if result.count else tr("The generated audio cache is already under the limit."))
        else:  # a clear
            key, removed = result
            usage = cache_admin.describe(removed)
            message = tr("Cleared {usage} from the generated audio cache.", usage=usage) if key == SEGMENTS \
                else tr("Cleared {usage} from the audio8 reference codes.", usage=usage)
            self.note.setText(message)
            self.app.set_status(message, "success")
        self._sync_buttons()
        if self._pending_limit:
            self.apply_limit()
        if self._thread is None and error is None and what != "measure":
            self.refresh()
        self._run_pending_clear()

    def _run_pending_clear(self) -> None:
        if self._pending_clear is not None and self._thread is None:
            key, self._pending_clear = self._pending_clear, None
            self.clear(key)

    def done(self, result: int) -> None:
        self._pending_clear = None
        super().done(result)

    def _sync_buttons(self) -> None:
        busy_app = self.app.is_busy()
        # Stays on while a worker runs: `clear` waits for it.
        for button in self.clear_buttons.values():
            button.setEnabled(not busy_app)
            button.setToolTip(tr("Wait for the current job to finish.") if busy_app
                              else tr("Delete the files in this row. Asks first."))

    # -- actions ---------------------------------------------------------------

    def refresh(self) -> None:
        """Measures all three folders again."""
        for label in self.size_labels.values():
            label.setText(tr(MEASURING))
        segments, refs, projects = cache_admin.segment_cache_dir(), None, cache_admin.projects_dir()
        try:
            refs = cache_admin.ref_codes_dir()
        except Exception:  # noqa: BLE001 - Audio8 may not import; its row then reads 0
            pass

        def _measure():
            return {
                SEGMENTS: cache_admin.segment_cache_usage(segments),
                REFS: cache_admin.ref_codes_usage(refs) if refs else cache_admin.NOTHING,
                PROJECTS: cache_admin.projects_usage(projects),
            }

        self._start("measure", _measure)

    def clear(self, key: str) -> bool:
        """The Clear button of the `key` row: asks with the size, then
        deletes. Returns whether it started. While a worker runs it waits
        for that and then asks, so the size in the question is current."""
        if key not in self.clear_buttons or self._asking:
            return False
        if self._thread is not None:
            self._pending_clear = key
            return False
        if self.app.is_busy():
            self.note.setText(tr("Wait for the current job to finish before clearing a cache."))
            return False
        usage = self._usage.get(key, cache_admin.NOTHING)
        if not usage.count:
            self.note.setText(tr("Nothing to clear."))
            return False
        if key == SEGMENTS:
            folder, delete, title = cache_admin.segment_cache_dir(), cache_admin.clear_segment_cache, \
                tr("Clear the generated audio cache")
            text = (tr("Delete {describe} of generated audio?\n\n"
                       "Clips in your projects keep their audio. A whole-document or JIT generate "
                       "synthesizes again what it used to find here.", describe=cache_admin.describe(usage)))
        else:
            folder, delete, title = cache_admin.ref_codes_dir(), cache_admin.clear_ref_codes, \
                tr("Clear the Audio8 reference codes")
            text = (tr("Delete {describe} of reference codes?\n\n"
                       "Nothing is lost. The next generate encodes each reference again.",
                       describe=cache_admin.describe(usage)))
        self._asking = True
        try:
            answer = QMessageBox.question(self, title, text,
                                          QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                          QMessageBox.StandardButton.Cancel)
        finally:
            self._asking = False
        started = answer == QMessageBox.StandardButton.Yes and self._start("clear", lambda: (key, delete(folder)))
        if not started and self._pending_limit:
            self.apply_limit()
        return started

    def _on_limit_changed(self, value: int) -> None:
        self.app._set_setting(LIMIT_SETTING, int(value))

    def apply_limit(self) -> None:
        """Trims to the limit now, then measures again, if the limit changed
        since the last trim. Waits for a running worker."""
        self._pending_limit = self._thread is not None or self._asking
        max_mb = self.limit_spin.value()
        if self._pending_limit or max_mb == self._trimmed_mb:
            return
        self._trimmed_mb = max_mb
        if max_mb > 0:
            folder = cache_admin.segment_cache_dir()
            self._start("trim", lambda: cache_admin.trim_to_setting(max_mb, folder))

    def show_cache_folder(self) -> None:
        reveal(cache_admin.segment_cache_dir())
