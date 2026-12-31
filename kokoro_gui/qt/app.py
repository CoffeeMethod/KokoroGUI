"""QtTTSApp: the PySide6 shell, the sole GUI frontend since the CustomTkinter
app (`gui.py`, `kokoro_gui/ui/*.py`) was retired.

Reshaped by Claude/PLAN_ui_shell_redesign.md into the wireframe's 2x2 grid:
Transcript (top-left) | Settings / Audio FX / Lexicon / Voices tabs
(top-right), Timeline (bottom-left) | Transport (bottom-right). Every panel
is still a `QDockWidget`; `arrange_docks_default()` builds the grid and
`kokoro_gui.qt.workspace` saves/restores named layouts (Workspace menu).
The old toolbar and the central action bar are gone - engine/device/theme
live under Options, generate/preview/cancel and the progress line live in
the Transport dock. A File menu (`kokoro_gui.qt.project`) replaced the
implicit single `document.json`.

Projects are `.tbaw` bundles (Claude/old/PLAN_tbaw_bundle.md). The live project
is a directory under `cache/projects/<project_id>/` (`self.project_dir`)
that autosave writes JSON into and clips generate straight into; Save
rewrites the zip from it on a background thread behind `is_busy`, Open
extracts into it the same way with the editor read-only, and Close asks
Save / Discard / Cancel when the dir is ahead of the file. `project.py`
holds the steps; this class holds the sequencing, the lock and the dirty
flag. One project IO runs at a time; another waits its turn
(`_run_project_io`).

Busy has two halves (plan 29): `is_generating()` (the generation queue, or
a single clip, a fit or the whole-document path started outside it) and
`is_io_busy()` (a project IO thread, an export, a recording's
transcription, or any other job while nothing generates); `is_busy()` is
either. While a generate runs, Generate, a gutter generate, Fit to slot and
Auto-split queue instead of refusing (`generate_blocked`), and Save, New
Subproject, an export and a recording import run beside it. Open and New
park the project the queue still works in (plan 30, `parked_projects`): it
keeps its dir and lock, its results land there, and it is released when its
last item ends. Save As, a device change and an engine change for an engine
the queue uses still wait.

`CONFIG_FILE`/`PRESETS_DIR`/`FX_PRESETS_DIR`/`DOCUMENT_FILE` are defined
here, at module level, before the `kokoro_gui.qt.docks` import below - the
dock modules do `import kokoro_gui.qt.app as qt_app_module` and read
`qt_app_module.PRESETS_DIR` etc. qualified at call time, which makes this a
circular import; defining these names before triggering that import keeps
it safe.
"""
from __future__ import annotations

import copy
import json
import os
from contextlib import contextmanager
import shutil
import tempfile
import threading
import time

import playback
from PySide6.QtCore import QEvent, QFileSystemWatcher, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QDialog, QFileDialog, QInputDialog, QMainWindow, QMessageBox, QSizePolicy, QWidget,
)

from kokoro_gui.daw import library as character_library, revision, wordalign
from kokoro_gui.daw.migration import import_presets_to_library, link_exact_matches
from kokoro_gui.daw import fit as fit_ops, markers as marker_ops, segment_view, subtitles
from kokoro_gui.daw.derived import StaleCacheError
from kokoro_gui.daw.models import DEFAULT_HIGHLIGHT_PALETTE, Character, Document
from kokoro_gui.daw.arrangement import compute_arrangement, heading_clip_id, heading_speed, segment_timeline
from kokoro_gui.daw.mixplan import clip_mixes
from kokoro_gui.daw.imported import segment_plays
from kokoro_gui.daw import exports_log, spell
from kokoro_gui.daw.auto_split import (
    auto_split_commands, has_unspoken_text, plan_auto_split_clips, plan_tag_option_warnings,
)
from kokoro_gui.daw.beds import playable_segments
from kokoro_gui.daw.mixdown import duck_db_setting
from kokoro_gui.daw.reference import SOURCE_TRACK_KEY, reference_slices, source_track_settings
from kokoro_gui.daw import split_join
from kokoro_gui.daw.undo import (
    CharacterFieldsCommand, ImportBedCommand, ImportCuesCommand, ImportRecordingCommand, JoinClipsCommand,
    SetFieldCommand, SplitClipCommand,
)
from kokoro_gui import i18n, logging_setup
from kokoro_gui.core import (
    config as core_config, engines as core_engines, keys as core_keys, model_prefs, render as core_render,
)
from kokoro_gui.engine import cache_admin, runtime, text_extraction
from kokoro_gui.engine.lexicon import normalize_rules
from kokoro_gui.engine.presets import resolve_ir
from kokoro_gui.engines import registry as engine_registry
from kokoro_gui.engines.missing import MissingBackend
from kokoro_gui.i18n import N_, ntr, tr
from kokoro_gui.qt import document_state, fx_resolve, localize, project as project_io, spec, theme
from kokoro_gui.qt import settings as qt_settings
from kokoro_gui.qt.open_projects import OpenProject, ParkedTree
from kokoro_gui.qt.reveal import reveal
from kokoro_gui.qt.storage_dialog import StorageDialog, trim_in_background
from kokoro_gui.qt.about_dialog import (
    SHORTCUT_DESCRIPTION_PROPERTY, SHORTCUT_GROUP_PROPERTY, AboutDialog, ShortcutsDialog, device_summary,
)
from kokoro_gui.qt import keymap, preview_target, reference_moves
from kokoro_gui.qt import recording_import, resume_view
from kokoro_gui.qt.gen_queue import GenerationQueueMixin
from kokoro_gui.qt.listen_through import ListenThroughMixin
from kokoro_gui.qt.proofing import ProofMixin
from kokoro_gui.qt.subprojects import ParentStore, SubprojectsMixin
from kokoro_gui.qt.selection import SelectionModel
from kokoro_gui.qt.speaker_mapping_dialog import (
    NARRATOR, NO_SPEAKER, SpeakerMappingDialog, resolve_mapping, speaker_rows,
)
from kokoro_gui.qt.signals import EngineSignalBridge, wire_engine
from kokoro_gui.qt.workspace import SIMPLE
from kokoro_gui.qt.workspace_menu import WorkspaceMenuMixin

CONFIG_FILE = "config_qt.json"
# The whole-document path's last status line, `engine/conversion.py`: `Done! Saved: <combined file>`.
WHOLE_DOCUMENT_SAVED = "Done! Saved: "
DOCS_URL = "https://coffeemethod.github.io/KokoroGUI/"
PRESETS_DIR = "presets"
FX_PRESETS_DIR = os.path.join(PRESETS_DIR, "fx")
# The project a fresh install (or a config with no last_project) opens.
DOCUMENT_FILE = "document.json"

from kokoro_gui.audio import post  # noqa: E402
from kokoro_gui.audio.transport import MONITOR_MODES, ScheduledClip, Transport  # noqa: E402
from kokoro_gui.daw.arrangement import clip_audio_duration_s  # noqa: E402
from kokoro_gui.qt.characters_dialog import CharactersDialog  # noqa: E402
from kokoro_gui.qt.models_window import ModelsWindow  # noqa: E402
from kokoro_gui.qt.fx_presets import list_fx_preset_names  # noqa: E402
from kokoro_gui.qt.docks import (  # noqa: E402
    FXDock, LexiconDock, MixingDock, OutlineDock, OutputDock, ProofDock, QueueDock, SettingsDock, TimelineDock, TranscriptDock,
    TransportDock, VideoDock, VoiceCloneDock,
)
from kokoro_gui.qt.docks.export_dialog import (  # noqa: E402
    ExportDialog, ExportReportDialog, LoudnessDialog, run_export, run_measure_loudness,
)
from kokoro_gui.qt.timeline_view import STATUS_LABELS  # noqa: E402
from kokoro_gui.qt.welcome_dialog import WelcomeDialog  # noqa: E402
from kokoro_gui.qt.import_dialog import (  # noqa: E402
    TARGET_ADD as IMPORT_ADD, TARGET_SECTIONS as IMPORT_SECTIONS, TARGETS as IMPORT_TARGETS, ImportDialog,
)

APP_NAME = "KokoroGUI"
SCHEDULE_REBUILD_DEBOUNCE_MS = 100
# A zoom or selection change writes the resume view after this long.
VIEW_REMEMBER_DEBOUNCE_MS = 2000
# The schedule rebuild waits for the render pool to go idle, at most this long.
SCHEDULE_PREWARM_WAIT_MS = 15_000
# A generate or export that ran longer than this alerts the taskbar (and
# beeps) when it ends while the window isn't the active one.
NOTIFY_AFTER_S = 10.0
# A keystroke's timeline refresh waits this long for the next keystroke.
TIMELINE_TYPING_DEBOUNCE_MS = 60
LIBRARY_WATCH_DEBOUNCE_MS = 150


def _depth_in(tree):
    """A sort key: how deep a project sits in the parked `tree`."""
    def _depth(project):
        depth = 0
        while project is not None and project.parent_id is not None:
            parent_id = project.parent_id
            project = tree.root if tree.root.project_id == parent_id else tree.children.get(parent_id)
            depth += 1
        return depth
    return _depth


ADD_CREDITS_TIP = N_("Add opening and closing credit subprojects from the book's title, author and narrator.")
JIT_TIP = N_("With no clips in the project, play the text while it is generated instead of writing a file first.")
SPLIT_CLIP_TIP = (N_("Cut the clip under the playhead in two at the word it is on. "
                     "S does the same with the timeline focused."))
JOIN_CLIP_TIP = (N_("Merge the selected clip, or the one under the playhead, with the clip "
                    "after it. They need the same character and kind."))


class QtTTSApp(SubprojectsMixin, GenerationQueueMixin, ProofMixin, ListenThroughMixin, WorkspaceMenuMixin,
               QMainWindow):
    previewFinished = Signal(bool, str)
    themeChanged = Signal()
    exportProgress = Signal(float, str)
    exportFinished = Signal(bool, str)
    exportWrote = Signal(str)  # the mix's path, just before a successful exportFinished
    exportFiles = Signal(object, dict)  # (ExportResult, {title, path}), for the exports log
    exportReport = Signal(object, str)  # (ExportResult, preset label), when an export split, warned or failed a check
    loudnessMeasured = Signal(object, str)  # (LoudnessReport or None, note or error)
    # Background project I/O (Open's audio extraction, Save's zip write):
    # progress as (percent, detail), completion as (callback, result, error)
    # marshalled onto the GUI thread.
    projectIoProgress = Signal(float, str)
    _projectIoFinished = Signal(object)
    # Word alignment on a worker thread (phase 2, C1): progress as
    # (done, total), the result as [(clip_id, segment_id, words)].
    _wordAlignProgress = Signal(int, int)
    _wordsAligned = Signal(object)
    # Proof by ASR (plan 21): progress as (done, total) segments, the
    # result as (scored, skipped, cancelled), see proofing.py.
    _proofProgress = Signal(int, int)
    _proofFinished = Signal(object)
    # A render finished on the pool (`audio/post.py`): queued onto the GUI
    # thread, which stores it and calls the readers waiting on it.
    _rendersReady = Signal()
    # Import Recording's Whisper pass on a worker thread (phase 5 P3):
    # progress as (done, total), the result as (job, error).
    _recordingProgress = Signal(int, int)
    _recordingTranscribed = Signal(object)
    # Import Text's file read on a worker thread: (then, result, error).
    _textRead = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.resize(1600, 1000)

        os.makedirs(PRESETS_DIR, exist_ok=True)
        os.makedirs(FX_PRESETS_DIR, exist_ok=True)

        self.settings = qt_settings.load_settings(CONFIG_FILE)
        qt_settings.migrate_engine_settings(self.settings)
        # The global character library (phase 3, grill WF4-WF7/WF12).
        # `library_missing` holds the document character ids whose entry
        # the last resolve didn't find (the Characters dialog's "not found
        # here"). `_library_link_ids` is set by the one-time presets import
        # and consumed by the next `_switch_document`.
        self.character_library = character_library.CharacterLibrary()
        os.makedirs(self.character_library.root, exist_ok=True)
        self.library_missing: set = set()
        self._library_link_ids: list | None = None
        self._library_mtime = 0
        self._import_presets_once()
        self.jit_enabled = self.settings.get("jit_enabled", False)
        self.timecode_format = "%Y%m%d%H%M%S"

        # Projects (phase 4): the root the File menu opened (the last-opened
        # project, else the classic document.json next to the config, else a
        # fresh document) and any of its subprojects open beside it
        # (kokoro_gui/qt/open_projects.py). Each has a live project directory
        # (Claude/old/PLAN_tbaw_bundle.md section 3), `cache/projects/<id>/`,
        # held under an OS lock while open; every config the segment key or
        # the engine sees carries it as `project_dir`. `document`,
        # `project_dir` and `project_settings` read the `focus` project;
        # `project_path`, `project_id`, the lock, the manifest and the
        # dirty flag ("dir is ahead of the file", from autosave's digest,
        # cleared by Save) read the root.
        self.root = OpenProject(document=Document(runs=[], clips=[], tracks=[], characters=[], settings={}))
        self.children: dict = {}
        self.focus = self.root
        self.level = self.root
        # Root project id -> `ParkedTree`: a project and its open subprojects
        # the window moved away from while the queue still had work for them
        # (plan 30). Results land there and autosave writes them; the tree is
        # torn down when its last item ends.
        self.parked_projects: dict = {}
        # Child project ids whose bundle couldn't be opened (painted as
        # missing, with Relink).
        self._missing_children: set = set()
        # child id -> "ok"/"stale" for subprojects that aren't open.
        self._closed_child_states: dict = {}
        # The render step a child's batch generate hands back to, and the
        # generation queue (`gen_queue.py`) that runs the batches.
        self._pending_render_after_generate: dict = {}
        self._init_generation_queue()
        self._io_thread: threading.Thread | None = None
        # Project IO asked for while another ran: `(work, done)`, in order.
        self._io_waiting: list = []
        # Jobs beside a generate that hold the window (`begin_side_job`), and
        # the whole-document path (`start_conversion`) while it runs.
        self._side_jobs = 0
        self._converting = False
        self._pending_open_path: str | None = None
        self._closing_after_save = False
        # A generate is running (`set_ui_state`), and the window asked to
        # close while it did: it closes once the cancelled job's handler ran.
        self._generating = False
        self._close_after_cancel = False
        self._closed = False
        # Every engine a character uses stays resident (grill V3, "engine
        # follows the character"): engine id -> adapter, and its signal
        # bridge. Built on first use by `_backend_for` (`core.engines.EngineSet`,
        # which calls `_on_new_backend`); the pipeline loads once per
        # backend (`_ensure_backend_ready`).
        self._primary_engine_id = engine_registry.DEFAULT_ENGINE_ID
        self.engine_set = core_engines.EngineSet(
            lambda: self.default_engine_id, self._primary_engine_id,
            lambda backend: self._on_new_backend(backend))
        self._bridges: dict = {}
        # Schema-derived field lists per engine (`engine_settings`,
        # `_model_fields`); Options > Force refresh clears it.
        self._schema_memo: dict = {}
        # Per-clip post configs, clip durations and arrangements, keyed on
        # what they're computed from (`post_config_for_clip`,
        # `clip_duration_s`, `build_arrangement`); `_fingerprint_scope`
        # holds one app-input fingerprint per project for the length of
        # an `inputs_scope()`.
        self._post_config_memo: dict = {}
        self._duration_memo: dict = {}
        self._arrangement_memo: dict = {}
        self._schedule_memo: dict = {}
        self._fingerprint_scope = None
        self._ready_backends: set = set()
        self._ready_futures: dict = {}  # engine id -> its load's Future
        self._last_active_engine_id = None
        # The engine whose voice editor the Voices tab shows (grill EN3):
        # runtime only. A selection change moves it to the active
        # character's engine; the tab's own Engine combo moves it anywhere.
        self.voices_engine_id: str | None = None
        self._models_window = None
        self._characters_dialog = None
        self.projectIoProgress.connect(self._on_project_io_progress)
        self._projectIoFinished.connect(self._on_project_io_finished)
        self._wordAlignProgress.connect(self._on_word_align_progress)
        self._wordsAligned.connect(self._on_words_aligned)
        self._word_align_thread: threading.Thread | None = None
        self._proofProgress.connect(self._on_proof_progress)
        self._proofFinished.connect(self._on_proof_finished)
        self._init_proof()
        self._rendersReady.connect(self._on_renders_ready)
        post.set_notifier(self._rendersReady.emit)
        # `_post_inputs_fingerprint` at the last pre-warm; None until one is seen.
        self._prewarmed_inputs: str | None = None
        self._recordingProgress.connect(self._on_recording_progress)
        self._recordingTranscribed.connect(self._on_recording_transcribed)
        self._recording_thread: threading.Thread | None = None
        self._textRead.connect(self._on_text_read)
        self._text_read_thread: threading.Thread | None = None
        self._text_read_stop = threading.Event()
        self._cache_trim_thread: threading.Thread | None = None
        # Set when the user turns down the Whisper download for alignment,
        # so the next Generate doesn't ask again this session.
        self._word_align_declined = False
        # The transport dock's Dub / Original / Both choice (phase 5 D5):
        # runtime state, kept in the root project dir's `session.json`.
        self._monitor_mode = "dub"
        self.document = self._load_initial_document()

        self.selection = SelectionModel()

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self.save_settings)

        # Writes `session.json["view"]` (`_remember_view`).
        self._view_timer = QTimer(self)
        self._view_timer.setSingleShot(True)
        self._view_timer.setInterval(VIEW_REMEMBER_DEBOUNCE_MS)
        self._view_timer.timeout.connect(self._remember_view)
        # The playhead a reopened project resumes at, applied once the
        # transport has its schedule (`_rebuild_transport_schedule`).
        self._resume_playhead_s: float | None = None
        self._view_saved_on_close = False

        self._schedule_timer = QTimer(self)
        self._schedule_timer.setSingleShot(True)
        self._schedule_timer.setInterval(SCHEDULE_REBUILD_DEBOUNCE_MS)
        self._schedule_timer.timeout.connect(self._on_schedule_timer)
        self._schedule_waited_ms = 0
        # Typing asks for a timeline refresh through this timer, so a burst
        # of keystrokes costs one (`request_timeline_refresh`).
        self._timeline_timer = QTimer(self)
        self._timeline_timer.setSingleShot(True)
        self._timeline_timer.setInterval(TIMELINE_TYPING_DEBOUNCE_MS)
        # Looked up at fire time, like every other caller of refresh_timeline.
        self._timeline_timer.timeout.connect(lambda: self.refresh_timeline())

        # Another window (or process) editing the library reaches this one:
        # a directory change re-resolves the open document, debounced so
        # one save's .tmp + os.replace is one pass.
        self._library_timer = QTimer(self)
        self._library_timer.setSingleShot(True)
        self._library_timer.setInterval(LIBRARY_WATCH_DEBOUNCE_MS)
        self._library_timer.timeout.connect(self._on_library_changed_on_disk)
        self._library_watcher = QFileSystemWatcher(self)
        self._library_watcher.addPath(os.path.abspath(self.character_library.root))
        self._library_watcher.directoryChanged.connect(lambda _path: self._library_timer.start())

        self.welcome_dialog: WelcomeDialog | None = None
        self.transcript_dock: TranscriptDock | None = None
        self.settings_dock: SettingsDock | None = None
        self.fx_dock: FXDock | None = None
        self.lexicon_dock: LexiconDock | None = None
        self.outline_dock: OutlineDock | None = None
        self.proof_dock: ProofDock | None = None
        self.mixing_dock: MixingDock | None = None
        self._preview_path: str | None = None
        self._preview_status_timer = QTimer(self)  # clears "Playing preview..." when the sound ends
        self._preview_status_timer.setSingleShot(True)
        self._preview_status_timer.timeout.connect(self._clear_preview_status)
        self._spell_cache: dict = {}  # (language, extra words) -> daw.spell.Dictionary or None
        self.voice_clone_dock: VoiceCloneDock | None = None
        self.timeline_dock: TimelineDock | None = None
        self.transport_dock: TransportDock | None = None
        self.video_dock: VideoDock | None = None
        self.output_dock: OutputDock | None = None

        # --- Engines: one resident backend per engine id in use ---
        # The storage dirs first (private, see runtime.prepare_storage), then
        # the default engine, or any installed one when it isn't.
        runtime.prepare_storage()
        first = self._backend_for(self.default_engine_id)
        for engine_id in engine_registry.list_engines():
            if first is not None:
                break
            first = self._backend_for(engine_id)
        if first is None:
            raise RuntimeError(tr("No TTS engine could be loaded; see the install section of the README."))
        self._install_segment_key_fn()
        self._install_nested_state_fn(self.root)

        self.previewFinished.connect(self._on_preview_finished)
        self.exportProgress.connect(self._on_export_progress)
        self.exportFinished.connect(self._on_export_finished)
        self.exportWrote.connect(self._on_export_wrote)
        self.exportReport.connect(self._on_export_report)
        self.exportFiles.connect(self._on_export_files)
        self.loudnessMeasured.connect(self._on_loudness_measured)
        self._loudness_dialog = None
        self._last_export_path: str | None = None
        self.exports_log_file = exports_log.log_path(CONFIG_FILE)

        # Theme before any custom-painted widget exists, so their first
        # paint already reads the right palette.
        theme.apply(QApplication.instance(), self.settings.get("theme", theme.DEFAULT_THEME))

        # Transport (section 5) before the docks: the Timeline dock wires
        # its playhead to transport.positionChanged at construction.
        self.transport = Transport(self)
        self.transport.positionChanged.connect(self._on_transport_position)
        # Record guide take's panel (plan 31), made on first use.
        self.guide_take_panel = None
        self.transport.stateChanged.connect(self._on_transport_state)

        self._build_menu_bar()
        self._build_docks()
        self._build_shortcuts()

        self._start_workspaces()

        self._arrangement = None
        self._rebuild_transport_schedule()
        self._update_window_title()

        self.set_status(self._first_launch_device_notice() or tr("Initializing engine..."))
        if self._launch_workspace_notice:
            self.set_status(self._launch_workspace_notice, "warning")
        # Focus first: a nested block's child becomes the docks' document
        # before the active engine is read.
        self.selection.changed.connect(self._on_selection_for_focus)
        self.selection.changed.connect(self._on_active_backend_maybe_changed)
        self._last_active_engine_id = self.backend.id
        for engine_id in self._document_engine_ids(self.document):
            self._ensure_backend_ready(self._backend_for(engine_id))

        for backend in list(self._backends.values()):
            backend.on_project_opened(self.project_dir, {})
        self.trim_segment_cache_async()
        if self._pending_open_path:
            path, self._pending_open_path = self._pending_open_path, None
            self.open_project(path)

    # --- the open projects (phase 4) ---------------------------------------

    @property
    def document(self):
        return self.focus.document

    @document.setter
    def document(self, value) -> None:
        self.focus.document = value

    @property
    def project_dir(self):
        return self.focus.project_dir

    @project_dir.setter
    def project_dir(self, value) -> None:
        self.focus.project_dir = value

    @property
    def project_settings(self) -> dict:
        return self.focus.project_settings

    @project_settings.setter
    def project_settings(self, value) -> None:
        self.focus.project_settings = value

    @property
    def project_path(self):
        return self.root.path

    @project_path.setter
    def project_path(self, value) -> None:
        self.root.path = value

    @property
    def project_id(self):
        return self.root.project_id

    @project_id.setter
    def project_id(self, value) -> None:
        self.root.project_id = value

    @property
    def _project_lock(self):
        return self.root.lock

    @_project_lock.setter
    def _project_lock(self, value) -> None:
        self.root.lock = value

    @property
    def _project_manifest(self) -> dict:
        return self.root.manifest

    @_project_manifest.setter
    def _project_manifest(self, value) -> None:
        self.root.manifest = value

    @property
    def _project_dirty(self) -> bool:
        return self.root.dirty

    @_project_dirty.setter
    def _project_dirty(self, value) -> None:
        self.root.dirty = value

    @property
    def projects(self) -> dict:
        """Every open project by id: the root and its open subprojects."""
        out = {self.root.project_id: self.root}
        out.update(self.children)
        return out

    def project_of_clip_id(self, clip_id):
        """The open project whose document has a clip with `clip_id`, or
        None. Focus, level and root first; a parked project last."""
        seen = []
        for project in (self.focus, self.level, self.root, *self.children.values(), *self.parked_project_list()):
            if project in seen:
                continue
            seen.append(project)
            if project.document.get_clip(clip_id) is not None:
                return project
        return None

    def project_for(self, clip):
        """The open project whose document holds `clip`: focus, level and
        root first (almost always one of them), then the other children,
        then a parked project's (plan 30)."""
        if clip is None:
            return self.focus
        seen = []
        for project in (self.focus, self.level, self.root, *self.children.values(), *self.parked_project_list()):
            if project in seen:
                continue
            seen.append(project)
            if any(c is clip for c in project.document.clips):
                return project
        return self.focus

    # --- project bootstrap ------------------------------------------------

    def _load_initial_document(self):
        """The window starts on an Untitled project in a fresh project dir.
        The last project (or the 4.0-preview `document.json` next to the
        config, which migrates to `document.tbaw`) is opened right after
        the docks exist, since Open extracts on a thread with progress on
        the transport bar. Characters for a first run come from the
        character library."""
        candidates = []
        last = self.settings.get("last_project")
        if last and os.path.isfile(last):
            candidates.append(last)
        if os.path.isfile(DOCUMENT_FILE):
            candidates.append(DOCUMENT_FILE)
        self._pending_open_path = candidates[0] if candidates else None
        self.project_path = None
        self.project_settings = {}
        if self._pending_open_path:
            # A placeholder until the Open lands.
            document = Document(runs=[], clips=[], tracks=[], characters=[], settings={})
        else:
            # A fresh document's Default character speaks with the default
            # engine's voice.
            seed = {**self.settings, "voice": self.engine_settings(self.default_engine_id).get("voice")}
            document = document_state.load_or_create_document(DOCUMENT_FILE, seed, self.character_library)
            self._resolve_library_into(document)
        self._begin_untitled_project_dir(document)
        return document

    def _import_presets_once(self) -> None:
        """Phase 3 migration: the first launch with the library copies every
        `presets/*.json` into it (the files stay) and remembers the ids so
        the project opened next can link its characters that match one
        exactly. `settings["library_imported"]` makes it one-time."""
        if self.settings.get("library_imported"):
            return
        try:
            self._library_link_ids = import_presets_to_library(PRESETS_DIR, self.character_library)
        except OSError:
            # The flag stays unset, so the next launch tries again.
            self._library_link_ids = None
            return
        self.settings["library_imported"] = True

    # --- character library ------------------------------------------------

    def _resolve_library_into(self, document) -> character_library.ResolveReport:
        report = character_library.resolve_characters(document, [self.character_library])
        # A project-scope character in the root is its own store (NP3).
        report.missing = [cid for cid in report.missing
                          if not character_library.is_project_scope_id(
                              getattr(document.get_character(cid), "library_id", None))]
        self.library_missing = set(report.missing)
        self._library_mtime = self.character_library.mtime()
        return report

    def resolve_library(self, refresh: bool = True) -> character_library.ResolveReport:
        """Re-reads every linked character of every open project (the live
        link, WF5): the root from the library, each subproject from the
        root's characters first, then the library (NP3). With `refresh`, a
        change reaches the editor, transcript, timeline and autosave through
        `on_characters_changed`. Returns the focus project's report."""
        root_report = self._resolve_library_into(self.root.document)
        reports = {self.root.project_id: root_report}
        missing = set(root_report.missing)
        changed = bool(root_report.changed)
        for child in self.children.values():
            report = character_library.resolve_characters(
                child.document, [ParentStore(self.root.document), self.character_library])
            reports[child.project_id] = report
            missing |= set(report.missing)
            changed = changed or bool(report.changed)
        self.library_missing = missing
        if changed and refresh:
            self.on_characters_changed()
        return reports.get(self.focus.project_id, root_report)

    def character_scope(self, character) -> str:
        """NP3's three scopes plus the orphan: "global" (the library has its
        `library_id`), "project" (the root document has a character with it,
        minted at project scope), "local" (no `library_id`), or "missing"
        (linked, but neither store has it on this machine)."""
        library_id = character.library_id if character is not None else None
        if not library_id:
            return "local"
        if self.character_library.get(library_id) is not None:
            return "global"
        if character_library.is_project_scope_id(library_id) and \
                any(c.library_id == library_id for c in self.root.document.characters):
            return "project"
        return "missing"

    def _on_library_changed_on_disk(self) -> None:
        if self.character_library.mtime() == self._library_mtime:
            return
        self.resolve_library()

    def _begin_untitled_project_dir(self, document) -> None:
        """New: a fresh dir with an empty `document.json` and the lock, so an
        Untitled project has somewhere to generate into before its first
        Save (Claude/old/PLAN_tbaw_bundle.md section 3)."""
        root = self.root

        def _locked(project_dir, project_id, lock):
            root.lock = lock
            root.project_dir = project_dir
            root.project_id = project_id
            root.manifest = {}

        project_io.begin_project_dir(document, root.project_settings, on_locked=_locked)
        self._project_dirty = False

    def _backend_for(self, engine_id: str):
        """The resident adapter for `engine_id`, built once and kept, with
        its callbacks wired to the app (building one starts its worker
        thread but loads no model), or None for an engine that isn't
        registered."""
        return self.engine_set.get(engine_id)

    @property
    def _backends(self) -> dict:
        """The engine set's resident adapters, engine id -> adapter (the
        dict itself, not a copy)."""
        return self.engine_set.resident

    def _on_new_backend(self, backend) -> None:
        """`EngineSet`'s callback for an adapter it just built: wire its
        signals to the app and tell it which project is open."""
        self._add_backend(backend)
        backend.on_project_opened(self.project_dir, self._engine_meta(backend.id))

    def _add_backend(self, backend) -> None:
        bridge = EngineSignalBridge()
        wire_engine(backend, bridge)
        self._connect_bridge(bridge)
        self._bridges[backend.id] = bridge

    def _ensure_backend_ready(self, backend) -> None:
        """Loads `backend`'s pipeline once (the model, for Audio8), on its
        own worker, in that engine's own language."""
        if backend is None or backend.id in self._ready_backends:
            return
        self._ready_backends.add(backend.id)
        lang_code = self.engine_settings(backend.id).get("lang_code")
        self._ready_futures[backend.id] = backend.ensure_ready(lang_code, device=self.settings.get("device", "auto"))

    def load_state(self, backend) -> str:
        """"ready", "loading" or "failed", starting a load that never ran. A
        failed one is forgotten, so the next call tries again."""
        if backend.is_ready():
            return "ready"
        future = self._ready_futures.get(backend.id)
        if backend.id in self._ready_backends and future is not None and future.done():
            self._ready_backends.discard(backend.id)
            self._ready_futures.pop(backend.id, None)
            return "failed"
        self._ensure_backend_ready(backend)
        return "loading"

    def engine_settings(self, engine_id: str) -> dict:
        """The per-engine settings of `engine_id` (grill EN5): the schema
        defaults of every field that isn't shared (`lang_code`,
        `num_threads`, the "Model" group, ...), overlaid with
        `settings["engines"][engine_id]`. A stored value for a key the
        schema no longer has is dropped."""
        return core_engines.engine_settings(self.settings, engine_id, self._schema_memo)

    def _model_fields(self, backend) -> tuple:
        """`(key, default)` for each field in the backend's "Model" schema
        group, memoized per adapter class (every schema is a static list;
        Options > Force refresh drops the memo)."""
        return core_engines.model_fields(backend, self._schema_memo)

    def set_engine_setting(self, engine_id: str, key: str, value) -> None:
        """Stores one per-engine value and schedules the config save."""
        engines = self.settings.setdefault("engines", {})
        engines.setdefault(engine_id, {})[key] = value
        self.schedule_save()

    @property
    def backends(self) -> dict:
        """Every resident backend, engine id -> adapter."""
        return dict(self._backends)

    def _document_engine_ids(self, document) -> list:
        """The engine ids `document`'s characters use, the default engine
        first, registered ones only."""
        known = set(engine_registry.list_engines())
        ids = [self.default_engine_id] if self.default_engine_id in known else []
        for character in getattr(document, "characters", []) or []:
            engine_id = character.backend_id or self._primary_engine_id
            if engine_id in known and engine_id not in ids:
                ids.append(engine_id)
        return ids

    def backend_for_character(self, character):
        """The adapter a character generates with: its `backend_id` (no id
        means the primary engine). An engine this install doesn't have gets
        a `MissingBackend` (grill EN6): the character keeps its engine, its
        clips play and don't generate. With no character at all, the default
        engine."""
        return self.engine_set.for_character(character)

    def _missing_backend(self, engine_id: str) -> MissingBackend:
        """One `MissingBackend` per engine id, kept (not in `_backends`: Save's
        asset collection and the job/cancel loops only see real engines)."""
        return self.engine_set.missing(engine_id)

    def cannot_generate(self, clip, project=None) -> str | None:
        """Why `clip` can't generate here, or None: its engine isn't
        installed (grill EN6)."""
        backend = self.backend_for(clip, project)
        return backend.message if isinstance(backend, MissingBackend) else None

    def backend_for(self, clip, project=None):
        """The adapter `clip` generates with: its character's engine."""
        if clip is None:
            return self.backend_for_character(None)
        document = (project or self.project_for(clip)).document
        return self.engine_set.for_clip(document, clip)

    def active_character(self):
        """The character the selection points at (a clip's, or a lane's),
        else the document's first character, else None."""
        document = self.document
        selection = getattr(self, "selection", None)
        if selection is not None:
            if selection.kind == "clip":
                clip = document.get_clip(selection.selected_clip_id)
                if clip is not None and document.get_character(clip.character_id) is not None:
                    return document.get_character(clip.character_id)
            elif selection.kind == "character":
                character = document.get_character(selection.selected_character_id)
                if character is not None:
                    return character
        return document.characters[0] if document.characters else None

    @property
    def backend(self):
        """The active backend: the engine of `active_character()`. What the
        Settings tab's schema form, the Voices tab, Preview and the
        whole-document path use; a clip always generates with
        `backend_for(clip)`."""
        return self.backend_for_character(self.active_character())

    @property
    def engine(self):
        """The active backend's engine object. For tests and tooling; the GUI
        itself only talks to the adapter (`backend`)."""
        return self.backend.engine

    def voices_backend(self):
        """The engine whose voice editor the Voices tab shows
        (`voices_engine_id`), or the active engine before one is set."""
        if self.voices_engine_id:
            backend = self._backend_for(self.voices_engine_id)
            if backend is not None:
                return backend
        return self.backend

    @staticmethod
    def voice_editor_engines() -> list:
        """Engine ids that have a voice editor (mixing or cloning), in
        registry order: what the Voices tab's Engine combo lists."""
        out = []
        for engine_id in engine_registry.list_engines():
            caps = engine_registry.get_capabilities(engine_id)
            if getattr(caps, "supports_voice_mixing", False) or getattr(caps, "supports_voice_cloning", False):
                out.append(engine_id)
        return out

    def _follow_active_for_voices(self) -> bool:
        """Grill EN3: the Voices tab follows the active character's engine.
        An engine with no voice editor (Dummy) leaves the tab where it is,
        so the tab and its Engine combo stay reachable. True when it moved."""
        editors = self.voice_editor_engines()
        target = self.backend.id if self.backend.id in editors else self.voices_engine_id
        if target is None and editors:
            target = editors[0]
        if target == self.voices_engine_id:
            return False
        self.voices_engine_id = target
        return True

    def set_voices_engine(self, engine_id: str) -> None:
        """The Voices tab's Engine combo: show `engine_id`'s voice editor
        without touching any character. The next selection change moves it
        back to the active character's engine."""
        if engine_id not in self.voice_editor_engines() or engine_id == self.voices_engine_id:
            return
        backend = self._backend_for(engine_id)
        if backend is None:
            return
        self.voices_engine_id = engine_id
        self._sync_mixing_dock()
        self._sync_voice_clone_dock()
        dock = self.mixing_dock if backend.capabilities.supports_voice_mixing else self.voice_clone_dock
        if dock is not None:
            dock.show()
            dock.raise_()

    def refresh_voice_choices(self) -> None:
        """After a voice editor saves or deletes a voice: every voice list
        that could show it (the Settings form, an open Edit > Characters).
        A re-saved voice file changes the keys of the clips that use it, so
        the file checks start over (`revision.FILES`)."""
        revision.bump_files()
        if self.settings_dock is not None and self.settings_dock.schema_form is not None:
            self.settings_dock.refresh_voice_choices()
        if self._characters_dialog is not None:
            self._characters_dialog.refresh_voices()

    @property
    def bridge(self):
        return self._bridges[self.backend.id]

    def set_character_engine(self, character, engine_id: str, *, carry: bool = True, transcripts=None,
                             parent=None) -> bool:
        """The model pickers (Voice & Clip, Edit > Characters, Options >
        Models): `character` generates with `engine_id` from now on. The
        backend is made resident and its pipeline loads. Between two cloning
        engines the References of its voice and variants go along
        (`reference_moves.carry_voices`, which may ask, and a Cancel there
        changes nothing; `carry=False` is for a caller that picks the voice
        itself). Otherwise the voice follows grill EN2
        (`_voice_after_engine_change`) and variants stay. Not undoable. Refused
        while another job runs, for an unknown engine, and while a generate
        runs that uses the character's engine or `engine_id` (the engine
        would load under the worker)."""
        if self.generate_blocked():
            QMessageBox.warning(self, tr("Busy"), tr("Cancel the current job before changing a character's engine."))
            return False
        if self.is_generating():
            in_use = self.generating_engine_ids()
            if in_use is None or {engine_id, character.backend_id} & in_use:
                QMessageBox.warning(self, tr("Busy"), tr("A generate is using this engine. Wait for it to finish, or "
                                                     "cancel it, before changing the character's engine."))
                return False
        backend = self._backend_for(engine_id)
        if backend is None:
            return False
        renamed = {}
        if carry:
            renamed = reference_moves.carry_voices(self, character, backend, transcripts, parent)
            if renamed is None:
                return False
        character.backend_id = engine_id
        voice = character.preset_data.get("voice")
        voice = self._voice_after_engine_change(renamed.get(voice, voice), backend)
        if renamed:
            character.variants = {k: renamed.get(v, v) for k, v in (character.variants or {}).items()}
        if voice:
            character.preset_data["voice"] = voice
        else:
            character.preset_data.pop("voice", None)
        self._ensure_backend_ready(backend)
        self._on_active_backend_maybe_changed(force=True)
        if renamed:
            self.refresh_voice_choices()
        self.commit_character_edit(character)
        return True

    def _voice_after_engine_change(self, voice, backend):
        """Grill EN2: `voice` stays when `backend` lists it (in any of its
        languages); else the engine's schema default when it lists that,
        else its first voice for its language, else None (Audio8 with no
        references)."""
        listed = {v.id for v in backend.get_voices(None)}
        if voice and voice in listed:
            return voice
        field = next((f for f in backend.get_config_schema() if f.key == "voice"), None)
        if field is not None and field.default and field.default in listed:
            return field.default
        voices = self.get_all_voices(backend=backend)
        return voices[0] if voices else None

    def commit_character_edit(self, character, write_through: bool = True) -> None:
        """After any edit to a character (Edit > Characters, the Settings
        tab's character scope, an engine switch): a linked character's
        voice, FX, color, engine and variants go to its library entry (WF5)
        or, in a subproject, to the root's project-scope record (NP3); the
        open documents re-resolve so every record linked to it follows; then
        the editor, transcript, timeline and autosave refresh.
        `write_through=False` is for edits that stay in this project (a
        rename, an add)."""
        if write_through and character is not None and character.library_id:
            scope = self.character_scope(character)
            in_subproject = getattr(self.focus, "parent_id", None) is not None
            if scope == "global" and character_library.write_through(character, self.character_library):
                self.resolve_library(refresh=False)
            elif scope == "project" and in_subproject:
                root_record = next(c for c in self.root.document.characters
                                   if c.library_id == character.library_id)
                for name in character_library.RESOLVED_FIELDS:
                    setattr(root_record, name, copy.deepcopy(getattr(character, name)))
                self.resolve_library(refresh=False)
            elif scope == "project":
                self.resolve_library(refresh=False)
        self.on_characters_changed()

    @property
    def default_engine_id(self) -> str:
        """The engine new characters get (grill EN1/EN4):
        `settings["default_engine"]` when it's registered, else the primary
        engine."""
        engine_id = self.settings.get("default_engine")
        return engine_id if engine_id in engine_registry.list_engines() else self._primary_engine_id

    def set_default_engine(self, engine_id: str) -> None:
        """The Settings tab's Engine row with nothing selected."""
        if engine_id not in engine_registry.list_engines():
            return
        self._set_setting("default_engine", engine_id)

    def engine_choices(self) -> list:
        """`[(display name, engine id), ...]` in the order every engine
        picker lists them (the Settings row, Edit > Characters): the
        installed engines, then one a character in the open document uses
        that isn't installed, as "<name> (not installed)" (grill EN6)."""
        choices = [(engine_registry.get_display_name(e), e) for e in engine_registry.list_engines()]
        known = {e for _label, e in choices}
        for character in self.document.characters:
            engine_id = character.backend_id or self._primary_engine_id
            if engine_id not in known:
                known.add(engine_id)
                choices.append((self._missing_backend(engine_id).display_name, engine_id))
        return choices

    def make_character(self, name: str, highlight_color: str) -> Character:
        """A new local character on `default_engine_id` with that engine's
        default voice (grill EN4): Edit > Characters' Add and a new speaker
        from subtitle import. The engine is made resident and loads."""
        backend = self._backend_for(self.default_engine_id) or self._backends[self._primary_engine_id]
        self._ensure_backend_ready(backend)
        return core_engines.new_character(name, highlight_color, backend, self.engine_settings(backend.id))

    def _on_active_backend_maybe_changed(self, force: bool = False) -> None:
        """The selection moved: when the active engine changed, the
        Settings schema follows (the dock rebuilds on selection anyway),
        and the Voices tab and the JIT action follow here."""
        engine_id = self.backend.id
        voices_moved = self._follow_active_for_voices()
        if not force and engine_id == self._last_active_engine_id and not voices_moved:
            return
        self._last_active_engine_id = engine_id
        if self.settings_dock is not None and force:
            self.settings_dock.rebuild_schema_form()
        if self.settings_dock is not None:
            self._sync_mixing_dock()
            self._sync_voice_clone_dock()
            self._sync_jit_action_enabled()

    # --- construction -----------------------------------------------------

    def _connect_bridge(self, bridge: EngineSignalBridge) -> None:
        bridge.status.connect(self.on_engine_status)
        bridge.progress.connect(self.on_engine_progress)
        bridge.finished.connect(self.on_engine_finish)

    def _disconnect_bridge(self, bridge: EngineSignalBridge) -> None:
        try:
            bridge.status.disconnect(self.on_engine_status)
            bridge.progress.disconnect(self.on_engine_progress)
            bridge.finished.disconnect(self.on_engine_finish)
        except Exception:
            pass

    def _build_menu_bar(self) -> None:
        bar = self.menuBar()

        # File
        self.file_menu = bar.addMenu(tr("&File"))
        self.new_action = self._action(tr("&New"), self.new_project, QKeySequence.StandardKey.New)
        self.new_action.setToolTip(tr("Start an empty project."))
        self.new_subproject_action = self._action(tr("New &Subproject"), self.new_subproject_from_selection)
        self.new_subproject_action.setToolTip(tr("Move the selected text into a subproject, such as a chapter. "
                                                 "With nothing selected, add an empty one."))
        self.open_action = self._action(tr("&Open..."), self.open_project_dialog, QKeySequence.StandardKey.Open)
        self.open_action.setToolTip(tr("Open a .tbaw project."))
        self.recent_menu = self.file_menu.addMenu(tr("Recent"))
        self.welcome_action = self._action(tr("&Welcome..."), self.show_welcome)
        self.welcome_action.setToolTip(tr("Show the welcome window with your recent projects."))
        self.save_action = self._action(tr("&Save"), self.save_project, QKeySequence.StandardKey.Save)
        self.save_action.setToolTip(tr("Save the project to its file."))
        self.save_as_action = self._action(tr("Save &As..."), self.save_project_as_dialog,
                                           QKeySequence.StandardKey.SaveAs)
        self.save_as_action.setToolTip(tr("Save the project to a new file."))
        self.file_menu.insertAction(self.recent_menu.menuAction(), self.new_action)
        self.file_menu.insertAction(self.recent_menu.menuAction(), self.new_subproject_action)
        self.add_subproject_action = self._action(tr("Add Su&bproject..."), self.add_subproject_dialog)
        self.add_subproject_action.setToolTip(tr("Put another project file into this one as a subproject."))
        self.file_menu.insertAction(self.recent_menu.menuAction(), self.add_subproject_action)
        self.new_from_template_action = self._action(tr("New from &Template..."), self.new_from_template_dialog)
        self.new_from_template_action.setToolTip(tr("Start a project from a template you saved."))
        self.file_menu.insertAction(self.recent_menu.menuAction(), self.new_from_template_action)
        self.file_menu.insertAction(self.recent_menu.menuAction(), self.open_action)
        self.file_menu.addAction(self.welcome_action)
        self.file_menu.addSeparator()
        self.file_menu.addAction(self.save_action)
        self.file_menu.addAction(self.save_as_action)
        self.save_as_template_action = self._action(tr("Save as Temp&late..."), self.save_as_template_dialog)
        self.save_as_template_action.setToolTip(tr("Keep this project's settings, library characters and "
                                                   "subprojects as a template for new projects."))
        self.file_menu.addAction(self.save_as_template_action)
        self.show_in_folder_menu = self.file_menu.addMenu(tr("Show in Fol&der"))
        self.show_project_file_action = self._action(
            tr("&Project File"), lambda: self._reveal_path(self.project_path))
        self.show_working_folder_action = self._action(
            tr("&Working Folder"), lambda: self._reveal_path(self.root.project_dir))
        self.show_last_export_action = self._action(
            tr("Last &Export"), lambda: self._reveal_path(self._last_export_path))
        for action in (self.show_project_file_action, self.show_working_folder_action,
                       self.show_last_export_action):
            self.show_in_folder_menu.addAction(action)
        self.show_in_folder_menu.aboutToShow.connect(self._sync_show_in_folder_actions)
        self._sync_show_in_folder_actions()
        self.file_menu.addSeparator()
        self.import_text_action = self._action(tr("Import &Text..."), self.import_text_dialog)
        self.import_text_action.setToolTip(tr("Bring in a .txt, .pdf or .epub, with cleanup rules and a choice "
                                              "of sections."))
        self.file_menu.addAction(self.import_text_action)
        self.import_subtitles_action = self._action(tr("Import S&ubtitles..."), self.import_subtitles_dialog)
        self.import_subtitles_action.setToolTip(tr("Turn a subtitle file into clips placed at each cue's time, "
                                                   "for dubbing."))
        self.file_menu.addAction(self.import_subtitles_action)
        self.import_audio_action = self._action(tr("Import Au&dio..."), self.import_audio_dialog)
        self.import_audio_action.setToolTip(tr("Add an audio file as a music bed, or as a recording to edit as text."))
        self.file_menu.addAction(self.import_audio_action)
        self.import_source_track_action = self._action(tr("Import Sou&rce Track..."), self.import_source_track_dialog)
        self.import_source_track_action.setToolTip(tr("Add the original dialogue, so you can compare it with the dub."))
        self.file_menu.addAction(self.import_source_track_action)
        self.load_video_action = self._action(tr("Load &Video..."), self.load_video_dialog)
        self.load_video_action.setToolTip(tr("Show a reference video that follows the timeline."))
        self.file_menu.addAction(self.load_video_action)
        self.add_credits_action = self._action(tr("Add &Credits..."), self.add_credits_dialog)
        self.add_credits_action.setToolTip(tr(ADD_CREDITS_TIP))
        self.file_menu.addAction(self.add_credits_action)
        self.file_menu.aboutToShow.connect(self._sync_add_credits_action)
        self.export_action = self._action(tr("&Export..."), self.export_dialog, "Ctrl+E")
        self.export_action.setToolTip(tr("Write the arrangement to audio files."))
        self.file_menu.addAction(self.export_action)
        self.measure_loudness_action = self._action(tr("&Measure Loudness..."), self.measure_loudness)
        self.measure_loudness_action.setToolTip(tr("Mix the project and report its loudness and peaks. Nothing "
                                                   "is written."))
        self.file_menu.addAction(self.measure_loudness_action)
        self.file_menu.addSeparator()
        self.quit_action = self._action(tr("&Quit"), self.close, QKeySequence.StandardKey.Quit)
        self.quit_action.setToolTip(tr("Close KokoroGUI."))
        self.file_menu.addAction(self.quit_action)
        self._rebuild_recent_menu()

        # Edit
        self.edit_menu = bar.addMenu(tr("&Edit"))
        self.undo_action = self._action(tr("Undo"), self.undo, QKeySequence.StandardKey.Undo)
        self.undo_action.setToolTip(tr("Undo the last edit."))
        self.redo_action = self._action(tr("Redo"), self.redo, QKeySequence.StandardKey.Redo)
        self.redo_action.setToolTip(tr("Redo the edit you undid."))
        self.edit_menu.addAction(self.undo_action)
        self.edit_menu.addAction(self.redo_action)
        self.edit_menu.addSeparator()
        self.cut_action = self._action(tr("Cu&t"), lambda: self._editor_call("cut"))
        self.cut_action.setToolTip(tr("Cut the selected transcript text."))
        self.copy_action = self._action(tr("&Copy"), lambda: self._editor_call("copy"))
        self.copy_action.setToolTip(tr("Copy the selected transcript text."))
        self.paste_action = self._action(tr("&Paste"), lambda: self._editor_call("paste"))
        self.paste_action.setToolTip(tr("Paste into the transcript at the caret."))
        for a in (self.cut_action, self.copy_action, self.paste_action):
            self.edit_menu.addAction(a)
        self.edit_menu.addSeparator()
        # Ctrl+F, Ctrl+H, F3 and Shift+F3 are rows of keymap.KEYS.
        self.find_action = self._action(tr("Fin&d..."), self.find_in_transcript)
        self.find_action.setToolTip(tr("Search the transcript and the open subprojects (Ctrl+F)."))
        self.find_replace_action = self._action(tr("Find and &Replace..."), self.replace_in_transcript)
        self.find_replace_action.setToolTip(tr("Search and replace in the transcript and the open subprojects "
                                               "(Ctrl+H)."))
        self.find_next_action = self._action(tr("Find &Next"), self.find_next_match)
        self.find_next_action.setToolTip(tr("Go to the next match (F3)."))
        self.find_previous_action = self._action(tr("Find Pre&vious"), self.find_previous_match)
        self.find_previous_action.setToolTip(tr("Go to the previous match (Shift+F3)."))
        for a in (self.find_action, self.find_replace_action, self.find_next_action, self.find_previous_action):
            self.edit_menu.addAction(a)
        self.edit_menu.addSeparator()
        self.split_clip_action = self._action(tr("&Split Clip at Playhead"), self.split_clip_at_playhead)
        self.split_clip_action.setToolTip(tr(SPLIT_CLIP_TIP))
        self.join_clip_action = self._action(tr("&Join with Next Clip"), self.join_selected_with_next)
        self.join_clip_action.setToolTip(tr(JOIN_CLIP_TIP))
        self.edit_menu.addAction(self.split_clip_action)
        self.edit_menu.addAction(self.join_clip_action)
        self.edit_menu.aboutToShow.connect(self._sync_split_join_actions)
        self.edit_menu.addSeparator()
        self.remove_fillers_action = self._action(tr("Remove &Filler Words..."), self.remove_filler_words)
        self.remove_fillers_action.setToolTip(tr("Find um, uh and the like in the imported recordings, pick the ones "
                                                 "to cut, and remove them with their audio in one undo step."))
        self.edit_menu.addAction(self.remove_fillers_action)
        self.attribute_dialogue_action = self._action(tr("&Attribute Dialogue..."), self.attribute_dialogue)
        self.attribute_dialogue_action.setToolTip(tr("Find the quotes in the transcript, guess who speaks each from "
                                                     "its speech tag, review the guesses and assign them in one "
                                                     "undo step."))
        self.edit_menu.addAction(self.attribute_dialogue_action)
        self.edit_menu.addSeparator()
        self.characters_action = self._action(tr("&Characters..."), self.open_characters_dialog)
        self.characters_action.setToolTip(tr("Create characters and pick each one's engine, voice, FX and color."))
        self.edit_menu.addAction(self.characters_action)

        # Options
        # No Engine menu: each character picks its engine in Edit >
        # Characters (grill V3).
        self.options_menu = bar.addMenu(tr("&Options"))
        self.settings_window_action = self._action(tr("&Settings..."), self.open_settings_window, "Ctrl+,")
        self.settings_window_action.setToolTip(tr("Program and project settings: generation, performance, "
                                                  "pacing, tracks, timecode."))
        self.options_menu.addAction(self.settings_window_action)
        self.models_action = self._action(tr("&Models..."), lambda: self.open_models_window())
        self.models_action.setToolTip(tr("See every model and who uses it, pick your favorites, and compare a cloned "
                                         "voice on two of them."))
        self.options_menu.addAction(self.models_action)
        self.options_menu.addSeparator()
        self.device_menu = self.options_menu.addMenu(tr("Device"))
        self.device_group = QActionGroup(self)
        self.device_group.setExclusive(True)
        self.device_actions: dict = {}
        self.detected_device_action = self.device_menu.addAction(tr("Detected: {device_summary}",
                                                                    device_summary=device_summary()))
        self.detected_device_action.setToolTip(tr("The fastest device torch found on this machine."))
        self.detected_device_action.setEnabled(False)
        self.device_menu.addSeparator()
        cuda_ok = self._cuda_available()
        for device_id, label in (("auto", tr("Auto")), ("cpu", tr("CPU")), ("cuda", tr("CUDA"))):
            action = QAction(label, self)
            action.setToolTip(tr("Run the engines on this device. Auto uses CUDA when torch finds it."))
            action.setCheckable(True)
            action.setChecked(self.settings.get("device", "auto") == device_id)
            if device_id == "cuda" and not cuda_ok:
                action.setEnabled(False)
                action.setToolTip(tr("torch reports no CUDA device"))
            action.triggered.connect(lambda checked=False, d=device_id: self.set_device(d))
            self.device_group.addAction(action)
            self.device_menu.addAction(action)
            self.device_actions[device_id] = action

        self.theme_menu = self.options_menu.addMenu(tr("Theme"))
        self.theme_group = QActionGroup(self)
        self.theme_group.setExclusive(True)
        self.theme_actions: dict = {}
        for theme_id, label in (("light", tr("Light")), ("dark", tr("Dark"))):
            action = QAction(label, self)
            action.setToolTip(tr("Use these colors."))
            action.setCheckable(True)
            action.setChecked(self.settings.get("theme", theme.DEFAULT_THEME) == theme_id)
            action.triggered.connect(lambda checked=False, t=theme_id: self.set_theme(t))
            self.theme_group.addAction(action)
            self.theme_menu.addAction(action)
            self.theme_actions[theme_id] = action

        self.language_menu = self.options_menu.addMenu(tr("Language"))
        self.language_group = QActionGroup(self)
        self.language_group.setExclusive(True)
        self.language_actions: dict = {}
        for code, label in localize.choices():
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(self.settings.get("language", i18n.SYSTEM_LANGUAGE) == code)
            action.setToolTip(tr("Show KokoroGUI in this language after a restart."))
            action.triggered.connect(lambda checked=False, c=code: self.set_language(c))
            self.language_group.addAction(action)
            self.language_menu.addAction(action)
            self.language_actions[code] = action

        self.options_menu.addSeparator()
        self.copy_carries_action = QAction(tr("Copy carries character/FX"), self)
        self.copy_carries_action.setToolTip(tr("Text copied in the transcript keeps its character and FX when "
                                               "you paste it here."))
        self.copy_carries_action.setCheckable(True)
        self.copy_carries_action.setChecked(bool(self.settings.get("character_fx_copy", True)))
        self.copy_carries_action.toggled.connect(lambda v: self._set_setting("character_fx_copy", v))
        self.options_menu.addAction(self.copy_carries_action)

        self.paste_splits_action = QAction(tr("Paste splits character/FX"), self)
        self.paste_splits_action.setToolTip(tr("Pasted text with another character or FX becomes its own clip. "
                                               "Off, it joins the clip you paste into."))
        self.paste_splits_action.setCheckable(True)
        self.paste_splits_action.setChecked(bool(self.settings.get("character_fx_paste_splits", True)))
        self.paste_splits_action.toggled.connect(lambda v: self._set_setting("character_fx_paste_splits", v))
        self.options_menu.addAction(self.paste_splits_action)

        self.click_seeks_action = QAction(tr("Click moves timeline"), self)
        self.click_seeks_action.setToolTip(tr("A click on a word in the transcript puts the playhead on that word. "
                                              "Off, Ctrl+click does."))
        self.click_seeks_action.setCheckable(True)
        self.click_seeks_action.setChecked(bool(self.settings.get("transcript_click_seeks", False)))
        self.click_seeks_action.toggled.connect(lambda v: self._set_setting("transcript_click_seeks", v))
        self.options_menu.addAction(self.click_seeks_action)

        self.transcript_colors_action = QAction(tr("Character colors in the transcript"), self)
        self.transcript_colors_action.setToolTip(tr("Tint each character's text with its color. Off, the names in "
                                                    "the margin say who speaks."))
        self.transcript_colors_action.setCheckable(True)
        self.transcript_colors_action.setChecked(bool(self.settings.get("transcript_colors", True)))
        self.transcript_colors_action.toggled.connect(self.set_transcript_colors)
        self.options_menu.addAction(self.transcript_colors_action)

        self.notify_sound_action = QAction(tr("Sound when a long job finishes"), self)
        self.notify_sound_action.setToolTip(tr("Play a sound when a job that took a while ends and another "
                                               "window is in front."))
        self.notify_sound_action.setCheckable(True)
        self.notify_sound_action.setChecked(bool(self.settings.get("notify_sound", True)))
        self.notify_sound_action.toggled.connect(lambda v: self._set_setting("notify_sound", v))
        self.options_menu.addAction(self.notify_sound_action)

        # Grill PG9: a program setting, never part of a project.
        self.clone_consent_action = QAction(tr("Confirm consent before cloning"), self)
        self.clone_consent_action.setToolTip(tr("Ask you to confirm the speaker's permission each time you "
                                                "clone a voice from a recording."))
        self.clone_consent_action.setCheckable(True)
        self.clone_consent_action.setChecked(bool(self.settings.get("clone_consent_confirm", True)))
        self.clone_consent_action.toggled.connect(lambda v: self._set_setting("clone_consent_confirm", v))
        self.options_menu.addAction(self.clone_consent_action)

        self.details_menu = self.options_menu.addMenu(tr("Transcript details"))
        self.details_action = QAction(tr("Show details"), self)
        self.details_action.setToolTip(tr("Show how the transcript will be spoken: segments, clip info, lexicon "
                                          "rewrites and gaps."))
        self.details_action.setCheckable(True)
        self.details_action.setChecked(bool(self.settings.get("transcript_details", False)))
        self.details_action.toggled.connect(self.set_transcript_details)
        self.details_menu.addAction(self.details_action)
        self.details_menu.addSeparator()
        self.details_layer_actions: dict = {}
        for key, label in spec.DETAIL_LAYERS:
            action = QAction(tr(label), self)
            action.setCheckable(True)
            action.setChecked(bool(self.settings.get(key, True)))
            action.toggled.connect(lambda checked, k=key: self.set_details_layer(k, checked))
            self.details_menu.addAction(action)
            self.details_layer_actions[key] = action
        self._sync_details_actions()

        self.spellcheck_action = QAction(tr("Spellcheck"), self)
        self.spellcheck_action.setCheckable(True)
        self.spellcheck_action.setChecked(bool(self.settings.get("spellcheck", False)))
        self.spellcheck_action.setToolTip(tr("Underline words in the transcript that the dictionary doesn't know. "
                                             "English, Spanish, French, Italian and Portuguese, by the "
                                             "character's language."))
        if not spell.available():
            self.spellcheck_action.setEnabled(False)
            self.spellcheck_action.setToolTip(tr("Needs the pyspellchecker package: pip install pyspellchecker"))
        self.spellcheck_action.toggled.connect(self.set_spellcheck)
        self.options_menu.addAction(self.spellcheck_action)

        self.jit_action =QAction(tr("JIT streaming (no-clips fallback only)"), self)
        self.jit_action.setCheckable(True)
        self.jit_action.setChecked(bool(self.jit_enabled))
        self.jit_action.toggled.connect(self._on_jit_toggled)
        self.options_menu.addAction(self.jit_action)
        self._sync_jit_action_enabled()

        self.options_menu.addSeparator()
        self.storage_action = self._action(tr("Storage..."), self.open_storage_dialog)
        self.storage_action.setToolTip(tr("Size of the generated audio cache and Audio8 reference codes, Clear, "
                                          "and the size limit."))
        self.options_menu.addAction(self.storage_action)
        self.force_refresh_action = QAction(tr("Force refresh"), self)
        self.force_refresh_action.setToolTip(tr("Re-check every clip and file and redraw the transcript and timeline."))
        self.force_refresh_action.setStatusTip(self.force_refresh_action.toolTip())
        self.force_refresh_action.triggered.connect(self.force_refresh)
        self.options_menu.addAction(self.force_refresh_action)

        # Workspace (WorkspaceMenuMixin)
        self._build_workspace_menu(bar)

        # Help
        self.help_menu = bar.addMenu(tr("&Help"))
        # Every entry has a tooltip; a greyed one says why.
        for menu in (self.file_menu, self.recent_menu, self.show_in_folder_menu, self.edit_menu, self.options_menu,
                     self.device_menu, self.theme_menu, self.language_menu, self.details_menu, self.help_menu):
            menu.setToolTipsVisible(True)
        self.documentation_action = self._action(tr("&Documentation"), self.open_documentation)
        self.documentation_action.setToolTip(tr("Open the documentation in your browser."))
        self.shortcuts_action = self._action(tr("&Keyboard Shortcuts"), self.show_shortcuts)
        self.shortcuts_action.setToolTip(tr("List every keyboard shortcut."))
        self.open_log_folder_action = self._action(tr("Open &Log Folder"), self.open_log_folder)
        self.open_log_folder_action.setToolTip(tr("Open the folder that holds KokoroGUI's log file."))
        self.about_action = self._action(tr("&About KokoroGUI"), self.show_about)
        self.about_action.setToolTip(tr("Versions, engines, folders and the detected device, ready to copy into "
                                        "a bug report."))
        self.help_menu.addAction(self.documentation_action)
        self.help_menu.addAction(self.shortcuts_action)
        self.help_menu.addAction(self.open_log_folder_action)
        self.help_menu.addSeparator()
        self.help_menu.addAction(self.about_action)

    def open_documentation(self) -> None:
        QDesktopServices.openUrl(QUrl(DOCS_URL))

    def open_log_folder(self) -> None:
        log_path = logging_setup.resolve_log_path(runtime.CACHE_DIR)
        if not reveal(os.path.dirname(log_path)):
            self.set_status(tr("No log folder yet. It is created when the app starts from main.py."), "warning")

    def show_shortcuts(self) -> ShortcutsDialog:
        dialog = ShortcutsDialog(self)
        dialog.open()
        self._shortcuts_dialog = dialog
        return dialog

    def show_about(self) -> AboutDialog:
        dialog = AboutDialog(self, CONFIG_FILE)
        dialog.open()
        self._about_dialog = dialog
        return dialog

    def _action(self, text: str, slot, shortcut=None) -> QAction:
        action = QAction(text, self)
        if shortcut is not None:
            action.setShortcut(QKeySequence(shortcut) if isinstance(shortcut, str) else shortcut)
        # `triggered` carries `checked`; without this a slot with an optional
        # first parameter (`new_project(then=None)`) receives False.
        action.triggered.connect(lambda _checked=False: slot())
        return action

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def device_notice(self) -> str:
        """Which device the engines run on, given what's detected and the
        Options > Device choice. The engines pick CUDA or the CPU only, so an
        Apple GPU reads as detected but unused."""
        detected = device_summary()
        chosen = self.settings.get("device", "auto")
        if chosen == "cpu":
            return tr("Engines will run on the CPU (detected: {detected}). Change it in Options > Device.",
                      detected=detected)
        if detected.startswith("MPS"):
            return (tr("Detected {detected}. Engines run on the CPU, since they don't support MPS. "
                       "Change it in Options > Device.", detected=detected))
        return tr("Engines will run on {detected}. Change it in Options > Device.", detected=detected)

    def _first_launch_device_notice(self) -> str | None:
        """The device line for the status bar, once per install: None after
        the first launch that showed it."""
        if self.settings.get("device_notice_shown"):
            return None
        # Saved with the next settings write (or on close), not scheduled here:
        # a scheduled save would put a "*" on a project nobody has touched.
        self.settings["device_notice_shown"] = True
        return self.device_notice()

    def _build_docks(self) -> None:
        self.transcript_dock = TranscriptDock(self)
        self.settings_dock = SettingsDock(self)
        self.fx_dock = FXDock(self)
        self.lexicon_dock = LexiconDock(self)
        self.outline_dock = OutlineDock(self)
        self.proof_dock = ProofDock(self)
        self.queue_dock = QueueDock(self)
        self.output_dock = OutputDock(self)
        self.timeline_dock = TimelineDock(self)
        self.transport_dock = TransportDock(self)
        self.video_dock = VideoDock(self)

        self.refresh_queue_ui()
        self.timeline_dock.batchGenerationProgress.connect(self.on_batch_generation_progress)
        self.timeline_dock.batchGenerationFinished.connect(self.on_batch_generation_finished)
        self.timeline_dock.timeline_view.seekRequested.connect(self.transport.seek)
        self.timeline_dock.timeline_view.zoomChanged.connect(lambda _zoom: self._view_timer.start())
        self.selection.changed.connect(self._view_timer.start)
        self.selection.changed.connect(self.transport_dock.refresh_preview_target)
        self.editor.selectionChanged.connect(self.transport_dock.refresh_preview_target)
        self.editor.textChanged.connect(self.transport_dock.refresh_preview_target)
        self.transport_dock.refresh_preview_target()
        self.timeline_dock.timeline_view.splitRequested.connect(self.split_clip_at)
        self.timeline_dock.timeline_view.joinRequested.connect(self.join_clip_with_next)

        self.transport_dock.playRequested.connect(self.transport.play)
        self.transport_dock.pauseRequested.connect(self.transport.pause)
        self.transport_dock.stopRequested.connect(self.transport.stop)
        self.transport.levelsChanged.connect(self.transport_dock.set_levels)
        self.transport_dock.loopToggled.connect(self._on_loop_toggled)
        self.transport_dock.monitorChanged.connect(self.set_monitor_mode)
        self.transport_dock.rateRequested.connect(self.set_playback_rate)
        self._init_listen_through()
        self.apply_saved_playback_rate()

        # A QMainWindow needs a central widget; the docks fill everything.
        # Hidden with an Ignored size policy, NOT setFixedSize(0, 0): a fixed
        # 0x0 central widget caps the maximum height of the row it sits in,
        # so the docks sharing that row (the timeline) could never be made
        # taller than their minimum by dragging the separator above them.
        central = QWidget()
        central.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        central.hide()
        self.setCentralWidget(central)
        self.setDockNestingEnabled(True)

        self.arrange_docks_default()

    def arrange_docks_default(self) -> None:
        """The drawing's 2x2 grid. Also what Workspace > Reset rebuilds.

        Top row (transcript | settings tabs) in the Top dock area, bottom row
        (timeline | transport) in the Left area next to the hidden central
        widget. Two areas, one separator between the rows, both rows
        resizable - the arrangement the maintainer settled on by dragging."""
        self._voices_placement = None
        self._arranging = True
        for dock in self._all_docks():
            self.removeDockWidget(dock)

        top = Qt.DockWidgetArea.TopDockWidgetArea
        bottom = Qt.DockWidgetArea.LeftDockWidgetArea
        self.addDockWidget(top, self.transcript_dock)
        self.addDockWidget(top, self.settings_dock)
        for dock in (self.fx_dock, self.lexicon_dock, self.outline_dock, self.proof_dock, self.queue_dock,
                     self.output_dock):
            self.addDockWidget(top, dock)
            self.tabifyDockWidget(self.settings_dock, dock)
        self._follow_active_for_voices()
        self._sync_mixing_dock()
        self._sync_voice_clone_dock()
        for voices_dock in (self.mixing_dock, self.voice_clone_dock):
            if voices_dock is not None:
                self._place_voices_dock(voices_dock)
        self._arranging = False
        # The reference video (TB16) is the last tab of the right-hand group;
        # Load Video raises it.
        self.addDockWidget(top, self.video_dock)
        self.tabifyDockWidget(self.settings_dock, self.video_dock)
        self.addDockWidget(bottom, self.timeline_dock)
        self.addDockWidget(bottom, self.transport_dock)
        self.splitDockWidget(self.timeline_dock, self.transport_dock, Qt.Orientation.Horizontal)

        for dock in self._all_docks():
            dock.setFloating(False)
            dock.setVisible(True)
        self.settings_dock.raise_()
        self.apply_default_proportions()

    def apply_default_proportions(self) -> None:
        """Left column ~65% of the width, top row ~65% of the height.
        `resizeDocks` only sticks once the dock layout is active, so this
        runs again from the first `showEvent`."""
        width = max(self.width(), 800)
        height = max(self.height(), 600)
        left_w, right_w = int(width * 0.65), int(width * 0.35)
        top_h, bottom_h = int(height * 0.65), int(height * 0.35)
        self.resizeDocks([self.transcript_dock, self.settings_dock], [left_w, right_w], Qt.Orientation.Horizontal)
        self.resizeDocks([self.timeline_dock, self.transport_dock], [left_w, right_w], Qt.Orientation.Horizontal)
        self.resizeDocks([self.transcript_dock, self.timeline_dock], [top_h, bottom_h], Qt.Orientation.Vertical)

    def apply_simple_proportions(self) -> None:
        """Workspace > Simple: the timeline is hidden, so the bottom row only
        needs the transport's three rows."""
        height = max(self.height(), 600)
        bottom_h = 140
        self.resizeDocks([self.transcript_dock, self.transport_dock], [height - bottom_h, bottom_h],
                         Qt.Orientation.Vertical)

    def showEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().showEvent(event)
        if not getattr(self, "_shown_once", False):
            self._shown_once = True
            if hasattr(self, "workspaces") and self.workspaces.saved(self.workspaces.active) is None:
                QTimer.singleShot(0, lambda: self.workspaces.apply_default(self.workspaces.active))
            if hasattr(self, "workspaces"):
                # The dock sizes are real only now; "modified" starts
                # counting them once they settle.
                self.workspaces.settle_later()
                QTimer.singleShot(0, self._show_launch_workspace_notice)

    def _all_docks(self) -> list:
        docks = [self.transcript_dock, self.settings_dock, self.fx_dock, self.lexicon_dock,
                 self.outline_dock, self.proof_dock, self.queue_dock, self.output_dock, self.mixing_dock, self.voice_clone_dock, self.timeline_dock, self.transport_dock,
                 self.video_dock]
        return [d for d in docks if d is not None]

    def _build_shortcuts(self) -> None:
        """One `QShortcut` per row of `keymap.KEYS`, kept as
        `self.<id>_shortcut` so the Keyboard Shortcuts sheet lists it. A
        plain key is on the timeline view, so it never fires (or types)
        while the focus is in the transcript or a field; a Ctrl key is
        application-wide; Space is window-wide and the editor claims it as
        text first (UI12); Esc stays off until a generate runs."""
        contexts = {
            keymap.WINDOW: (self, Qt.ShortcutContext.WindowShortcut),
            keymap.APP: (self, Qt.ShortcutContext.ApplicationShortcut),
            keymap.TIMELINE: (self.timeline_dock.timeline_view, Qt.ShortcutContext.WidgetWithChildrenShortcut),
        }
        self._key_shortcuts = []
        for binding in keymap.KEYS:
            parent, context = contexts[binding.scope]
            shortcut = QShortcut(QKeySequence(binding.sequence), parent)
            shortcut.setContext(context)
            shortcut.activated.connect(getattr(self, binding.slot_name))
            shortcut.setProperty(SHORTCUT_DESCRIPTION_PROPERTY, tr(binding.label))
            shortcut.setProperty(SHORTCUT_GROUP_PROPERTY, tr(binding.group))
            shortcut.setEnabled(not binding.while_generating)
            setattr(self, f"{binding.id}_shortcut", shortcut)
            self._key_shortcuts.append((binding, shortcut))

    def _arm_generate_keys(self, generating: bool) -> None:
        for binding, shortcut in getattr(self, "_key_shortcuts", ()):
            if binding.while_generating:
                shortcut.setEnabled(generating)

    # --- status helpers ---------------------------------------------------

    def set_status(self, message: str, kind: str = "info") -> None:
        if self.transport_dock is not None:
            self.transport_dock.set_status(message, kind)

    def is_busy(self) -> bool:
        """A job holds the window: a generate (`is_generating`) or another
        one (`is_io_busy`)."""
        return self.transport_dock is not None and self.transport_dock.is_busy()

    def is_generating(self) -> bool:
        """A generate runs: the queue (from its first item until it goes
        idle), or a single clip, a fit or the whole-document path started
        outside it."""
        if self.queue_active or self._converting:
            return True
        dock = getattr(self, "timeline_dock", None)
        return dock is not None and dock.is_generating()

    def is_io_busy(self) -> bool:
        """A job that isn't a generate: a project open, save, extract or
        render thread (or one waiting its turn), an export, a measure or a
        recording's transcription, or any job while nothing generates."""
        if self._io_thread is not None or self._io_waiting or self._side_jobs:
            return True
        return self.is_busy() and not self.is_generating()

    def generate_blocked(self) -> bool:
        """Generate (and a gutter generate, a fit, Auto-split) is refused:
        a job that isn't a generate holds the window. While a generate runs
        they queue instead."""
        return self.is_busy() and not self.is_generating()

    def generating_engine_ids(self):
        """The engine ids queued and running work uses, or None when that
        can't be told (a subproject not opened yet, a generate outside the
        queue)."""
        if not self.queue_active and self.is_generating():
            return None
        engines: set = set()
        for item in self.generation_queue.pending():
            if not item.engine_chars:
                return None
            engines.update(item.engine_chars)
        return engines

    def begin_side_job(self) -> None:
        """An export, a loudness measure, a text import or a recording's
        transcription starts: the window is busy until `end_side_job`. It may
        run beside a generate."""
        self._side_jobs += 1
        self.transport_dock.set_busy(True)
        self._sync_generate_button()

    def end_side_job(self) -> None:
        self._side_jobs = max(0, self._side_jobs - 1)
        if not self._side_jobs and not self._generating and self._io_thread is None:
            self.transport_dock.set_busy(False)
            if not self.queue_paused and self.generation_queue.next_queued() is not None:
                # Queued work waited for this job.
                QTimer.singleShot(0, self.pump_queue)
        self._sync_generate_button()

    def _sync_generate_button(self) -> None:
        """The Transport dock's Generate stays on while a generate runs: it
        queues."""
        dock = self.transport_dock
        if dock is not None:
            dock.set_generate_enabled(not self.generate_blocked())

    @property
    def editor(self):
        return self.transcript_dock.editor if self.transcript_dock is not None else None

    def _editor_call(self, method: str) -> None:
        editor = self.editor
        if editor is not None:
            getattr(editor, method)()

    def raise_fx_tab(self) -> None:
        if self.fx_dock is not None:
            self.fx_dock.show()
            self.fx_dock.raise_()

    # --- voice listing --

    def get_all_voices(self, lang_code: str | None = None, backend=None) -> list:
        """The voice names `backend` (the active one by default) lists for
        `lang_code`, else for that engine's own language setting: built-ins
        first, then the user's own."""
        backend = backend or self.backend
        if lang_code is None:
            lang_code = self.engine_settings(backend.id).get("lang_code")
        return core_engines.voice_names(backend, lang_code)

    def default_voice(self, backend=None) -> str | None:
        """The default voice of `backend`'s engine: its stored per-engine
        `voice` when the engine lists it, else the schema default, else its
        first voice."""
        backend = backend or self.backend
        return core_engines.default_voice(backend, self.engine_settings(backend.id))

    # --- settings persistence -

    def schedule_save(self) -> None:
        self.invalidate_child_states()
        self._save_timer.start(1000)
        self._update_window_title(pending=True)

    def recheck_files(self) -> bool:
        """Files may have changed on disk behind the app's back (a segment
        deleted by hand, a voice re-saved in another tool): the remembered
        existence checks and mtimes start over (`revision.FILES`). Repaints
        the transcript and the timeline when that changed which clips are
        stale, and returns whether it did. Runs when the window is
        re-activated."""
        before = [project.document.dirty_ids() for project in self.open_projects()]
        revision.bump_files()
        after = [project.document.dirty_ids() for project in self.open_projects()]
        if before == after:
            return False
        if self.editor is not None:
            self.editor.rehighlight()
        self.refresh_timeline()
        return True

    def force_refresh(self) -> None:
        """Options > Force refresh: throws away every cache the views read
        (Claude/old/PLAN_performance.md) and rebuilds from scratch. The
        escape hatch for a cache that missed a change, and for files
        changed on disk while the app kept focus."""
        revision.bump_files()
        revision.bump_text()
        revision.bump_model()
        self._schema_memo.clear()
        self._post_config_memo.clear()
        self._duration_memo.clear()
        self._arrangement_memo.clear()
        self._schedule_memo = {}
        post.clear_render_cache()
        for project in self.open_projects():
            project.document.forget_derived()
            self._install_segment_key_fn(project)
        self.invalidate_child_states()
        self._closed_child_states.clear()
        self._arrangement = None
        if self.timeline_dock is not None:
            self.timeline_dock.timeline_view.forget_rendered()
        if self.editor is not None:
            self.editor.rehighlight_all()
        self.refresh_timeline()
        self._rebuild_transport_schedule()
        self.set_status(tr("Refreshed every clip, file and view."), "success")

    def changeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().changeEvent(event)
        # Back from another window: a file may have been deleted meanwhile.
        if (event.type() == QEvent.Type.ActivationChange and self.isActiveWindow()
                and getattr(self, "editor", None) is not None and getattr(self, "timeline_dock", None) is not None):
            self.recheck_files()

    def request_timeline_refresh(self) -> None:
        """`refresh_timeline` once typing pauses for
        `TIMELINE_TYPING_DEBOUNCE_MS`: what a keystroke calls."""
        self._timeline_timer.start()

    def flush_updates(self) -> None:
        """Runs a pending `request_timeline_refresh` now. For tests and
        scripts that type and then read the timeline."""
        if self._timeline_timer.isActive():
            self._timeline_timer.stop()
            self.refresh_timeline()

    def refresh_timeline(self) -> None:
        """App-owned cross-dock coordination point: re-render the timeline
        and (debounced) rebuild the transport's schedule."""
        self._timeline_timer.stop()
        if self.timeline_dock is not None:
            self.timeline_dock.refresh()
        self._schedule_timer.start()
        self._prewarm_renders()
        if self.transcript_dock is not None:
            self.transcript_dock.sync_header()
        if self.outline_dock is not None:
            self.outline_dock.refresh()
        if self.proof_dock is not None:
            self.proof_dock.refresh()
        self.refresh_targets()
        if self._characters_dialog is not None:
            self._characters_dialog.sync()
        if self._models_window is not None:
            self._models_window.sync()

    def refresh_targets(self) -> None:
        """What the Voice & Clip and Audio FX tabs edit and what Preview
        speaks, again: an edit can rename, reassign or remove it without a
        new selection. Assigning a character replaces a clip with a new one,
        so a selected clip that is gone hands the selection to the caret's."""
        clip_id = self.selection.selected_clip_id
        if clip_id is not None and self.editor is not None and self.project_of_clip_id(clip_id) is None:
            self.editor.select_at_caret()
        for dock in (self.settings_dock, self.fx_dock):
            if dock is not None:
                dock.refresh_target()
        if self.transport_dock is not None:
            self.transport_dock.refresh_preview_target()

    def _prewarm_renders(self) -> None:
        """When the post inputs (Settings, project FX, the project) moved
        since the last refresh, starts the renders the transport schedule is
        about to ask for on the pool. `_on_schedule_timer` holds the rebuild
        until they're in the memo. The results land on the GUI thread
        (`post.drain`), the only place `post.RENDERS` moves."""
        if self.settings_dock is None or self.fx_dock is None:
            return
        level = self.level
        with self.inputs_scope():
            fingerprint = self._post_inputs_fingerprint(level)
            previous, self._prewarmed_inputs = self._prewarmed_inputs, fingerprint
            if previous is None or previous == fingerprint:
                return
            post.prewarm(self._scheduled_render_requests(level, self.build_arrangement(level)))

    def _scheduled_render_requests(self, level, arrangement) -> list:
        """`(path, post_config, rate, range_s)` for what the transport loads
        for each audible placed clip: the same renders as the entries of
        `_rebuild_transport_schedule`."""
        rate = self.project_sample_rate()
        mixes = clip_mixes(level.document, arrangement)
        requests = []
        for placed in arrangement.placed:
            clip = placed.clip
            mix = mixes.get(clip.id)
            if placed.estimated or mix is None:
                continue
            post_config = self.post_config_for_clip(clip, level)
            if clip.is_nested:
                path = self.nested_audio_path(clip, level)
                if path:
                    requests.append((path, post_config, rate, None))
                continue
            for play in segment_plays(clip, mix.fade_in_s, mix.fade_out_s):
                requests.append((play.segment.audio_path, post_config, rate, play.play_range_s))
        return requests

    def save_settings(self) -> None:
        self._save_timer.stop()

        if self.settings_dock is not None:
            gen_state = self.settings_dock.get_state()
            for key in ("speed", "volume", "pitch",
                        "caching", "normalize", "format", *spec.SEGMENTATION_KEYS):
                if key in gen_state:
                    self.settings[key] = gen_state[key]
            self.settings["trim"] = gen_state.get("trim_silence", self.settings.get("trim", False))
            self.settings["apply_fx"] = self.settings_dock.apply_fx_enabled()
            self.settings["jit_enabled"] = self.jit_enabled
            self.settings.update(self.fx_dock.project_fx_state())
            if self.voice_clone_dock is not None:
                self.settings.update(self.voice_clone_dock.get_state())
            if hasattr(self, "workspaces"):
                self.workspaces.capture()

        self._write_settings_file()
        self._autosave_project_dir()
        self._update_window_title(pending=False)

    def _write_settings_file(self) -> None:
        """`config_qt.json` as `self.settings` holds it, through the atomic writer."""
        qt_settings.save_settings(CONFIG_FILE, self.settings)

    def _autosave_project_dir(self) -> None:
        """Writes `document.json`/`project.json` into the project dir and
        sets the session's `dirty` iff the digest differs from what the
        last Save or Open recorded. A content comparison, not an mtime:
        `_switch_document`'s trailing `schedule_save` would otherwise dirty
        every project a second after Open. Never touches the `.tbaw`. Runs
        for the root, every open subproject and every parked project, whose
        results keep landing (plan 30)."""
        for project in (*self.open_projects(), *self.parked_project_list()):
            self._autosave_one(project)

    def is_project_dirty(self) -> bool:
        """True when a project dir is ahead of its `.tbaw` on disk (or an
        Untitled project has edits): the root, or any open subproject, whose
        bundle rides inside the root's. Flushes a pending autosave first so
        a keystroke a moment ago counts."""
        if self._save_timer.isActive():
            self.save_settings()
        return self.any_project_dirty()

    def _set_setting(self, key: str, value) -> None:
        self.settings[key] = value
        self.schedule_save()

    def _update_window_title(self, pending: bool = False) -> None:
        name = project_io.project_title(self.project_path)
        star = "*" if (pending or self.any_project_dirty()) else ""
        self.setWindowTitle(f"{name}{star} - {APP_NAME}")

    # --- config assembly ----------------

    def _export_values(self) -> dict:
        from kokoro_gui.qt.docks.export_dialog import export_defaults

        return export_defaults(self)

    def _assemble_config(self) -> dict:
        gen_state = self.settings_dock.get_state()
        engine = self.engine_settings(self.backend.id)
        from kokoro_gui.qt.docks.export_dialog import output_name

        export = self._export_values()
        config = {
            **engine,
            "engine_id": self.backend.id,
            "lang_code": engine.get("lang_code"),
            "voice": engine.get("voice"),
            "speed": gen_state["speed"],
            **self._segmentation_config(gen_state),
            # Sanitize the free-text filename field the same way voice/preset
            # names are sanitized elsewhere - it flows unvalidated into an
            # os.path.join sink in caching.py otherwise.
            "filename": output_name(self, export["filename"]),
            "format": export["format"],
            "out_dir": export["out_dir"],
            "separate": export["keep_clip_files"],
            "combine": True,
            "export_subtitles": export["srt"],
            "caching": gen_state["caching"],
            "time_id": time.strftime(self.timecode_format),
            "num_threads": engine.get("num_threads", 1),
            "volume": gen_state["volume"],
            "pitch": gen_state["pitch"],
            "normalize": gen_state["normalize"],
            "trim_silence": gen_state["trim_silence"],
            "lexicon": self.settings.get("lexicon", {}),
        }
        if self.settings_dock.apply_fx_enabled():
            config.update(self.fx_dock.project_fx_state())
        return config

    @staticmethod
    def _segmentation_config(gen_state: dict) -> dict:
        """The segmentation keys (`spec.SEGMENTATION_KEYS`) from the
        Settings tab, defaulted: where every path cuts text into pieces."""
        return core_config.segmentation_config(gen_state)

    def _generation_inputs(self) -> core_config.GenerationInputs:
        """The Settings tab's project values and the Lexicon, as
        `core.config` takes them."""
        return core_config.GenerationInputs.from_state(self.settings_dock.get_state(), self.settings.get("lexicon"))

    def _output_inputs(self) -> core_config.OutputInputs:
        """The export settings' format, folder and expanded filename, and
        the `time_id` stamp, as `core.config` takes them."""
        from kokoro_gui.qt.docks.export_dialog import output_name

        export = self._export_values()
        return core_config.OutputInputs(format=export["format"], out_dir=export["out_dir"],
                                        filename=output_name(self, export["filename"]),
                                        time_id=time.strftime(self.timecode_format))

    def _assemble_generation_config(self, clip, project=None) -> dict:
        """Exactly the inputs that decide what a clip's audio *is*
        (`core.config.generation_config`): the segment key hashes these and
        nothing else, and `_assemble_clip_config` is built on top. Reads
        the Settings tab, the Lexicon and the clip's engine's settings. One
        method decides what both the dirty check and a Generate hash, so
        they can't drift."""
        project = project or self.project_for(clip)
        backend = self.backend_for(clip, project)
        return core_config.generation_config(
            self._generation_inputs(), self.engine_settings(backend.id), project.document, clip, backend,
            project.project_dir, self._schema_memo)

    def _variant_voice(self, clip, project=None):
        """The reference name `clip.overrides["variant"]` picks from its
        character's `variants`, or None (`core.config.variant_voice`)."""
        project = project or self.project_for(clip)
        return core_config.variant_voice(project.document, clip, self.backend_for(clip, project))

    def _assemble_clip_config(self, clip, project=None) -> dict:
        """The config dict for a per-clip Generate action and, through
        `post_config_for_clip`, for read-time post-processing
        (`core.config.clip_config`): `_assemble_generation_config` plus
        everything that doesn't change the audio. FX come from
        `fx_resolve.resolve_fx`, the same resolver the Audio FX tab
        renders."""
        project = project or self.project_for(clip)
        backend = self.backend_for(clip, project)
        inputs = self._generation_inputs()
        output = self._output_inputs()
        resolution = fx_resolve.resolve_fx(self, clip=clip, project=project)
        return core_config.clip_config(
            inputs, output, self.engine_settings(backend.id), project.document, clip, backend,
            project.project_dir, project.project_settings, resolution, self._schema_memo)

    def _install_segment_key_fn(self, project=None) -> None:
        """Sets `project`'s `Document.segment_key_fn`,
        `generation_config_fn` and `inputs_fn` (`core.keys.install_key_fn`):
        each clip is keyed with its own character's backend (`backend_for`)
        over `_assemble_generation_config(clip)`, the dirty check reads
        `_dirty_check_config`, and `DirtyTracker` rechecks when
        `_generation_inputs_fingerprint` moves. The callbacks look up this
        app's methods per call."""
        project = project or self.focus
        core_keys.install_key_fn(
            project.document,
            lambda clip: self.backend_for(clip, project),
            lambda clip: self._assemble_generation_config(clip, project),
            lambda clip: self._dirty_check_config(clip, project),
            lambda: self._generation_inputs_fingerprint(project),
        )

    def _generation_inputs_fingerprint(self, project):
        """What `_assemble_generation_config` reads outside the document,
        as one string: `DirtyTracker` rechecks every clip when it changes.
        About 15 us, so the tracker asks on every read."""
        if self.settings_dock is None:
            return None
        document = project.document
        heading = heading_clip_id(document) if heading_speed(document) != 1.0 else None
        return json.dumps([self.settings_dock.get_state(), self.settings.get("lexicon"),
                           self.settings.get("engines"), self.settings.get("default_engine"),
                           project.project_dir, sorted(self._backends),
                           heading_speed(document), heading],
                          sort_keys=True, default=str)

    def _dirty_check_config(self, clip, project=None) -> dict:
        """`Document.generation_config_fn`: `_assemble_generation_config`,
        or the clip's own config while the Settings tab is still being
        built (the editor can rehighlight before it exists)."""
        project = project or self.project_for(clip)
        if self.settings_dock is None:
            return project.document.effective_config_for_clip(clip)
        return self._assemble_generation_config(clip, project)

    # --- read-time post-processing (kokoro_gui/audio/post.py) ---------------

    def post_config_for_clip(self, clip, project=None) -> dict:
        """The `POST_KEYS` subset of the clip's resolved config: what the
        transport, the exporter and the timeline waveform apply on top of
        the raw segment files. Changing any of it never dirties the clip.
        A nested clip or a music bed gets only the FX set on it
        (`nested_post_config`): the project's volume, trim and normalize are
        for speech."""
        if clip.has_placeholder:
            return self.nested_post_config(clip, project)
        return dict(self._post_entry(clip, project)[1])

    def clip_render_key(self, clip, project=None) -> tuple:
        """What the clip's rendered audio is made of: its segments and its
        post config's `post.post_key`. The timeline keeps a waveform while
        this stays the same."""
        segments = tuple((s.audio_path, tuple(s.range) if s.range else None) for s in clip.segments)
        if clip.has_placeholder:
            return ("placeholder", clip.original_audio_path, segments,
                    post.post_key(self.post_config_for_clip(clip, project) or {}))
        return (segments, self._post_entry(clip, project)[2])

    # --- derived-state caches (Claude/old/PLAN_performance.md) ------------------

    @contextmanager
    def inputs_scope(self):
        """Within the block, each project's app-input fingerprint is taken
        once (a refresh asks for it once per clip)."""
        outer = self._fingerprint_scope
        if outer is None:
            self._fingerprint_scope = {}
        try:
            yield
        finally:
            if outer is None:
                self._fingerprint_scope = None

    def _post_inputs_fingerprint(self, project) -> str:
        """What a clip's post config reads outside the document and the
        clip: the Settings tab (volume, normalize, trim, pitch), its Apply
        box, the Audio FX tab's project values and the project dir (for
        project-local FX presets). Preset files on disk count through
        `revision.FILES`."""
        scope = self._fingerprint_scope
        if scope is not None and id(project) in scope:
            return scope[id(project)]
        value = json.dumps([self.settings_dock.get_state(), self.settings_dock.apply_fx_enabled(),
                            self.fx_dock.project_fx_state(), self.settings.get("fx_preset"),
                            self.settings.get("engines"), self.settings.get("lexicon"),
                            project.project_dir, project.project_settings, sorted(self._backends)],
                           sort_keys=True, default=str)
        if scope is not None:
            scope[id(project)] = value
        return value

    def _clip_token(self, clip, project) -> tuple:
        character = project.document.get_character(clip.character_id)
        return (clip.character_id, clip.source, clip.original_audio_path, repr(clip.overrides),
                repr(clip.fx_override),
                repr((character.preset_data, character.variants, character.backend_id)) if character else None,
                revision.FILES)

    def _post_entry(self, clip, project=None) -> tuple:
        """`(token, post_config, post_key)` for a clip, recomputed only when
        the clip, its character, the app's post inputs or the files moved.
        Verify mode recomputes and compares."""
        project = project or self.project_for(clip)
        if self.settings_dock is None or self.fx_dock is None:
            config = core_config.post_config(self._assemble_clip_config(clip, project))
            return (None, config, post.post_key(config))
        token = (self._clip_token(clip, project), self._post_inputs_fingerprint(project))
        memo_key = (id(project), clip.id)
        hit = self._post_config_memo.get(memo_key)
        if hit is not None and hit[0] == token:
            if revision.VERIFY:
                fresh = core_config.post_config(self._assemble_clip_config(clip, project))
                if fresh != hit[1]:
                    raise StaleCacheError(f"post config of clip {clip.id} is stale: {hit[1]} != {fresh}")
            return hit
        config = core_config.post_config(self._assemble_clip_config(clip, project))
        entry = (token, config, post.post_key(config))
        self._post_config_memo[memo_key] = entry
        return entry

    def clip_duration_s(self, clip, project=None):
        """`compute_arrangement`'s `clip_duration`: the clip's rendered
        length (trim and pitch change it), or the raw `Segment.duration`
        for a file that can't be read, or None with no audio at all. A
        segment with a stored onset and tail is measured from those, without
        reading its file (`post.duration_hint`), and a segment with a
        `range` as `end - start`. Falls back to the raw
        durations while the docks are still being built. A nested clip is
        its child's mixdown length, from `mixdown.json` (no read). A music
        bed is its trim or loop length, from the file's header
        (`beds.bed_segments`)."""
        if clip.is_nested:
            return self.nested_duration_s(clip, project)
        segments = playable_segments(clip)
        if not segments:
            return None
        if self.settings_dock is None or self.fx_dock is None:
            return clip_audio_duration_s(clip)
        project = project or self.project_for(clip)
        if not clip.has_placeholder:
            token, _config, key = self._post_entry(clip, project)
            memo_token = (token, key, tuple((s.audio_path, s.duration, s.onset_s, s.tail_s,
                                             tuple(s.range) if s.range else None) for s in segments),
                          tuple(post.render_count(s.audio_path) for s in segments))
            hit = self._duration_memo.get((id(project), clip.id))
            if hit is not None and hit[0] == memo_token:
                return hit[1]
            total = self._measure_clip_duration_s(clip, project, segments)
            self._duration_memo[(id(project), clip.id)] = (memo_token, total)
            return total
        return self._measure_clip_duration_s(clip, project, segments)

    def _measure_clip_duration_s(self, clip, project, segments):
        return core_render.clip_duration_s(clip, self.post_config_for_clip(clip, project),
                                           self.project_sample_rate(), segments)

    def _clip_render_requests(self, clip, project=None):
        """`([(path, post_config, range_s), ...], rate)`: the renders whose
        concatenation is `rendered_clip_samples`, or None for a clip with
        no audio."""
        rate = self.project_sample_rate()
        if clip.is_nested:
            path = self.nested_audio_path(clip, project)
            if not path:
                return None
            return [(path, self.post_config_for_clip(clip, project), None)], rate
        requests = core_render.clip_render_requests(clip, lambda c: self.post_config_for_clip(c, project))
        return None if requests is None else (requests, rate)

    def rendered_clip_samples(self, clip, project=None):
        """`(samples, rate)` for the clip's segments concatenated and
        post-processed, or None. The timeline draws its waveform from this
        so it shows what the transport plays."""
        plan = self._clip_render_requests(clip, project)
        if plan is None:
            return None
        requests, rate = plan
        return core_render.render_requests(requests, rate)

    def rendered_clip_samples_async(self, clip, project, on_ready) -> None:
        """`rendered_clip_samples` without rendering on this thread:
        `on_ready((samples, rate) or None)` runs at once when every render is
        in the memo, otherwise on the GUI thread once the pool has made the
        missing ones (`post.render_async`)."""
        plan = self._clip_render_requests(clip, project)
        if plan is None:
            on_ready(None)
            return
        requests, rate = plan
        parts = [post.cached_render(path, config, rate, range_s) for path, config, range_s in requests]
        missing = [i for i, part in enumerate(parts) if part is None]
        if not missing:
            on_ready(core_render.concat_renders(parts, rate))
            return
        waiting = [len(missing)]

        def landed(index, rendered):
            parts[index] = rendered
            waiting[0] -= 1
            if waiting[0] == 0:
                on_ready(core_render.concat_renders([p for p in parts if p is not None], rate))

        for index in missing:
            path, config, range_s = requests[index]
            post.render_async(path, config, rate, range_s, lambda rendered, index=index: landed(index, rendered))

    def _on_renders_ready(self) -> None:
        post.drain()

    def wait_for_renders(self, timeout_s: float = 30.0) -> None:
        """Test hook: blocks until the render pool is idle and every finished
        render has been delivered."""
        post.wait_idle(timeout_s)
        QApplication.processEvents()

    def build_arrangement(self, project=None):
        """Every `compute_arrangement` call goes through here so they all
        measure clips the same way. Default: the `level` project, the one
        the timeline and transport show. The clip's post config decides
        whether onset alignment applies (trim already cut the silence)."""
        project = project or self.level
        docks_ready = self.settings_dock is not None and self.fx_dock is not None
        with self.inputs_scope():
            key = (revision.TEXT, revision.MODEL, revision.FILES, self.backend.id, docks_ready,
                   self._post_inputs_fingerprint(project) if docks_ready else None,
                   post.RENDERS, tuple(sorted(self._closed_child_states.items())),
                   tuple(child.state_cache for child in self.children.values()),
                   tuple(p.state_cache for p in self.parked_project_list()))
            hit = self._arrangement_memo.get(id(project))
            if hit is not None and hit[0] == key:
                if revision.VERIFY:
                    self._verify_arrangement(hit[1], self._compute_arrangement(project, docks_ready))
                return hit[1]
            arrangement = self._compute_arrangement(project, docks_ready)
            self._arrangement_memo[id(project)] = (key, arrangement)
            return arrangement

    def _compute_arrangement(self, project, docks_ready: bool):
        return compute_arrangement(project.document, engine_id=self.backend.id,
                                   clip_duration=lambda clip: self.clip_duration_s(clip, project),
                                   clip_estimate=self.nested_estimate_s,
                                   clip_post_config=(lambda clip: self.post_config_for_clip(clip, project))
                                   if docks_ready else None)

    @staticmethod
    def _verify_arrangement(cached, fresh) -> None:
        def shape(arrangement):
            return [(p.clip.id, p.estimated) for p in arrangement.placed]

        if shape(cached) != shape(fresh) or any(
                abs(a.start_s - b.start_s) > 1e-6 or abs(a.duration_s - b.duration_s) > 1e-6
                for a, b in zip(cached.placed, fresh.placed)):
            raise StaleCacheError("the cached arrangement is stale: the document or a placement input "
                                  "changed without moving a revision counter")

    # --- Options: engine / device / theme ---------------------------------

    def _sync_jit_action_enabled(self) -> None:
        supported = self.backend.capabilities.supports_jit_streaming
        self.jit_action.setEnabled(supported)
        self.jit_action.setToolTip(tr(JIT_TIP) if supported else tr("{display_name} doesn't support streaming - runs "
                                                                    "as Standard.",
                                                                    display_name=self.backend.display_name))

    def _on_jit_toggled(self, checked: bool) -> None:
        self.jit_enabled = checked
        self.settings["jit_enabled"] = checked
        self.schedule_save()

    # --- Options: settings window ---------------------------------------------

    def open_settings_window(self, page: str | None = None):
        """Options > Settings...: the program and project settings
        (kokoro_gui/qt/settings_window.py). Window-modal, opened with
        `open()` so tests can drive it."""
        from kokoro_gui.qt.settings_window import SettingsWindow

        self.settings_window = SettingsWindow(self)
        if page:
            self.settings_window.show_page(page)
        self.settings_window.open()
        return self.settings_window

    # --- Options: storage ------------------------------------------------------

    def open_storage_dialog(self) -> StorageDialog:
        """Options > Storage...: cache sizes, Clear and the size limit
        (kokoro_gui/qt/storage_dialog.py). Window-modal, opened with `open()`."""
        dialog = StorageDialog(self)
        dialog.open()
        self._storage_dialog = dialog
        return dialog

    def trim_segment_cache_async(self) -> None:
        """Keeps the generated audio cache under
        `settings["segment_cache_max_mb"]` (0 = no limit) on a worker thread.
        Runs at launch and when a generate ends. One trim at a time."""
        if self._cache_trim_thread is not None and self._cache_trim_thread.is_alive():
            return
        self._cache_trim_thread = trim_in_background(
            self.settings.get("segment_cache_max_mb", cache_admin.DEFAULT_MAX_MB), cache_admin.segment_cache_dir())

    def wait_for_cache_trim(self, timeout_s: float = 30.0) -> None:
        """Blocks until a running trim has finished. For tests and scripts."""
        if self._cache_trim_thread is not None:
            self._cache_trim_thread.join(timeout_s)

    # --- Options: transcript details ----------------------------------------

    def details_flags(self) -> dict:
        """Which transcript overlays are on: each `spec.DETAIL_LAYERS` key,
        True when "Show details" and that layer's toggle both are."""
        on = bool(self.settings.get("transcript_details", False))
        return {key: on and bool(self.settings.get(key, True)) for key, _label in spec.DETAIL_LAYERS}

    def set_transcript_details(self, on: bool) -> None:
        """Options > Transcript details > Show details."""
        self.settings["transcript_details"] = bool(on)
        self._sync_details_actions()
        self._apply_details()
        self.schedule_save()

    def set_details_layer(self, key: str, on: bool) -> None:
        """One overlay toggle under Options > Transcript details."""
        self.settings[key] = bool(on)
        self._sync_details_actions()
        self._apply_details()
        self.schedule_save()

    def _sync_details_actions(self) -> None:
        on = bool(self.settings.get("transcript_details", False))
        for action, checked in ((self.details_action, on),
                                *((self.details_layer_actions[k], bool(self.settings.get(k, True)))
                                  for k, _label in spec.DETAIL_LAYERS)):
            if action.isChecked() != checked:
                action.blockSignals(True)
                action.setChecked(checked)
                action.blockSignals(False)
        for key, action in self.details_layer_actions.items():
            action.setEnabled(on)
            action.setToolTip(tr(spec.DETAIL_LAYER_TIPS[key]) if on else tr("Turn on Show details first."))

    def _apply_details(self) -> None:
        if self.editor is not None:
            self.editor.rehighlight()
        if self.transcript_dock is not None:
            self.transcript_dock.refresh_info_strip()

    def clip_is_stale(self, clip) -> bool:
        """`dirty.is_clip_dirty` for one clip, with the inputs
        `Document.dirty_clips` would pass."""
        from kokoro_gui.daw.dirty import is_clip_dirty

        document = self.project_for(clip).document
        if clip.is_nested:
            return bool(document.nested_state_fn(clip)) if document.nested_state_fn is not None else True
        config_fn = document.generation_config_fn or document.effective_config_for_clip
        return is_clip_dirty(clip, document.clip_text(clip), config_fn(clip), key_fn=document.segment_key_fn)

    def clip_length_text(self, clip, stale: bool, rates=None):
        """The gutter's length for a clip: its rendered length, or an
        estimate while stale; None for a subproject or a music bed."""
        if clip is None or clip.has_placeholder:
            return None
        document = self.project_for(clip).document
        if stale and segment_view.has_pieces(clip):
            rates = fit_ops.speaking_rates(document) if rates is None else rates
            return segment_view.format_length(segment_view.estimated_length_s(document, clip, rates), estimate=True)
        seconds = self.clip_duration_s(clip)
        return segment_view.format_length(seconds) if seconds is not None else None

    def gap_labels(self, document=None) -> dict:
        """`{clip_id: label}` for every clip of `document` (default: the
        one the transcript shows) that `gap_label` labels, in one pass."""
        document = document or self.document
        labels = {}
        for clip_id, gap in segment_view.gaps_before(document).items():
            label = self._gap_text(gap)
            if label:
                labels[clip_id] = label
        return labels

    def gap_label(self, clip):
        """The label on the rule before a clip: the silence the arrangement
        puts there, or the time it's placed at. None for the first clip."""
        return self._gap_text(segment_view.gap_before(self.project_for(clip).document, clip))

    @staticmethod
    def _gap_text(gap):
        if gap is None or gap[0] == "first":
            return None
        kind, seconds = gap
        if kind == "time":
            return tr("at {length}", length=segment_view.format_length(seconds))
        if kind == "overlap":
            return tr("overlap {seconds:.2f} s", seconds=seconds)
        text = tr("gap {seconds:.2f} s", seconds=seconds)
        if kind == "paragraph":
            text += " ¶"
        elif kind == "override":
            text += tr(" (set)")
        elif kind == "chapter":
            text += tr(" (chapter)")
        elif kind == "heading":
            text += tr(" (heading)")
        return text

    def _voice_label(self, clip) -> str:
        voice = self._assemble_generation_config(clip).get("voice") or ""
        if os.sep in voice or "/" in voice:
            voice = os.path.splitext(os.path.basename(voice))[0]
        return voice

    def segment_tooltip(self, clip, piece, stale: bool) -> str:
        """Hover text over one segment's text in the transcript."""
        document = self.project_for(clip).document
        count = len(segment_view.clip_pieces(document, clip))
        ending = tr("the end of the clip") if piece.index == count - 1 else tr(segment_view.LEVEL_ENDINGS[piece.level])
        words = ntr("{n} word", "{n} words", piece.words)
        lines = [tr("Segment {index} of {count} · {words} · ends at {ending}", index=piece.index + 1, count=count,
                    words=words, ending=ending)]
        segments = sorted(clip.segments, key=lambda s: s.order_index)
        if stale:
            rates = fit_ops.speaking_rates(document)
            seconds = segment_view.estimated_length_s(document, clip, rates, text=document.text[piece.start:piece.end])
            lines.append(tr("{length} (estimate) · stale", length=segment_view.format_length(seconds, estimate=True)))
        elif piece.index < len(segments):
            take = int((clip.overrides or {}).get("take", 0) or 0)
            lines.append(tr("{length} · take {take}",
                            length=segment_view.format_length(segments[piece.index].duration), take=take + 1))
        return "\n".join(lines)

    def clip_info_text(self, clip, offset=None) -> str:
        """The caret strip under the transcript: the clip's character,
        engine and voice, the segment at `offset`, its length, take, status
        and the gap before it."""
        if clip is None:
            return ""
        document = self.project_for(clip).document
        if clip.has_placeholder:
            return tr("Audio file") if clip.is_bed else tr("Subproject")
        character = document.get_character(clip.character_id)
        parts = [character.name if character is not None else tr("No character")]
        if segment_view.has_pieces(clip):
            backend = self.backend_for(clip)
            voice = self._voice_label(clip)
            parts.append(f"{getattr(backend, 'display_name', backend.id)} {voice}".strip())
            pieces = segment_view.clip_pieces(document, clip)
            piece = segment_view.piece_at(pieces, offset) if offset is not None else None
            if piece is not None:
                parts.append(tr("segment {index}/{count}", index=piece.index + 1, count=len(pieces)))
            elif pieces:
                parts.append(ntr("{n} segment", "{n} segments", len(pieces)))
        else:
            parts.append(tr("recording"))
        stale = self.clip_is_stale(clip)
        length = self.clip_length_text(clip, stale)
        if length:
            parts.append(length)
        if segment_view.has_pieces(clip):
            parts.append(tr("stale") if stale
                         else tr("take {take}", take=int((clip.overrides or {}).get("take", 0) or 0) + 1))
        parts.append(tr(STATUS_LABELS.get(clip.status, clip.status)).lower())
        gap = self.gap_label(clip)
        if gap:
            parts.append(gap)
        return " · ".join(parts)

    def set_device(self, device: str) -> None:
        """Options > Device: every loaded engine starts again on `device`.
        Refused while a generate runs (the engines would reload under it);
        while another job runs the choice is kept and the engines load on it
        later."""
        if self.is_generating() and device != self.settings.get("device", "auto"):
            for device_id, action in self.device_actions.items():
                action.setChecked(device_id == self.settings.get("device", "auto"))
            self.set_status(tr("A generate is running. Change the device once it finishes, or cancel it."), "warning")
            QMessageBox.warning(self, tr("Busy"), tr("A generate is running. Change the device once it finishes, "
                                                 "or cancel it."))
            return
        self.settings["device"] = device
        for device_id, action in self.device_actions.items():
            action.setChecked(device_id == device)
        self.schedule_save()
        if self.is_busy():
            return
        self.set_status(tr("Re-initializing engines on {device}...", device=device))
        for engine_id in sorted(self._ready_backends):
            lang_code = self.engine_settings(engine_id).get("lang_code")
            self._backends[engine_id].ensure_ready(lang_code, device=device)

    def set_theme(self, name: str) -> None:
        self.settings["theme"] = name
        theme.apply(QApplication.instance(), name)
        for theme_id, action in self.theme_actions.items():
            action.setChecked(theme_id == name)
        self.themeChanged.emit()
        self.schedule_save()

    def set_language(self, code: str) -> None:
        """Keeps the choice; the window changes at the next launch."""
        self.settings["language"] = code
        for other, action in self.language_actions.items():
            action.setChecked(other == code)
        self.schedule_save()
        self.set_status(tr("The language changes after you restart KokoroGUI."))

    def _sync_mixing_dock(self) -> None:
        wants = self.voices_backend().capabilities.supports_voice_mixing
        if wants and self.mixing_dock is not None and self.mixing_dock.backend_id != self.voices_backend().id:
            # Another mixing engine: rebuild the editor for its voices.
            self._drop_voices_dock(self.mixing_dock)
            self.mixing_dock = None
        if wants and self.mixing_dock is None:
            self.mixing_dock = MixingDock(self)
            self._place_voices_dock(self.mixing_dock, self._take_voices_placement())
        elif not wants and self.mixing_dock is not None:
            self._drop_voices_dock(self.mixing_dock)
            self.mixing_dock = None
        elif wants and self.mixing_dock is not None and self.mixing_dock.parent() is None:
            self._place_voices_dock(self.mixing_dock)

    def _sync_voice_clone_dock(self) -> None:
        wants = self.voices_backend().capabilities.supports_voice_cloning
        if wants and self.voice_clone_dock is not None and \
                self.voice_clone_dock.backend_id != self.voices_backend().id:
            self._drop_voices_dock(self.voice_clone_dock)
            self.voice_clone_dock = None
        if wants and self.voice_clone_dock is None:
            self.voice_clone_dock = VoiceCloneDock(self)
            self._place_voices_dock(self.voice_clone_dock, self._take_voices_placement())
        elif not wants and self.voice_clone_dock is not None:
            self._drop_voices_dock(self.voice_clone_dock)
            self.voice_clone_dock = None
        elif wants and self.voice_clone_dock is not None and self.voice_clone_dock.parent() is None:
            self._place_voices_dock(self.voice_clone_dock)

    def _drop_voices_dock(self, dock) -> None:
        """Removes a voice editor and unparents it: until the deferred
        delete runs it would still be a child answering to "dock_voices",
        and a layout restore could place it instead of the editor now
        shown. Where it was is kept for the editor that replaces it."""
        if not getattr(self, "_arranging", False):
            self._voices_placement = self._voices_placement_of(dock)
        dock.retire()
        self.removeDockWidget(dock)
        dock.setParent(None)
        dock.deleteLater()
        self._rebuild_panels_menu()

    def _voices_placement_of(self, dock) -> dict | None:
        """Where a voice editor sits: closed, floating (with its geometry),
        or its dock area and a tab neighbour. None when it isn't placed."""
        if dock.isFloating():
            return {"hidden": dock.isHidden(), "floating": True, "geometry": dock.geometry()}
        area = self.dockWidgetArea(dock)
        if area == Qt.DockWidgetArea.NoDockWidgetArea:
            return None
        neighbours = [other for other in self.tabifiedDockWidgets(dock) if other.objectName() != "dock_voices"]
        return {"hidden": dock.isHidden(), "floating": False, "area": area,
                "tab_with": neighbours[0] if neighbours else None,
                "front": not dock.isHidden() and not dock.visibleRegion().isEmpty()}

    def _take_voices_placement(self) -> dict | None:
        placement, self._voices_placement = getattr(self, "_voices_placement", None), None
        return placement

    def _place_voices_dock(self, dock, placement: dict | None = None) -> None:
        """Both capability-gated voice docks share the "Voices" tab title and
        objectName, so the tab strip doesn't jump when the engine changes
        and a saved layout places either one in the same slot. `placement`
        (`_voices_placement_of` the editor this one replaces) puts it where
        that one was, closed if it was closed; without it, the tab after
        Lexicon."""
        dock.setWindowTitle(tr("Voices"))
        dock.setObjectName("dock_voices")
        neighbour = placement.get("tab_with") if placement else None
        if neighbour is not None and (neighbour not in self._all_docks() or neighbour.isHidden()
                                      or neighbour.isFloating()):
            neighbour = None
        if placement and placement["floating"]:
            self.addDockWidget(self.dockWidgetArea(self.settings_dock), dock)
            dock.setFloating(True)
            dock.setGeometry(placement["geometry"])
        elif neighbour is not None:
            self.addDockWidget(self.dockWidgetArea(neighbour), dock)
            self.tabifyDockWidget(neighbour, dock)
        elif placement:
            self.addDockWidget(placement["area"], dock)
        else:
            self.addDockWidget(self.dockWidgetArea(self.settings_dock), dock)
            self.tabifyDockWidget(self.lexicon_dock, dock)
        if placement and placement["hidden"]:
            dock.hide()
        if placement and placement.get("front"):
            dock.raise_()
        elif self.settings_dock is not None:
            self.settings_dock.raise_()
        if hasattr(self, "workspaces"):
            self._watch_dock_layout(dock)
        self._rebuild_panels_menu()

    # --- File menu ----------------------------------------------------------

    def _sync_add_credits_action(self) -> None:
        """Add Credits needs something to put them around: text, or a subproject."""
        document = self.focus.document
        ready = bool(document.text.strip()) or bool(document.nested_clips())
        self.add_credits_action.setEnabled(ready)
        self.add_credits_action.setToolTip(tr(ADD_CREDITS_TIP) if ready else tr("Add some text or a subproject first."))

    def _rebuild_recent_menu(self) -> None:
        self.recent_menu.clear()
        recent = [p for p in self.settings.get("recent_projects", []) if isinstance(p, str)]
        if not recent:
            empty = self.recent_menu.addAction(tr("(empty)"))
            empty.setToolTip(tr("Projects you open or save are listed here."))
            empty.setEnabled(False)
            return
        for path in recent:
            action = self.recent_menu.addAction(project_io.project_title(path))
            action.setToolTip(path)
            action.triggered.connect(lambda checked=False, p=path: self.open_project(p))
        self.recent_menu.addSeparator()
        clear = self.recent_menu.addAction(tr("Clear list"))
        clear.setToolTip(tr("Empty this list. The project files stay."))
        clear.triggered.connect(self._clear_recent_projects)

    def _clear_recent_projects(self) -> None:
        project_io.clear_recent(self.settings)
        self.schedule_save()
        self._rebuild_recent_menu()

    def _sync_show_in_folder_actions(self) -> None:
        """Each entry is enabled only while its target exists on disk."""
        working = self.root.project_dir
        last = self._last_export_path
        for action, there, tip, missing_tip in (
            (self.show_project_file_action, bool(self.project_path) and os.path.exists(self.project_path),
             tr("Show the project's .tbaw file in your file manager."),
             tr("The project has no file yet. Save it first.")),
            (self.show_working_folder_action, bool(working) and os.path.isdir(working),
             tr("Open the folder KokoroGUI keeps this project's audio in while you work."),
             tr("The project has no working folder.")),
            (self.show_last_export_action, bool(last) and os.path.exists(last),
             tr("Show the last exported file in your file manager."),
             tr("No export to show. Export first, or the last one was moved.")),
        ):
            action.setEnabled(there)
            action.setToolTip(tip if there else missing_tip)

    def _reveal_path(self, path: str | None) -> None:
        if not reveal(path):
            self.set_status(tr("Nothing to show: that file or folder is gone."), "warning")

    def show_welcome(self) -> WelcomeDialog:
        """Window-modal via `open()`, not `exec()`, so engine init keeps
        reporting underneath and tests can drive it."""
        if self.welcome_dialog is None:
            self.welcome_dialog = WelcomeDialog(self)
        else:
            self.welcome_dialog.reload()
        if self.welcome_dialog.isVisible():
            self.welcome_dialog.raise_()
        else:
            self.welcome_dialog.open()
        return self.welcome_dialog

    def show_welcome_if_enabled(self) -> WelcomeDialog | None:
        """The launch-time trigger; `main.py` is its only caller, so the
        test fixture and the screenshot script never get a dialog."""
        if not self.settings.get("show_welcome", True):
            return None
        return self.show_welcome()

    def _switch_document(self, document, path: str | None, project_settings: dict | None = None) -> None:
        """The root project now holds `document` (New, Open, a migration);
        focus and level go back to it."""
        self.transport.stop()
        revision.bump_files()
        self.focus = self.level = self.root
        self.root.document = document
        if self._library_link_ids is not None:
            # First launch with the library: link what the presets import
            # made an exact copy of (one time only).
            entries = [e for e in self.character_library.list() if e.library_id in set(self._library_link_ids)]
            link_exact_matches(document, entries)
            self._library_link_ids = None
        self._resolve_library_into(document)
        self.project_path = os.path.abspath(path) if path else None
        self.project_settings = dict(project_settings or {})
        self._install_segment_key_fn()
        self._install_nested_state_fn(self.root)
        for engine_id in self._document_engine_ids(document):
            self._ensure_backend_ready(self._backend_for(engine_id))
        for backend in list(self._backends.values()):
            backend.on_project_opened(self.project_dir, self._engine_meta(backend.id))
        self.selection.clear()
        self.selection.set_playing_clip(None)
        if self.project_path:
            project_io.remember_recent(self.settings, self.project_path)
        else:
            self.settings["last_project"] = None
        self._rebuild_recent_menu()
        if self.editor is not None:
            self.editor.rebind_document()
        if self.transcript_dock is not None:
            self.transcript_dock.refresh_character_choices()
            self.transcript_dock.refresh_scope()
        if self.settings_dock is not None:
            self.settings_dock.rebuild_schema_form()
            self.settings_dock.refresh_scope_fields()
        if self.fx_dock is not None:
            # The project dir's fx/ir/ joins the impulse response list.
            self.fx_dock.refresh_ir_choices()
            self.fx_dock.refresh_for_selection()
        self._sync_video_dock()
        if self.output_dock is not None:
            self.output_dock.refresh()
        self.refresh_timeline()
        session = project_io.read_session(self.root.project_dir) if self.root.project_dir else None
        loop = (session or {}).get("loop_s")
        if isinstance(loop, list) and len(loop) == 2:
            self.set_loop_range(loop[0], loop[1], remember=False)
        else:
            self.set_loop_range(None, None, remember=False)
        monitor = (session or {}).get("monitor")
        self.set_monitor_mode(monitor if monitor in MONITOR_MODES else "dub", remember=False)
        self._restore_view(session)
        self.restore_queue(session)
        self._update_window_title()
        self.schedule_save()

    def _remember_view(self, keep_playhead: bool = False) -> None:
        """Writes the playhead, zoom, scrolls and selection to
        `session.json["view"]` (`resume_view.remember`)."""
        self._view_timer.stop()
        resume_view.remember(self, keep_playhead)

    def _restore_view(self, session) -> None:
        """Applies `session["view"]` after Open (`resume_view.restore`)."""
        resume_view.restore(self, session)

    def set_loop_range(self, start_s, end_s, remember: bool = True) -> None:
        """The transport's loop region (phase 2, A3), shaded on the ruler.
        Runtime state: it goes into the project dir's `session.json`, never
        into the document or the bundle. `None` clears it."""
        if start_s is None or end_s is None or abs(float(end_s) - float(start_s)) < 1e-3:
            loop = None
        else:
            loop = tuple(sorted((max(0.0, float(start_s)), max(0.0, float(end_s)))))
        self.transport.set_loop_range_s(*(loop or (None, None)))
        if self.timeline_dock is not None:
            self.timeline_dock.timeline_view.set_loop_s(loop)
        if remember and self.root.project_dir:
            session = project_io.read_session(self.root.project_dir) or {}
            session["loop_s"] = list(loop) if loop else None
            try:
                project_io.write_session(self.root.project_dir, session)
            except OSError:
                pass

    def set_monitor_mode(self, mode: str, remember: bool = True) -> None:
        """The transport dock's Dub / Original / Both (phase 5 D5). The
        transport plays the dub whatever the choice while the playing
        project has no source track; the choice comes back with one.
        Runtime state, like the loop region: `session.json`, never the
        document."""
        if mode not in MONITOR_MODES:
            return
        self._monitor_mode = mode
        self._apply_monitor_mode()
        if remember and self.root.project_dir:
            session = project_io.read_session(self.root.project_dir) or {}
            session["monitor"] = mode
            try:
                project_io.write_session(self.root.project_dir, session)
            except OSError:
                pass

    def _apply_monitor_mode(self) -> None:
        level = self.level
        available = project_io.source_track_path(level.document, level.project_dir) is not None
        self.transport.set_monitor(self._monitor_mode if available else "dub")
        if self.transport_dock is not None:
            self.transport_dock.set_monitor(self._monitor_mode, available=available)

    def loop_range(self):
        """`(start_s, end_s)` of the loop region, or None."""
        loop = self.transport.loop_range
        if loop is None:
            return None
        rate = float(self.transport.sample_rate)
        return loop[0] / rate, loop[1] / rate

    def _engine_meta(self, engine_id: str) -> dict:
        engines = self._project_manifest.get("engines") if isinstance(self._project_manifest, dict) else None
        block = (engines or {}).get(engine_id) if isinstance(engines, dict) else None
        meta = block.get("meta") if isinstance(block, dict) else None
        return dict(meta) if isinstance(meta, dict) else {}

    def _ask_cancel_generate_to_quit(self) -> bool:
        """True to cancel the running generate and quit, False to keep
        working (PG2). A method so tests can replace it."""
        box = QMessageBox(self)
        box.setWindowTitle(tr("Generate in progress"))
        box.setText(tr("A generate is still running."))
        quit_btn = box.addButton(tr("Cancel the generate and quit"), QMessageBox.ButtonRole.DestructiveRole)
        keep_btn = box.addButton(tr("Keep working"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(keep_btn)
        box.exec()
        return box.clickedButton() is quit_btn

    # -- closing the current project ----------------------------------------

    def _ask_close_choice(self) -> str:
        """Save / Discard / Cancel for a dirty project (grill TB12). A
        method so tests can replace it."""
        box = QMessageBox(self)
        box.setWindowTitle(tr("Unsaved changes"))
        box.setText(self._unsaved_changes_text())
        save_btn = box.addButton(tr("Save"), QMessageBox.ButtonRole.AcceptRole)
        discard_btn = box.addButton(tr("Discard"), QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(tr("Cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(save_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is save_btn:
            return "save"
        if clicked is discard_btn:
            return "discard"
        return "cancel"

    def _unsaved_changes_text(self) -> str:
        """The close prompt's line: the root, and by name any subproject
        whose unsaved edits it carries (one prompt for the whole tree)."""
        text = tr("{project_title} has unsaved changes.", project_title=project_io.project_title(self.project_path))
        children = [c.title() for c in self.children.values() if c.dirty]
        if children:
            text += tr(" Changed subprojects: ") + ", ".join(children) + "."
        return text

    def _close_current_project(self, then) -> None:
        """Runs `then()` once the open project is put away: a clean project
        is GC'd and released; a dirty one asks Save / Discard / Cancel, and
        Save continues after the background Save succeeds. A project the
        running queue still has work for is parked instead of released
        (plan 30): it keeps its dir and lock and goes on generating. Discard
        is refused for it, since its results would land in a dir being
        deleted. An Untitled one is asked about even when clean, so its
        results get a file to be saved to."""
        if not self.root.project_dir:
            then()
            return
        self._remember_view()
        park = self._open_tree_has_work()
        if not self.is_project_dirty() and not (park and not self.project_path):
            if park:
                self._park_open_tree()
            else:
                self._teardown_project(discard=False)
            then()
            return
        choice = self._ask_close_choice()
        if choice == "cancel":
            return
        if choice == "discard":
            if self._open_tree_has_work():
                QMessageBox.warning(
                    self, tr("Still generating"),
                    tr("{project_title} is still generating. Cancel its queued work "
                       "in the Queue dock before you discard its changes.",
                       project_title=project_io.project_title(self.project_path)))
                return
            self._teardown_project(discard=True)
            then()
            return
        path = self.project_path
        if not path:
            path = self._save_as_path_dialog()
            if not path:
                return
            self.project_path = path

        def _after_save():
            if self._open_tree_has_work():
                # Results that land from now on stay in the dir, as they
                # would after any Save made while generating.
                self._park_open_tree()
                then()
                return
            if self.is_project_dirty():
                # An edit landed while the zip was written (plan 46 F2): the
                # file doesn't hold it, so ask again instead of putting it away.
                self._close_current_project(then)
                return
            self._teardown_project(discard=False)
            then()

        self._save_bundle(self.project_path, then=_after_save)

    def _teardown_project(self, discard: bool) -> None:
        """Releases the locks (every open subproject's, then the root's); on
        Discard deletes the dirs (the zip has the last saved state),
        otherwise GCs orphaned segments (TB11: only at close, when no undo
        history can point at them any more)."""
        self._teardown_children(discard)
        root = self.root
        if root.lock is not None:
            if not discard:
                try:
                    project_io.gc_project_dir(root.project_dir, root.document)
                except OSError:
                    pass
            root.lock.release()
            root.lock = None
        if discard and root.project_dir:
            project_io.delete_project_dir(root.project_dir)
        root.project_dir = None
        root.project_id = None
        root.manifest = {}
        root.dirty = False

    def _evict_other_project_dirs(self) -> None:
        """TB13: only the open project's dir stays; every other clean,
        unlocked dir under `cache/projects/` goes. A parked project's dir is
        locked, so it stays too."""
        try:
            project_io.evict_project_dirs(self.root.project_dir)
        except OSError:
            pass

    # -- parking: a project that keeps generating after another opens (plan 30)

    def can_park_generation(self) -> bool:
        """Open and New may run while a generate does: the generate is the
        queue's (every result names its project), and no project IO, export
        or other job holds the window."""
        return self.queue_active and not self._converting and not self.is_io_busy()

    def _open_tree_has_work(self) -> bool:
        """The running queue has queued or running items for the open root
        or one of its open subprojects."""
        if not self.queue_active:
            return False
        ids = set(self.projects)
        return any(item.project_id in ids for item in self.generation_queue.pending())

    def _park_open_tree(self) -> None:
        """Moves the open root and its subprojects to `parked_projects` as
        they are (document, dir, lock, session), and puts a placeholder root
        in their place for New or Open to fill. The placeholder shows the
        same document until the next project is in, like a closed one."""
        root = self.root
        tree = ParkedTree(root=root, children=dict(self.children))
        for project in tree.projects():
            self._autosave_one(project)
        self.parked_projects[root.project_id] = tree
        self.children = {}
        self._missing_children.clear()
        self._closed_child_states.clear()
        self.root = OpenProject(document=root.document)
        self.focus = self.level = self.root
        self._queue_changed()

    def _unpark(self, tree) -> None:
        """Open on a parked project: its tree becomes the open one again,
        as it is now, results and all. Nothing is read from disk."""
        self.parked_projects.pop(tree.root.project_id, None)
        self.root = tree.root
        self.children = dict(tree.children)
        self._missing_children.clear()
        self._closed_child_states.clear()
        self._switch_document(tree.root.document, tree.root.path, tree.root.project_settings)
        self._evict_other_project_dirs()
        self.set_status(tr("Opened {title}.", title=tree.root.title()))

    def _release_parked(self, tree, evict: bool = True) -> None:
        """A parked tree's last item ended: autosave, GC and unlock each
        project, deepest first, then evict the clean dirs (unless `evict` is
        False: quit evicts once, keeping the dir launch resumes). A dirty dir
        stays for the recover prompt, the way a crash leaves one."""
        self.parked_projects.pop(tree.root.project_id, None)
        for project in sorted(tree.projects(), key=_depth_in(tree), reverse=True):
            self._autosave_one(project)
            if project.lock is not None:
                try:
                    project_io.gc_project_dir(project.project_dir, project.document)
                except OSError:
                    pass
                project.lock.release()
                project.lock = None
            self._arrangement_memo.pop(id(project), None)
            self._pending_render_after_generate.pop(project.project_id, None)
        if evict:
            self._evict_other_project_dirs()

    def release_finished_parked(self) -> None:
        """Releases every parked tree the queue has no queued or running item
        for any more."""
        if not self.parked_projects:
            return
        pending = {item.project_id for item in self.generation_queue.pending()}
        for tree in list(self.parked_projects.values()):
            if pending.isdisjoint(tree.ids()):
                self._release_parked(tree)

    def _release_all_parked(self) -> None:
        """Quit: every parked tree is released. A paused queue's items for
        one were written to its own `session.json` and come back when it is
        opened again."""
        for tree in list(self.parked_projects.values()):
            ids = tree.ids()
            self.generation_queue.items = [i for i in self.generation_queue.items if i.project_id not in ids]
            self._release_parked(tree, evict=False)

    # -- new ------------------------------------------------------------------

    def _replace_blocked(self, what: str, park: bool = False) -> bool:
        """True (with a message) when a job holds the project: a generate
        works in its dir and an IO job writes it, so nothing may replace or
        close it now. Open, New, New from Template and an Import Text that
        starts a new project all ask this first. With `park` (Open and New),
        a running queue doesn't block: its project is parked and goes on
        generating (plan 30)."""
        if park and self.is_generating() and self.can_park_generation():
            return False
        if self.is_generating():
            QMessageBox.warning(self, tr("Busy"), tr("A generate is running in this project. Wait for it to finish, "
                                                 "or cancel it, before {what}.", what=what))
            return True
        if self.is_busy():
            QMessageBox.warning(self, tr("Busy"), tr("Finish or cancel the current job before {what}.", what=what))
            return True
        return False

    def new_project(self, then=None) -> None:
        """File > New. `then()` runs once the new project is in place.
        Refused while a job runs, like Open, except a running queue: it goes
        on in the background (plan 30)."""
        if self._replace_blocked(tr("starting a new project"), park=True):
            return

        def _start():
            document = project_io.new_document_from(self.character_library, self.settings)
            self.project_settings = {}
            self._begin_untitled_project_dir(document)
            self._switch_document(document, None)
            self._evict_other_project_dirs()
            self.set_status(tr("New project with the library's characters. Save As to name it."))
            if then is not None:
                then()

        self._close_current_project(_start)

    # -- open -----------------------------------------------------------------

    def open_project(self, path: str) -> None:
        # A running queue goes on in the background: the open project is
        # parked when it still has work (plan 30).
        if self._replace_blocked(tr("opening another project"), park=True):
            return
        if not os.path.isfile(path):
            QMessageBox.warning(self, tr("Open failed"), tr("Couldn't read {path}.", path=path))
            project_io.forget_recent(self.settings, path)
            self._rebuild_recent_menu()
            return
        if project_io.format_for_path(path) != "tbaw":
            self._open_json_project(path)
            return
        try:
            info = project_io.inspect_bundle(path)
        except project_io.ProjectError as e:
            QMessageBox.warning(self, tr("Open failed"), str(e))
            return
        if self.project_path and os.path.abspath(path) == self.project_path and self.project_id == info.project_id:
            return  # already open: the welcome dialog's Resume
        tree = self.parked_projects.get(info.project_id)
        if tree is not None:
            if tree.root.path and os.path.abspath(path) == os.path.abspath(tree.root.path):
                # Still generating in the background: it comes back as it is,
                # unless its work ended while the open project was saved.
                self._close_current_project(lambda: self._unpark(tree) if self.parked_projects.get(
                    info.project_id) is tree else self._open_bundle(info))
            else:
                QMessageBox.warning(self, tr("Busy"), tr("{title} is still generating in the background and "
                                                     "has the same project id. Wait for it to finish, or cancel it, "
                                                     "before opening this copy.", title=tree.root.title()))
            return
        self._close_current_project(lambda: self._open_bundle(info))

    def _ask_recover_choice(self, session: dict, info: project_io.BundleInfo, project_dir: str) -> str:
        """Recover prompt (grill TB15): "keep" the unsaved session, "take"
        the file (wipe and extract fresh) or "cancel". A method so tests can
        replace it."""
        stamp = ""
        try:
            stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(
                os.path.getmtime(os.path.join(project_dir, project_io.DOCUMENT))))
        except OSError:
            pass
        lines = [tr("Recover unsaved changes from {stamp}?", stamp=stamp) if stamp else tr("Recover unsaved changes?")]
        theirs = session.get("source_path")
        if theirs and os.path.abspath(theirs) != os.path.abspath(info.path):
            lines.append(tr("They were made on {theirs}.", theirs=theirs))
        changed = not project_io.session_matches_file(session, info)
        if changed:
            lines.append(tr("The file was changed outside KokoroGUI since."))
        box = QMessageBox(self)
        box.setWindowTitle(tr("Recover project"))
        box.setText("\n".join(lines))
        keep_btn = box.addButton(tr("Keep session"), QMessageBox.ButtonRole.AcceptRole)
        take_btn = box.addButton(tr("Take file") if changed else tr("Discard session"),
                                 QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(tr("Cancel"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(keep_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is keep_btn:
            return "keep"
        if clicked is take_btn:
            return "take"
        return "cancel"

    def _open_bundle(self, info: project_io.BundleInfo) -> None:
        """Steps 1-5 of Open (Claude/old/PLAN_tbaw_bundle.md section 6): the
        project dir and its lock, the recover prompt, the free-space check,
        the small entries on this thread, the audio on a background thread
        behind `is_busy` with the editor read-only."""
        try:
            project_dir = project_io.choose_project_dir(info.project_id, info.path)
        except project_io.ProjectError as e:
            QMessageBox.warning(self, tr("Open failed"), str(e))
            self._start_untitled_after_failed_open()
            return
        try:
            lock = project_io.ProjectLock(project_dir).acquire()
        except project_io.ProjectLockedError as e:
            QMessageBox.warning(self, tr("Already open"), str(e))
            self._start_untitled_after_failed_open()
            return
        try:
            project_io.sweep_orphan_dirs()
        except OSError:
            pass

        session = project_io.read_session(project_dir)
        recovered = False
        extract = True
        # Unsaved subproject edits (phase 4) count as the project's own: the
        # recover prompt covers them, and taking the file drops them too.
        child_dirs = [d for d in project_io.child_dirs_of(info.path) if not project_io.is_locked(d)]
        dirty_children = [d for d in child_dirs if (project_io.read_session(d) or {}).get("dirty")]
        action = project_io.open_action(session, info, project_dir, dirty_children)
        if action == "recover":
            choice = self._ask_recover_choice(session, info, project_dir)
            if choice == "cancel":
                lock.release()
                self._start_untitled_after_failed_open()
                return
            if choice == "keep":
                recovered = True
                extract = False
            else:
                project_io.wipe_project_dir(project_dir)
                for child_dir in child_dirs:
                    project_io.delete_project_dir(child_dir)
        elif action == "reuse":
            extract = False  # a clean extraction of this very file: Resume is fast
        else:
            project_io.wipe_project_dir(project_dir)

        if not extract:
            self._finish_open(info, project_dir, lock, recovered)
            return

        heavy_bytes = project_io.heavy_bytes(info)
        try:
            project_io.check_free_space(project_io.projects_root(), heavy_bytes, tr("open the project"))
            project_io.extract_small(info, project_dir)
        except (project_io.ProjectError, OSError) as e:
            lock.release()
            QMessageBox.warning(self, tr("Open failed"), str(e))
            self._start_untitled_after_failed_open()
            return

        if heavy_bytes == 0:
            self._finish_open(info, project_dir, lock, recovered)
            return

        self._begin_project_io(tr("Opening {project_title}...", project_title=project_io.project_title(info.path)),
                               read_only=True)

        def _work():
            project_io.extract_audio(info, project_dir, progress=self._io_progress(tr("Extracting audio")))

        def _done(_result, error):
            self._end_project_io(read_only=True)
            if error is not None:
                lock.release()
                QMessageBox.warning(self, tr("Open failed"), str(error))
                self._start_untitled_after_failed_open()
                return
            self._finish_open(info, project_dir, lock, recovered)

        self._run_project_io(_work, _done)

    def _start_untitled_after_failed_open(self) -> None:
        """The previous project was already put away when an Open fails
        partway; the window can't sit on a document with no dir."""
        if self.root.project_dir:
            return
        document = project_io.new_document_from(self.character_library, self.settings)
        self.project_settings = {}
        self._begin_untitled_project_dir(document)
        self._switch_document(document, None)

    def _finish_open(self, info, project_dir: str, lock, recovered: bool) -> None:
        """Steps 6 and 7: the document, the session record, the TB9 status
        line, and the backend's `on_project_opened`."""
        versions = self._engine_versions(info.manifest)
        previous_session = project_io.read_session(project_dir)
        try:
            loaded = project_io.finish_open(info, project_dir, versions, recovered=recovered)
        except (OSError, ValueError, KeyError) as e:
            lock.release()
            QMessageBox.warning(self, tr("Open failed"), tr("Couldn't read the project: {error}", error=e))
            self._start_untitled_after_failed_open()
            return
        self.carry_proof_over(previous_session, project_dir)
        self.carry_queue_over(previous_session, project_dir)
        root = self.root
        root.lock = lock
        root.project_dir = project_dir
        root.project_id = info.project_id
        root.manifest = dict(info.manifest)
        root.dirty = bool(recovered)
        self._switch_document(loaded.document, info.path, loaded.project_settings)
        self._evict_other_project_dirs()
        for notice in loaded.notices:
            self.set_status(notice, "warning")
        if not loaded.notices:
            self.set_status(tr("Opened {project_title}.", project_title=project_io.project_title(info.path)))
        self.announce_restored_queue()
        if project_io.video_settings(self.root.project_settings) is not None and self.video_path() is None:
            self._offer_video_relink()

    def _open_json_project(self, path: str) -> None:
        """TB6: a 4.0-preview `.json` project opens, gets a project id and a dir,
        has its segments rekeyed and copied in (`migrate_segments`), and is
        saved as `<name>.tbaw` next to the `.json`, which then becomes the
        recent entry. A `.tbaw` already there from an earlier migration is
        opened instead. An unwritable directory falls through to Save As."""
        target = project_io.bundle_path_for(path)
        if os.path.isfile(target):
            self.open_project(target)
            return
        loaded = project_io.load_json_project(path)
        if loaded is None:
            QMessageBox.warning(self, tr("Open failed"), tr("Couldn't read {path}.", path=path))
            project_io.forget_recent(self.settings, path)
            self._rebuild_recent_menu()
            return

        def _migrate():
            self.project_settings = dict(loaded.project_settings)
            self._begin_untitled_project_dir(loaded.document)
            self.document = loaded.document
            self._install_segment_key_fn()
            audio_format = project_io.bundle_options(self.project_settings)["audio_format"]
            counts = project_io.migrate_segments(loaded.document, self.project_dir, self._assemble_generation_config,
                                                 self.document.segment_key_fn, audio_format)
            self._switch_document(loaded.document, None, self.project_settings)
            project_io.forget_recent(self.settings, path)
            self._rebuild_recent_menu()
            if counts["adopted"] or counts["dropped"]:
                self.set_status(tr("Migrated {file}: {adopted} segment(s) kept, "
                                   "{dropped} will regenerate.", file=os.path.basename(path),
                                   adopted=counts['adopted'], dropped=counts['dropped']), "info")
            save_to = target
            if not os.access(os.path.dirname(os.path.abspath(target)) or ".", os.W_OK):
                save_to = self._save_as_path_dialog()
                if not save_to:
                    return
            self.project_path = os.path.abspath(save_to)
            project_io.remember_recent(self.settings, self.project_path)
            self._rebuild_recent_menu()
            self._update_window_title()
            self._save_bundle(self.project_path)

        self._close_current_project(_migrate)

    def open_project_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("Open project"), "", tr(project_io.PROJECT_FILTER))
        if path:
            self.open_project(path)

    # -- save -----------------------------------------------------------------

    def save_project(self) -> None:
        if not self.project_path:
            self.save_project_as_dialog()
            return
        # Save runs beside a generate: the plan only bundles files that clips
        # already point at, and a result is applied after its file is
        # written. Anything that lands while the zip is written marks the
        # project dirty again afterwards (`_recheck_dirty`).
        if self.is_io_busy():
            QMessageBox.warning(self, tr("Busy"), tr("Finish or cancel the current job before saving."))
            return
        self._save_bundle(self.project_path, then=self._recheck_dirty)

    def _recheck_dirty(self) -> None:
        """After a Save: a result or an edit that landed while the zip was
        being written isn't in it. The autosave check compares each open
        project with the digest the Save recorded and marks it dirty again."""
        for project in self.open_projects():
            self._autosave_one(project)
        self._update_window_title()

    def save_project_as(self, path: str) -> None:
        """Save As keeps the project dir (it's keyed by `project_id`), so no
        `audio_path` changes; only `source_path` moves. Refused while a
        generate runs, like Open."""
        if self.is_generating():
            QMessageBox.warning(self, tr("Busy"), tr("A generate is running. Wait for it to finish, or cancel it, "
                                                 "before Save As."))
            return
        if self.is_busy():
            QMessageBox.warning(self, tr("Busy"), tr("Finish or cancel the current job before saving."))
            return
        new_path = os.path.abspath(project_io.bundle_path_for(path))
        self._rebase_linked_paths(new_path)
        self._rebase_video_path(new_path)
        self.project_path = new_path
        project_io.remember_recent(self.settings, self.project_path)
        self._rebuild_recent_menu()
        self._update_window_title()
        self._save_bundle(self.project_path)

    def _save_as_path_dialog(self) -> str | None:
        start = self.project_path or ""
        path, _ = QFileDialog.getSaveFileName(self, tr("Save project as"), start, tr(project_io.PROJECT_FILTER))
        return os.path.abspath(project_io.bundle_path_for(path)) if path else None

    def save_project_as_dialog(self) -> None:
        path = self._save_as_path_dialog()
        if path:
            self.save_project_as(path)

    def _save_bundle(self, path: str, then=None) -> None:
        """Save (Claude/old/PLAN_tbaw_bundle.md section 3): the document and
        assets are planned on this thread (a snapshot), the zip is written
        on a background thread behind `is_busy`, and the session record is
        written back here. `then()` runs after a successful save."""
        if self._save_timer.isActive():
            self.save_settings()
        root = self.root
        try:
            # Open subprojects first (deepest first): an embedded child's
            # bundle goes into its parent's project dir, where the parent's
            # plan picks it up; a linked child's to its own file.
            child_plans, warnings = self._plan_child_saves(FX_PRESETS_DIR)
            plan, root_warnings = project_io.plan_save(
                root.document, root.project_settings, path, root.project_dir, root.project_id,
                self._backend_for, FX_PRESETS_DIR, project_io.read_session(root.project_dir), root.manifest,
                pending_children={c.project_id for c, _p, _s in child_plans if c.parent_id == root.project_id},
                project_fx=self.fx_dock.project_fx_state() if self.fx_dock is not None else None,
            )
            warnings = [*warnings, *root_warnings]
        except Exception as e:  # noqa: BLE001 - surfaced, never a crash
            self.set_status(tr("Save failed: {error}", error=e), "error")
            return
        for warning in warnings:
            self.set_status(tr("Save: {warning}", warning=warning), "warning")
        known_ids = list(engine_registry.list_engines())
        self._begin_project_io(tr("Saving {project_title}...", project_title=project_io.project_title(path)),
                               read_only=False)

        def _work():
            child_results = [project_io.write_bundle(child_plan, known_ids) for _c, child_plan, _s in child_plans]
            # The parent's plan listed its children's bundles by path; their
            # bytes are the ones just written.
            return child_results, project_io.write_bundle(plan, known_ids,
                                                          progress=self._io_progress(tr("Writing bundle")))

        def _done(result, error):
            self._end_project_io(read_only=False)
            if error is not None:
                self.set_status(tr("Save failed: {error}", error=error), "error")
                return
            child_results, result = result
            self._record_child_saves(child_plans, child_results)
            root.manifest = dict(plan.manifest)
            try:
                self._record_saved(root, path, result)
            except OSError as e:
                self.set_status(tr("Saved, but couldn't record the session: {error}", error=e), "warning")
            self._update_window_title()
            if self.any_project_dirty():
                self.set_status(tr("Saved {project_title}. Edits made while saving are still unsaved.",
                                   project_title=project_io.project_title(path)),
                                "info")
            else:
                self.set_status(tr("Saved {project_title}.", project_title=project_io.project_title(path)), "success")
            if then is not None:
                then()

        self._run_project_io(_work, _done)

    # -- reference video (phase 5, TB16) -----------------------------------------

    def video_path(self) -> str | None:
        """The file the video dock plays: the root project's
        `project_settings["video"]["path"]` when that file exists, else the
        copy Open extracted from the bundle, else None."""
        root = self.root
        return project_io.video_source(root.project_settings, root.path, root.project_dir, root.manifest)

    def _sync_video_dock(self) -> None:
        if self.video_dock is None:
            return
        block = project_io.video_settings(self.root.project_settings)
        if block is None:
            self.video_dock.set_video(None)
            return
        path = self.video_path()
        missing = None if path else (project_io.resolve_video_path(self.root.project_settings, self.root.path)
                                     or block["path"])
        self.video_dock.set_video(path, block["offset_s"], missing=missing)

    def load_video(self, path: str) -> bool:
        """File > Load Video...: the root project's `project_settings["video"]`
        names `path`, relative to the project's file when it has one on the
        same drive. The offset is kept. Returns False when `path` isn't a file."""
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            QMessageBox.warning(self, tr("Load video"), tr("Couldn't read {path}.", path=path))
            return False
        project_io.trust_video(self.root.project_dir, path)
        block = project_io.video_settings(self.root.project_settings)
        self.root.project_settings["video"] = {
            "path": project_io.video_path_for(path, self.root.path),
            "offset_s": block["offset_s"] if block else 0.0,
        }
        self._sync_video_dock()
        if self.video_dock is not None and self.workspaces.active != SIMPLE:
            self.video_dock.show()
            self.video_dock.raise_()
        self.schedule_save()
        self.set_status(tr("Reference video: {file}.", file=os.path.basename(path)))
        return True

    def load_video_dialog(self) -> bool:
        path, _ = QFileDialog.getOpenFileName(self, tr("Load video"), "", tr(project_io.VIDEO_FILTER))
        return bool(path) and self.load_video(path)

    def set_video_offset(self, offset_s: float) -> None:
        """The video dock's offset box: video time is transport time plus
        `offset_s`."""
        block = self.root.project_settings.get("video")
        if not isinstance(block, dict):
            return
        block["offset_s"] = round(float(offset_s), 3)
        if self.video_dock is not None:
            self.video_dock.set_offset(block["offset_s"])
        self.schedule_save()

    def _offer_video_relink(self) -> bool:
        """The reference video is neither at its path nor in the bundle: ask
        for it, the way a missing linked subproject asks for its file (NP4)."""
        block = project_io.video_settings(self.root.project_settings) or {}
        missing = project_io.resolve_video_path(self.root.project_settings, self.root.path) or block.get("path")
        answer = QMessageBox.question(self, tr("Video not found"),
                                      tr("The reference video {missing} isn't there.\nFind the video file?",
                                         missing=missing))
        if answer == QMessageBox.StandardButton.Yes:
            return self.load_video_dialog()
        return False

    def _rebase_video_path(self, new_root_path: str) -> None:
        """Save As moved the root: a relative video path is rewritten for the
        new location (the video didn't move)."""
        absolute = project_io.resolve_video_path(self.root.project_settings, self.root.path)
        if absolute:
            self.root.project_settings["video"]["path"] = project_io.video_path_for(absolute, new_root_path)

    # -- background I/O plumbing ------------------------------------------------

    def _begin_project_io(self, status: str, read_only: bool) -> None:
        self.set_ui_state(True)
        self.set_status(status, "busy")
        self.transport_dock.set_progress(0, "")
        if read_only and self.editor is not None:
            self.editor.setReadOnly(True)

    def _end_project_io(self, read_only: bool) -> None:
        if read_only and self.editor is not None:
            self.editor.setReadOnly(False)
        self.set_ui_state(False)

    def _io_progress(self, label: str):
        def _progress(done, total):
            percent = (done / total * 100.0) if total else 100.0
            self.projectIoProgress.emit(percent, f"{label} {int(percent)}%")

        return _progress

    def _on_project_io_progress(self, percent: float, detail: str) -> None:
        self.transport_dock.set_progress(percent, detail)

    def _run_project_io(self, work, done) -> None:
        """`work()` on a plain thread (independent of the engine's worker
        loop, so an engine switch mid-save can't strand it); `done(result,
        error)` back on the GUI thread. One runs at a time: asked for while
        another runs (a Save, or entering a subproject, beside the queue's
        own open or mixdown), it waits its turn."""
        if self._io_thread is not None:
            self._io_waiting.append((work, done))
            return
        self._start_project_io(work, done)

    def _start_project_io(self, work, done) -> None:
        def _target():
            try:
                result = work()
                self._projectIoFinished.emit((done, result, None))
            except BaseException as e:  # noqa: BLE001 - delivered to the GUI thread
                self._projectIoFinished.emit((done, None, e))

        self._io_thread = threading.Thread(target=_target, name="project-io", daemon=True)
        self._io_thread.start()

    def _on_project_io_finished(self, payload) -> None:
        done, result, error = payload
        self._io_thread = None
        # Open, Save and a subproject render wrote or replaced files.
        revision.bump_files()
        try:
            done(result, error)
        finally:
            if self._io_waiting and self._io_thread is None:
                self._start_project_io(*self._io_waiting.pop(0))
            self._sync_generate_button()

    def wait_for_project_io(self, timeout_s: float = 60.0) -> None:
        """Blocks until the background Open/Save (if any) has finished and
        its completion has run on this thread. For tests and scripts."""
        deadline = time.time() + timeout_s
        while (self._io_thread is not None or self._io_waiting) and time.time() < deadline:
            thread = self._io_thread
            if thread is not None:
                thread.join(0.02)
            QApplication.processEvents()
        QApplication.processEvents()

    def import_text_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("Import text"), filter=tr("Documents (*.txt *.pdf *.epub)"))
        if path:
            self.import_text(path)

    def import_text(self, path: str, target: str | None = None) -> None:
        """File > Import Text. With no `target` the import wizard opens
        (`import_book`). An explicit `target` ("add" | "new") skips it and
        inserts the file's whole text as it is, with no cleanup. The file is
        read on a worker thread behind `is_busy` (`_read_book`); the rest
        runs when it is in."""
        if target is None:
            self.import_book(path)
            return
        self._read_book(tr("Reading {file}...", file=os.path.basename(path)),
                        lambda stop: text_extraction.extract_text_from_file(path, should_stop=stop),
                        lambda text: self._finish_import_text(path, text, target))

    def import_book(self, path: str, targets=IMPORT_TARGETS, default_target: str | None = None) -> None:
        """Reads `path` into sections on a worker thread, then shows the
        import wizard (`ImportDialog`) and runs the chosen path on its
        choices. `targets` limits which destinations the wizard offers (the
        welcome dialog has no project to add to)."""
        self._read_book(tr("Reading {file}...", file=os.path.basename(path)),
                        lambda stop: text_extraction.extract_sections(path, should_stop=stop),
                        lambda sections: self._finish_import_book(path, sections, targets, default_target))

    def _ask_import_choices(self, path: str, sections: list, targets, default_target):
        """The wizard, modal: `(target, [(title, text)])` or None on Cancel.
        Its own method so tests answer it without a modal."""
        dialog = ImportDialog(self, path, sections, targets=targets, default_target=default_target)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.choices()

    def _finish_import_book(self, path: str, sections: list, targets, default_target) -> None:
        if not sections:
            QMessageBox.warning(self, tr("Empty"), tr("No text found in that file."))
            return
        choice = self._ask_import_choices(path, sections, targets, default_target)
        if choice is None:
            return
        target, parts = choice
        if not parts:
            QMessageBox.warning(self, tr("Empty"), tr("Nothing was left to import after the cleanup."))
            return
        if target == IMPORT_SECTIONS and len(parts) > 1:
            self.new_from_sections(parts)
            return
        text = "\n\n".join(part for _title, part in parts)
        self._finish_import_text(path, text, "add" if target == IMPORT_ADD else "new")

    def _read_book(self, label: str, work, then) -> bool:
        """Runs `work(should_stop)` on a worker thread with the Transport
        dock busy, then `then(result)` on the GUI thread. Cancel sets
        `should_stop`; a failure (a book over the extraction limits, an
        unreadable file) is reported in a dialog. Returns False when a job
        is already running and nothing was started."""
        if self.is_busy() or self._text_read_thread is not None:
            self.set_status(tr("Wait for the current job to finish before importing text."), "warning")
            return False
        stop = self._text_read_stop = threading.Event()

        def _work():
            result = error = None
            try:
                result = work(stop.is_set)
            except Exception as e:  # noqa: BLE001 - reported on the GUI thread
                error = e
            try:
                self._textRead.emit((then, result, error))
            except RuntimeError:  # the window was closed while the file was being read
                pass

        self.begin_side_job()
        self.set_status(label, "busy")
        self._text_read_thread = threading.Thread(target=_work, name="import-text", daemon=True)
        self._text_read_thread.start()
        return True

    def _on_text_read(self, payload) -> None:
        then, result, error = payload
        self._text_read_thread = None
        self.end_side_job()
        if isinstance(error, text_extraction.ExtractionCancelled):
            self.set_status(tr("Import cancelled."), "warning")
            return
        if error is not None:
            message = str(error) or type(error).__name__
            self.set_status(tr("Import failed: {message}", message=message), "error")
            QMessageBox.critical(self, tr("Import failed"), tr("Read failed: {message}", message=message))
            return
        then(result)

    def wait_for_text_import(self, timeout_s: float = 30.0) -> None:
        """Test hook: blocks until the file-read thread (and any read its
        result starts) has finished and its result has been handled."""
        deadline = time.time() + timeout_s
        while self._text_read_thread is not None and time.time() < deadline:
            thread = self._text_read_thread
            if thread is not None:
                thread.join(0.02)
            QApplication.processEvents()
        QApplication.processEvents()

    def _finish_import_text(self, path: str, text: str, target: str) -> None:
        if not text:
            QMessageBox.warning(self, tr("Empty"), tr("No text found in that file."))
            return
        if target == "new":
            if self._replace_blocked(tr("starting a new project")):
                return
            self.new_project()
        editor = self.editor
        cursor = editor.textCursor()
        # A real editor insert: goes through contentsChange -> replace_text
        # and lands on the native undo stack like a paste would. The edit
        # block keeps Qt from coalescing it with whatever was typed just
        # before, so one Ctrl+Z removes exactly the import.
        cursor.beginEditBlock()
        cursor.insertText(text)
        cursor.endEditBlock()
        editor.setTextCursor(cursor)
        self.set_status(tr("Imported {file}.", file=os.path.basename(path)))

    def import_subtitles_dialog(self) -> None:
        patterns = " ".join("*" + ext for ext in subtitles.SUBTITLE_EXTENSIONS)
        path, _ = QFileDialog.getOpenFileName(self, tr("Import subtitles"), filter=tr("Subtitles ({patterns})",
                                                                                      patterns=patterns))
        if path:
            self.import_subtitles(path)

    def _ask_speaker_mapping(self, speakers: list, characters: list):
        """The speaker mapping dialog: `{speaker: choice}` or None on
        Cancel. Its own method so tests answer it without a modal."""
        return SpeakerMappingDialog.ask(speakers, characters, self)

    def _new_speaker_character(self, name: str, index: int):
        """A local character for a speaker the mapping dialog marked new,
        made the way Edit > Characters' Add makes one. No track until a
        clip uses it (grill PR4)."""
        color = DEFAULT_HIGHLIGHT_PALETTE[index % len(DEFAULT_HIGHLIGHT_PALETTE)]
        return self.make_character(name, color)

    def import_subtitles(self, path: str) -> list:
        """File > Import Subtitles (phase 5 D2): every cue of an SRT, VTT or
        ASS file becomes a paragraph at the end of the focus project's
        transcript and a clip locked in time at the cue's start, with the
        cue as its `source_text` and the cue's length as its target
        duration (`kokoro_gui.daw.undo.ImportCuesCommand`). When the file
        names speakers, the mapping dialog asks once which character voices
        each; Cancel imports nothing. One undo step. Returns the new clips'
        ids ([] when nothing was imported)."""
        try:
            cues = subtitles.parse(path)
        except (OSError, subtitles.SubtitleError) as e:
            QMessageBox.critical(self, tr("Import failed"), tr("Read failed: {error}", error=e))
            return []
        if not cues:
            QMessageBox.warning(self, tr("Empty"), tr("No subtitle cues found in that file."))
            return []
        document = self.document
        rows = speaker_rows(cues)
        mapping = {row: NARRATOR for row in rows or [NO_SPEAKER]}
        if rows:
            answer = self._ask_speaker_mapping(rows, list(document.characters))
            if answer is None:
                return []
            mapping.update({k: v for k, v in answer.items() if k in mapping})
        character_ids, new_characters = resolve_mapping(mapping, document.characters, self._new_speaker_character)
        command = ImportCuesCommand(cues, [character_ids[cue.speaker or NO_SPEAKER] for cue in cues],
                                    new_characters)
        document.undo_stack.push(command)
        if self.editor is not None:
            self.editor.load_text(document.text)
        self.on_characters_changed()
        self.set_status(tr("Imported {count} subtitle cue(s) from {file}.", count=len(cues),
                           file=os.path.basename(path)))
        return command.clip_ids

    def import_audio_dialog(self) -> None:
        """File > Import Audio...: picks a file, then asks what it is
        (`recording_import.ImportAudioDialog`): a music bed (phase 5 P2) or
        a recording to edit as text (P3), with its transcript from Whisper
        or a caption file."""
        path, _ = QFileDialog.getOpenFileName(self, tr("Import audio"), "", tr(project_io.AUDIO_FILTER))
        if not path:
            return
        choice = self._ask_audio_import(path)
        if choice is None:
            return
        if choice.get("kind") == recording_import.RECORDING:
            self.import_recording(path, choice.get("transcript", recording_import.WHISPER),
                                  choice.get("caption_path") or None, bool(choice.get("refine")))
            return
        at_s = self._ask_bed_placement(self.transport.position())
        if at_s is None:
            return
        self.import_music_bed(path, at_s)

    def _ask_audio_import(self, path: str):
        """Import Audio's first page: its `choice()` dict, or None on
        Cancel. Its own method so tests answer it without a modal."""
        return recording_import.ImportAudioDialog.ask(os.path.basename(path), self)

    # --- import a recording (phase 5 P3) ---------------------------------------

    def can_clone(self, character) -> bool:
        """True when `character`'s engine can clone a voice
        (`capabilities.supports_voice_cloning`), read from the registered
        adapter class, so no backend is built for the check. Only such a
        character can voice an imported recording (grill Q24/Q25)."""
        engine_id = (character.backend_id if character is not None else None) or self._primary_engine_id
        capabilities = engine_registry.get_capabilities(engine_id)
        return bool(getattr(capabilities, "supports_voice_cloning", False))

    def _unknown_speaker_character(self, index: int, document=None):
        """"Unknown speaker": a local character with no voice, on the first
        engine that clones voices, for a recording whose speaker has no
        clone yet. It can't generate until it gets a reference. The name is
        unique in `document` (default: the focus project's)."""
        document = document if document is not None else self.document
        names = {c.name for c in document.characters}
        name, n = recording_import.UNKNOWN_SPEAKER_NAME, 2
        while name in names:
            name = f"{recording_import.UNKNOWN_SPEAKER_NAME} {n}"
            n += 1
        engine_id = next((e for e in engine_registry.list_engines()
                          if getattr(engine_registry.get_capabilities(e), "supports_voice_cloning", False)),
                         self._primary_engine_id)
        color = DEFAULT_HIGHLIGHT_PALETTE[(len(document.characters) + index) % len(DEFAULT_HIGHLIGHT_PALETTE)]
        return Character.from_preset_dict(name, {}, highlight_color=color, backend_id=engine_id)

    def import_recording(self, path: str, transcript: str = recording_import.WHISPER,
                         caption_path: str | None = None, refine: bool = False) -> bool:
        """Import a recording to edit as text (phase 5 P3): the file is
        copied into the focus project (`project.import_audio_file`) and
        transcribed, by Whisper on a worker thread behind `is_busy`, or
        read from a caption file (`transcript == "captions"`, no Whisper
        unless `refine`, which re-times each cue's words on its slice). A
        caption file naming speakers goes through the speaker mapping. The
        review dialog follows, then one `ImportRecordingCommand`. Returns
        False when nothing was started."""
        revision.bump_files()  # a file is about to be copied into the project
        import soundfile as sf

        from kokoro_gui.daw import imported
        from kokoro_gui.qt import asr_prompt

        # A recording imports beside a generate: its own thread, its own clips.
        if self.is_io_busy() or self._recording_thread is not None:
            self.set_status(tr("Wait for the current job to finish before importing a recording."), "warning")
            return False
        if not self.project_dir:
            QMessageBox.warning(self, tr("Import failed"), tr("This project has no folder to copy the recording into."))
            return False
        try:
            sf.info(path)
        except Exception as e:
            QMessageBox.critical(self, tr("Import failed"), tr("Can't read {file} as audio: {error}",
                                                               file=os.path.basename(path), error=e))
            return False
        cues = None
        if transcript == recording_import.CAPTIONS:
            try:
                cues = subtitles.parse(caption_path or "")
            except (OSError, subtitles.SubtitleError) as e:
                QMessageBox.critical(self, tr("Import failed"), tr("Couldn't read the caption file: {error}", error=e))
                return False
            if not cues:
                QMessageBox.warning(self, tr("Empty"), tr("No cues found in that caption file."))
                return False
        try:
            stored = project_io.import_audio_file(path, self.project_dir)
        except (OSError, project_io.ProjectError) as e:
            QMessageBox.critical(self, tr("Import failed"), str(e))
            return False
        source, entry = imported.source_entry(stored)
        job = recording_import.RecordingJob(path=stored, name=os.path.basename(path), source=source, entry=entry,
                                            project=self.focus, document=self.document,
                                            project_dir=self.project_dir, transcript=transcript,
                                            refine=bool(refine))

        if cues is not None:
            rows = speaker_rows(cues)
            character_ids = None
            if rows:
                answer = self._ask_speaker_mapping(rows, list(self.document.characters))
                if answer is None:
                    return False
                mapping = {row: NARRATOR for row in rows}
                mapping.update({k: v for k, v in answer.items() if k in mapping})
                character_ids, job.new_characters = resolve_mapping(mapping, self.document.characters,
                                                                    self._new_speaker_character)
                job.mapped = True
            job.rows = recording_import.rows_from_cues(cues, source, character_ids)
            if not refine:
                self._review_recording(job)
                return True

        choice, downloading = asr_prompt.confirm_whisper_download(self)
        if choice != asr_prompt.PROCEED:
            return False

        def _work():
            from kokoro_gui.engine import asr

            error = None
            try:
                if job.transcript == recording_import.CAPTIONS:
                    for done, row in enumerate(job.rows, start=1):
                        self._recordingProgress.emit(done, len(job.rows))
                        recording_import.refine_row(row, job.path, job.source,
                                                    lambda wav: asr.transcribe_wav_words(wav, "whisper"))
                else:
                    self._recordingProgress.emit(0, 1)
                    job.rows = recording_import.rows_from_asr_words(asr.transcribe_wav_words(job.path, "whisper"),
                                                                    job.source)
            except Exception as e:  # noqa: BLE001 - reported on the GUI thread
                error = str(e) or type(e).__name__
            self._recordingTranscribed.emit((job, error))

        self.begin_side_job()
        self.set_status(tr("Downloading Whisper model...") if downloading
                        else tr("Transcribing {name} with Whisper...", name=job.name), "busy")
        self._recording_thread = threading.Thread(target=_work, name="import-recording", daemon=True)
        self._recording_thread.start()
        return True

    def wait_for_recording_import(self, timeout_s: float = 30.0) -> None:
        """Test hook: blocks until the transcription thread finishes and
        its result has been handled."""
        thread = self._recording_thread
        if thread is not None:
            thread.join(timeout_s)
        QApplication.processEvents()

    def _on_recording_progress(self, done: int, total: int) -> None:
        if total > 1:
            self.transport_dock.set_progress(100.0 * done / total, tr("Refining word timing {done}/{total}", done=done,
                                                                      total=total))

    def _on_recording_transcribed(self, payload) -> None:
        job, error = payload
        self._recording_thread = None
        self.end_side_job()
        if error:
            self.set_status(tr("Transcription failed: {error}", error=error), "error")
            QMessageBox.critical(self, tr("Import failed"), tr("Transcription failed: {error}", error=error))
            return
        if not job.rows:
            self.set_status(tr("Whisper heard no words in {name}.", name=job.name), "warning")
            return
        self._review_recording(job)

    def _recording_target(self, job):
        """The open project `job` started in, or None when it is closed or
        holds another document or dir now (New, Open, a child closed)."""
        project = job.project
        if project is None or not any(p is project for p in self.open_projects()):
            return None
        if project.document is not job.document or project.project_dir != job.project_dir:
            return None
        return project

    def _ask_recording_review(self, dialog) -> bool:
        """Runs the review dialog; True on Import. Its own method so tests
        answer it without a modal."""
        return dialog.exec() == dialog.DialogCode.Accepted

    def _review_recording(self, job) -> list:
        """The review dialog, then the commit: the rows as clips at the end
        of the transcript of the project the import started in (not
        whichever has focus now), one undo step. A result for a project
        that is no longer open is dropped with a status message. Returns
        the new clips' ids ([] when cancelled or dropped)."""
        project = self._recording_target(job)
        if project is None:
            self.set_status(tr("Dropped the transcript of {name}: its project is no longer open.", name=job.name),
                            "warning")
            return []
        document = project.document
        characters = None
        if not job.mapped:
            characters = [(c.id, c.name) for c in document.characters if self.can_clone(c)]
        dialog = recording_import.RecordingReviewDialog(job.rows, job.source, job.path, characters, parent=self)
        if not self._ask_recording_review(dialog):
            self.set_status(tr("Recording import cancelled."))
            return []
        rows = dialog.rows()
        if not rows:
            return []
        new_characters = list(job.new_characters)
        if not job.mapped:
            character_id = dialog.character_choice()
            if character_id == recording_import.UNKNOWN_SPEAKER or document.get_character(character_id) is None:
                character = self._unknown_speaker_character(len(new_characters), document)
                new_characters.append(character)
                character_id = character.id
            for row in rows:
                row["character_id"] = character_id
        command = ImportRecordingCommand(rows, {job.source: job.entry}, new_characters)
        document.undo_stack.push(command)
        if self.editor is not None and project is self.focus:
            self.editor.load_text(document.text)
        self.on_characters_changed()
        self.set_status(tr("Imported {name}: {count} clip(s) to edit as text.", name=job.name,
                           count=len(command.clip_ids)), "success")
        return command.clip_ids

    def _ask_bed_placement(self, playhead_s: float):
        """Where a new bed starts: 0.0, or the playhead when it isn't at
        the start and the user picks it. None on Cancel. Its own method so
        tests answer it without a modal."""
        if playhead_s <= 0.0:
            return 0.0
        box = QMessageBox(self)
        box.setWindowTitle(tr("Import audio"))
        box.setText(tr("Where should the audio start?"))
        start = box.addButton(tr("At the start"), QMessageBox.ButtonRole.AcceptRole)
        playhead = box.addButton(tr("At the playhead ({playhead_s:.1f}s)", playhead_s=playhead_s),
                                 QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(start)
        box.exec()
        clicked = box.clickedButton()
        if clicked is start:
            return 0.0
        if clicked is playhead:
            return float(playhead_s)
        return None

    def import_music_bed(self, path: str, at_s: float = 0.0):
        """A music bed (phase 5 P2, grill Q30): the file is copied into the
        focus project's `audio/imported/` (`project.import_audio_file`) and
        becomes an imported clip on the "Music" track, pinned at `at_s`,
        with its file name as a read-only line at the end of the
        transcript (`kokoro_gui.daw.undo.ImportBedCommand`). One undo step.
        Returns the new clip's id, or None when the file can't be read or
        copied."""
        revision.bump_files()  # a file is about to be copied into the project
        try:
            import soundfile as sf

            sf.info(path)
        except Exception as e:
            QMessageBox.critical(self, tr("Import failed"), tr("Can't read {file} as audio: {error}",
                                                               file=os.path.basename(path), error=e))
            return None
        try:
            stored = project_io.import_audio_file(path, self.project_dir)
        except (OSError, project_io.ProjectError) as e:
            QMessageBox.critical(self, tr("Import failed"), str(e))
            return None
        title = os.path.splitext(os.path.basename(path))[0].strip() or "Audio"
        command = ImportBedCommand(stored, title, at_s)
        self.document.undo_stack.push(command)
        if self.editor is not None:
            self.editor.load_text(self.document.text)
            self.editor.rehighlight()
        self.schedule_save()
        self.refresh_timeline()
        self.set_status(tr("Imported {file} as a music bed.", file=os.path.basename(path)))
        return command.clip_id

    def import_source_track_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("Import source track"), filter=tr(project_io.AUDIO_FILTER))
        if path:
            self.import_source_track(path)

    def import_source_track(self, path: str) -> bool:
        """File > Import Source Track (phase 5 D5): the original dialogue,
        copied into the focus project's dir (`project.import_audio_file`)
        and named project-relative in `Document.settings["source_track"]`,
        one undo step. A second import replaces the first and keeps its
        offset. The transport's Original and Both modes play it under each
        clip that has a reference range; export is still the dub alone.
        Returns False when nothing was imported."""
        import soundfile as sf

        project_dir = self.project_dir
        if not project_dir:
            QMessageBox.warning(self, tr("Import failed"), tr("This project has no folder to copy the track into."))
            return False
        try:
            sf.info(path)
        except Exception as e:
            QMessageBox.critical(self, tr("Import failed"), tr("Couldn't read {file} as audio: {error}",
                                                               file=os.path.basename(path), error=e))
            return False
        try:
            copied = project_io.import_audio_file(path, project_dir)
        except (OSError, project_io.ProjectError) as e:
            QMessageBox.critical(self, tr("Import failed"), tr("Import failed: {error}", error=e))
            return False
        previous = source_track_settings(self.document.settings)
        value = {"path": project_io.source_track_relpath(copied, project_dir),
                 "offset_s": previous["offset_s"] if previous else 0.0}
        if self.document.settings.get(SOURCE_TRACK_KEY) != value:
            self.document.undo_stack.push(SetFieldCommand("document", None, "settings", value,
                                                          key=SOURCE_TRACK_KEY))
        if self.settings_dock is not None:
            self.settings_dock.refresh_scope_fields()
        self.schedule_save()
        self.refresh_timeline()
        self.set_status(tr("Source track: {file}.", file=os.path.basename(path)))
        return True

    def export_dialog(self) -> None:
        dialog = ExportDialog(self)
        if dialog.exec() != ExportDialog.DialogCode.Accepted:
            return
        run_export(self, dialog.values(), parent=self, bundle=dialog.bundle_values(), range_s=dialog.range_s(),
                   range_label=dialog.range_label())

    def measure_loudness(self) -> None:
        run_measure_loudness(self, parent=self)

    def _on_loudness_measured(self, report, note: str) -> None:
        self.end_side_job()
        self.transport_dock.set_progress_value(100 if report is not None else 0)
        if report is None:
            self.set_status(note, "error")
            return
        self.set_status(tr("Measured loudness."), "success")
        self._loudness_dialog = LoudnessDialog(report, note, parent=self)
        self._loudness_dialog.show()

    def _on_export_progress(self, percent: float, detail: str) -> None:
        self.transport_dock.set_progress(percent, detail)

    def _on_export_wrote(self, path: str) -> None:
        self._last_export_path = path
        self._sync_show_in_folder_actions()

    def _on_export_files(self, result, context: dict) -> None:
        """Logs every mixdown of a finished export (one per file of a split)."""
        for exported in result.files:
            exports_log.record(
                self.exports_log_file, exported.path, project_title=context.get("title", ""),
                project_path=context.get("path", ""), duration_s=exported.duration_s,
                fmt=os.path.splitext(exported.path)[1].lstrip("."), extras=exported.extras)
        if self.output_dock is not None:
            self.output_dock.refresh()

    def _log_whole_document_output(self, path: str) -> None:
        """The legacy whole-document path reports its combined file only in a status line."""
        extras = [p for p in (os.path.splitext(path)[0] + ".srt",) if os.path.isfile(p)]
        try:
            import soundfile as sf
            duration = float(sf.info(path).duration)
        except Exception:  # noqa: BLE001 - a format libsndfile can't read: log it without a length
            duration = 0.0
        exports_log.record(
            self.exports_log_file, path, project_title=project_io.display_title(self.root.project_settings,
                                                                                 self.project_path),
            project_path=self.project_path or "", duration_s=duration,
            fmt=os.path.splitext(path)[1].lstrip("."), extras=extras)
        if self.output_dock is not None:
            self.output_dock.refresh()

    def _on_export_report(self, result, preset_label: str) -> None:
        self._export_report_dialog = ExportReportDialog(result, preset_label, parent=self)
        self._export_report_dialog.show()

    def _on_export_finished(self, success: bool, message: str) -> None:
        self.end_side_job()
        self.transport_dock.set_progress_value(100 if success else 0)
        self.set_status(message, "success" if success else "error")
        self._notify_if_long_job()

    def project_sample_rate(self) -> int:
        """The mix rate for transport and export: the highest output rate
        among the engines the open projects' characters use (44.1k with an
        Audio8 character, 24k otherwise). Clips rendered at another rate
        are resampled once on load."""
        engine_ids = set()
        for project in self.open_projects():
            engine_ids.update(self._document_engine_ids(project.document))
        rates = [self._backends[eid].sample_rate
                 for eid in engine_ids if eid in self._backends]
        return max(rates, default=24000)

    # --- Edit menu ------------------------------------------------------------

    def add_character(self, name: str = "") -> Character:
        """A new local character in the open document (WF6), or the one that
        already has this name. "" takes the next free "Character n". No
        track until the transcript uses it (grill PR4)."""
        document = self.document
        name = " ".join((name or "").split())
        existing = document.get_character_by_name(name) if name else None
        if existing is not None:
            return existing
        names = {c.name for c in document.characters}
        base = name or "Character"
        name, n = base, 2
        while name in names:
            name, n = f"{base} {n}", n + 1
        color = DEFAULT_HIGHLIGHT_PALETTE[len(document.characters) % len(DEFAULT_HIGHLIGHT_PALETTE)]
        character = self.make_character(name, color)
        document.characters.append(character)
        self.commit_character_edit(character, write_through=False)
        return character

    def ask_new_character(self):
        """The name prompt behind the transcript's "New..." entries. None
        when it was cancelled or left blank."""
        name, ok = QInputDialog.getText(self, tr("New character"), tr("Name:"))
        return self.add_character(name) if ok and name.strip() else None

    def reload_selection_docks(self) -> None:
        """Voice & Clip and Audio FX read the selected clip again, after its
        settings changed somewhere else."""
        if self.settings_dock is not None:
            self.settings_dock._build_for_selection()
        if self.fx_dock is not None:
            self.fx_dock.refresh_for_selection()

    def open_characters_dialog(self, character_id: str | None = None) -> None:
        """Edit > Characters: a window of its own beside this one, on
        `character_id`, else on the character the selection points at. The
        transcript stays usable, and a second call brings the open window
        forward."""
        dialog = self._characters_dialog
        if dialog is None:
            dialog = self._characters_dialog = CharactersDialog(self)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            dialog.finished.connect(self._on_characters_dialog_closed)
        active = self.active_character()
        dialog.select_character(character_id or (active.id if active is not None else None))
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        dialog.list.setFocus()

    def open_models_window(self, engine_id: str | None = None) -> None:
        """Options > Models, on `engine_id`, else on the model in use. One
        window beside this one, like Edit > Characters."""
        window = self._models_window
        if window is None:
            window = self._models_window = ModelsWindow(self)
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            window.finished.connect(self._on_models_window_closed)
        window.select_model(engine_id or self.backend.id)
        window.show()
        window.raise_()
        window.activateWindow()
        window.list.setFocus()

    def _on_models_window_closed(self, _result: int = 0) -> None:
        self._models_window = None

    def set_model_state(self, engine_id: str, state: str) -> None:
        """Favorite, more or hidden (`core/model_prefs.py`). The pickers read
        it when they open."""
        for key, value in model_prefs.with_state(self.settings, engine_id, state).items():
            self._set_setting(key, value)
        if self._models_window is not None:
            self._models_window.sync()

    def _on_characters_dialog_closed(self, _result: int = 0) -> None:
        self._characters_dialog = None

    def on_characters_changed(self) -> None:
        if self.editor is not None:
            self.editor.rehighlight()
        if self.transcript_dock is not None:
            self.transcript_dock.refresh_character_choices()
        self.refresh_timeline()
        self.schedule_save()

    # --- engine callbacks (queued automatically across threads - see signals.py) -

    def on_engine_status(self, msg: str, is_error: bool) -> None:
        if not is_error and msg.startswith(WHOLE_DOCUMENT_SAVED) and os.path.isfile(msg[len(WHOLE_DOCUMENT_SAVED):]):
            self._log_whole_document_output(msg[len(WHOLE_DOCUMENT_SAVED):])
            msg = tr("Done! Saved: {path}", path=msg[len(WHOLE_DOCUMENT_SAVED):])
        self.set_status(msg, "error" if is_error else "info")
        if is_error and "pip install" in msg:
            QMessageBox.critical(self, tr("Missing Dependencies"), msg)

    def on_engine_progress(self, percent: float, elapsed: float, eta: str, detail: str) -> None:
        self.transport_dock.set_progress(percent, detail, elapsed=elapsed, eta=eta)

    def on_engine_finish(self) -> None:
        self._converting = False
        self.set_ui_state(False)
        self.trim_segment_cache_async()
        self._rebuild_transport_schedule()
        self._notify_if_long_job()

    def set_ui_state(self, is_running: bool) -> None:
        if not is_running and self.queue_active:
            # A step inside a queue run (a project IO, a batch) ended; the
            # queue holds the busy state until it goes idle.
            self._sync_generate_button()
            return
        self._generating = is_running
        self._arm_generate_keys(is_running)
        if not is_running and self._close_after_cancel:
            # The cancelled generate is done: finish closing once its
            # handler has applied the clips that did finish.
            QTimer.singleShot(0, self.close)
        elif not is_running and not self.queue_paused and self.generation_queue.next_queued() is not None:
            # Queued work waited for this job: the next item, once its
            # handler is done.
            QTimer.singleShot(0, self.pump_queue)
        # An export or a project IO that started beside a generate keeps the
        # window busy after it.
        self.transport_dock.set_busy(is_running or bool(self._side_jobs) or self._io_thread is not None
                                     or bool(self._io_waiting))
        self._sync_generate_button()
        if self.transcript_dock is not None:
            self.transcript_dock.find_bar.on_busy_changed()
        self.settings_dock.set_generating(is_running)
        if not is_running:
            cancelled = any(b.was_cancelled() for b in self._backends.values())
            self.transport_dock.set_progress_value(0 if cancelled else 100)

    # --- preview -----------------------------------

    def preview_conversion(self) -> None:
        """Speaks the editor's selection (else the whole transcript, else a
        sample line) with the active character."""
        self.preview_text(preview_target.preview_text(self.editor))

    def preview_text(self, text: str, character=None, lexicon=None) -> bool:
        """Speaks `text` (up to two segments) as `character` on its own
        engine, the active character when None, with the project's model
        settings and FX. `lexicon` replaces the saved rules for this one
        preview (the Find Words to Check dialog tries a rule before it is
        added); None uses `settings["lexicon"]`. Plays when it finishes
        (`previewFinished`). Returns False when nothing started (a missing
        engine, one still loading), True once the preview is running."""
        if character is None:
            character = self.active_character()
        backend = self.backend_for_character(character)
        if isinstance(backend, MissingBackend):
            self.set_status(tr("{message}: nothing to preview with.", message=backend.message), "warning")
            return False
        if not backend.is_ready():
            QMessageBox.information(self, tr("Wait"), tr("Engine is initializing... please wait 2 seconds and try "
                                                         "again."))
            return False

        state, extra_config = self._preview_request(backend, character, lexicon)
        self._remove_preview_file()
        fd, tmp_path = tempfile.mkstemp(suffix=".wav", prefix="kokorogui-preview-")
        os.close(fd)
        self._preview_path = tmp_path
        self.set_status(tr("Generating preview..."), "busy")

        def _done(future):
            try:
                success = future.result()
                payload = tmp_path if success else tr("Preview failed.")
            except Exception as e:
                success = False
                payload = tr("Preview error: {error}", error=e)
            self.previewFinished.emit(success, payload)

        future = backend.preview(text, state["voice"], state["speed"], tmp_path,
                                 extra_config, lang_code=state["lang_code"])
        future.add_done_callback(_done)
        return True

    def _preview_request(self, backend, character, lexicon=None) -> tuple:
        """`(state, extra_config)` for `backend.preview`: `character` as it
        would speak on `backend`, with its FX."""
        # The character's voice on its own engine (the selected clip's
        # character, else the first), over the project defaults.
        state = dict(self.settings_dock.get_state())
        engine = self.engine_settings(backend.id)
        state["lang_code"], state["voice"] = engine.get("lang_code"), engine.get("voice")
        if character is not None:
            for key in ("voice", "speed", "lang_code"):
                if character.preset_data.get(key) not in (None, ""):
                    state[key] = character.preset_data[key]
        extra_config = {
            "volume": state["volume"],
            "pitch": state["pitch"],
            "normalize": state["normalize"],
            "trim_silence": state["trim_silence"],
            "lexicon": self.settings.get("lexicon", []) if lexicon is None else lexicon,
        }
        if character is not None:
            extra_config.update({key: character.preset_data[key] for key in ("volume", "pitch")
                                 if character.preset_data.get(key) is not None})
        # Preview uses the same model settings and bundled reference as clips.
        for key, default in self._model_fields(backend):
            extra_config[key] = engine.get(key, default)
        extra_config["project_dir"] = self.project_dir
        fx = fx_resolve.resolve_fx(self, character=character)
        if fx.apply_fx:
            extra_config.update(fx.values)
        return state, extra_config

    def render_sample(self, text: str, character, output_path: str, voice: str, project_dir: str):
        """`text` as `character` with `voice`, read from `project_dir`, into
        `output_path`; the preview's Future (Options > Models' compare, which
        plays it itself). Nothing in the project or the cache changes."""
        backend = self.backend_for_character(character)
        state, extra_config = self._preview_request(backend, character)
        extra_config["project_dir"] = project_dir
        impulse = resolve_ir(extra_config.get("convolution_ir"), self.project_dir)
        if impulse:  # the project's own, which `project_dir` doesn't have
            folder = os.path.join(project_dir, "fx", "ir")
            os.makedirs(folder, exist_ok=True)
            shutil.copyfile(impulse, os.path.join(folder, os.path.basename(impulse)))
        return backend.preview(text, voice, state["speed"], output_path, extra_config, lang_code=state["lang_code"])

    # --- spelling ----------------------------------------------------------

    def character_lang_code(self, character) -> str | None:
        """The language `character` speaks: its own `lang_code`, else its
        engine's language setting."""
        code = (character.preset_data or {}).get("lang_code") if character is not None else None
        if code:
            return code
        return self.engine_settings(self.backend_for_character(character).id).get("lang_code")

    def spell_dictionary_for(self, character=None):
        """The spelling dictionary for the language `character` speaks (the
        active character when None), with every open project's character
        names and the lexicon's plain finds counted as known words. None
        when `pyspellchecker` is missing or the language has no word list.
        One dictionary is kept per language and extra-word set."""
        if character is None:
            character = self.active_character()
        language = spell.language_for(self.character_lang_code(character))
        if language is None:
            return None
        extra = set()
        for project in self.open_projects():
            extra.update(c.name for c in project.document.characters)
        extra.update(rule["find"] for rule in normalize_rules(self.settings.get("lexicon")) if rule["mode"] != "regex")
        key = (language, frozenset(extra))
        cache = self._spell_cache
        if key not in cache:
            if len(cache) >= 6:
                cache.clear()
            cache[key] = spell.dictionary_for(language, extra)
        return cache[key]

    def spellcheck_dictionary(self, character=None):
        """What the transcript underlines `character`'s words with: its
        dictionary while Options > Spellcheck is on, else None."""
        if not self.settings.get("spellcheck", False):
            return None
        return self.spell_dictionary_for(character)

    def set_transcript_colors(self, on: bool) -> None:
        """Options > Character colors in the transcript."""
        self._set_setting("transcript_colors", bool(on))
        if self.editor is not None:
            self.editor.rehighlight()

    def set_spellcheck(self, on: bool) -> None:
        """Options > Spellcheck."""
        self.settings["spellcheck"] = bool(on)
        if self.spellcheck_action.isChecked() != bool(on):
            self.spellcheck_action.blockSignals(True)
            self.spellcheck_action.setChecked(bool(on))
            self.spellcheck_action.blockSignals(False)
        if self.editor is not None:
            self.editor.rehighlight()
        self.schedule_save()

    def _remove_preview_file(self) -> None:
        """Deletes the last preview's temp file. The next preview and
        `closeEvent` call it; `playback.play` returns before the sound
        ends, so nothing deletes the file right after playing it."""
        path, self._preview_path = self._preview_path, None
        if path:
            try:
                os.remove(path)
            except OSError:
                pass

    def _on_preview_finished(self, success: bool, payload: str) -> None:
        if success:
            self.set_status(tr("Playing preview..."), "success")
            playback.play(payload)
            self._preview_status_timer.start(int(playback.duration_s(payload) * 1000))
        else:
            self.set_status(payload, "error")

    def _clear_preview_status(self) -> None:
        # Another status may have replaced ours since; leave that one.
        if self.transport_dock is not None and self.transport_dock.status_text() == tr("Playing preview..."):
            self.set_status(tr("Ready"))

    # --- start/cancel ------------------------------

    def on_generate_clicked(self) -> None:
        """The Transport dock's Generate button. A document with no clips
        yet falls back to whole-document `start_conversion()`; a document
        with clips dispatches the dirty-scoped batch path. A subproject
        whose text no clip speaks is auto-split first (grill PG35), since
        whole-document audio never lands in it."""
        level = self.level
        if level.parent_id is not None and has_unspoken_text(level.document):
            if self.generate_blocked():
                QMessageBox.warning(self, tr("Busy"), tr("Finish or cancel the current job before generating."))
                return
            if not self.speak_unspoken_text(level):
                self.set_status(self.take_split_notes(), "warning")
                return
        if not level.document.clips:
            if self.is_generating():
                # The whole-document path doesn't queue.
                self.set_status(tr("A generate is running. Generate the whole text once it finishes."), "warning")
                return
            self.start_conversion()
            return

        dirty = level.document.dirty_clips()
        if not dirty:
            QMessageBox.information(self, tr("Up to date"), tr("All clips are already generated."))
            return

        # Once a document has any clips, Generate always queues the
        # dirty-scoped batches - even with JIT enabled (JIT has no
        # per-clip output shape; it stays reachable via the no-clips
        # fallback above). Stale subprojects queue behind them (phase 4).
        if any(not clip.is_nested for clip in dirty):
            self.timeline_dock.generate_dirty_clips_requested(level)
        self.generate_stale_subprojects(level)
        if not self.queue_active:
            # Nothing started, so no run will report the auto-split.
            self.take_split_notes()

    def selected_clip_ids(self, project=None) -> set:
        """The ids of the clips the user has selected in `project` (the
        level on show by default): the clips the transcript's selected text
        overlaps, else the clip selected on the timeline, else none. Several
        clips selected (Ctrl/Shift+click, a rubber band) win over the text
        selection. The one place that answers "what's selected" for Generate."""
        project = project or self.level
        document = project.document
        several = [cid for cid in self.selection.selected_clip_ids if document.get_clip(cid) is not None]
        if len(several) > 1:
            return set(several)
        editor = self.editor
        if editor is not None and project is self.focus:
            cursor = editor.textCursor()
            if cursor.hasSelection():
                start, end = cursor.selectionStart(), cursor.selectionEnd()
                return {run.clip_id for run, _s, _e in document.index().runs_in(start, end)
                        if run.clip_id is not None}
        clip_id = self.selection.selected_clip_id
        if clip_id is not None and document.get_clip(clip_id) is not None:
            return {clip_id}
        return set()

    def stale_selected_clips(self, project=None) -> list:
        """The stale clips in `selected_clip_ids` that generate as speech
        (a stale subproject generates through its own document)."""
        project = project or self.level
        ids = self.selected_clip_ids(project)
        return [clip for clip in project.document.dirty_clips() if clip.id in ids and not clip.is_nested]

    def generate_selection(self) -> None:
        """Generate menu > "Generate stale clips in selection"."""
        project = self.level
        stale = self.stale_selected_clips(project)
        if not stale:
            self.set_status(tr("Nothing stale in the selection"), "warning")
            return
        self.timeline_dock.generate_dirty_clips_requested(project, clip_ids={clip.id for clip in stale})

    def generate_clip(self, clip_id: str) -> None:
        """UI3: the gutter's per-clip play button and the timeline's
        context menu both land here. On a clip that is already clean the
        request means "regenerate": the engine bumps the clip's take and
        writes fresh audio under a new key instead of serving the cached
        file (grill TB8). A nested clip generates its subproject's stale
        clips and renders its mixdown."""
        project = self.project_of_clip_id(clip_id)
        nested = project.document.get_clip(clip_id) if project is not None else None
        if nested is not None and nested.is_nested:
            self.generate_subproject(nested)
            return
        clip = self.document.get_clip(clip_id)
        regenerate = clip is not None and clip not in self.document.dirty_clips()
        self.timeline_dock.on_generate_clip_requested(clip_id, regenerate=regenerate)

    def on_project_generated(self, project) -> None:
        """A generate finished and its results are in `project`'s document.
        A subproject's mixdown follows (phase 4); the root has none."""
        self._after_project_generated(project)

    def on_batch_generation_progress(self, completed: int, total: int, current_clip_label: str) -> None:
        if self.queue_active:
            self.on_queue_batch_progress(completed, total)
            return
        percent = int((completed / total) * 100) if total else 0
        if current_clip_label:
            detail = tr("Generated {completed}/{total} clips", completed=completed, total=total)
        else:
            detail = tr("Generating {total} clip(s)...", total=total)
        self.transport_dock.set_progress(percent, detail)

    def on_batch_generation_finished(self, succeeded: int, failed: int, failed_clip_ids: list) -> None:
        """One queue item landed: the transport hears its clips now. The
        status line is the queue's (`_queue_go_idle`)."""
        self._rebuild_transport_schedule()

    def _notify_if_long_job(self) -> None:
        """A job that ran longer than `NOTIFY_AFTER_S` flashes the taskbar
        entry, and beeps unless Options turns the sound off, when it ends
        with another window in front."""
        started = self.transport_dock.busy_since
        if started is None or self._close_after_cancel or self.isActiveWindow():
            return
        if time.monotonic() - started < NOTIFY_AFTER_S:
            return
        QApplication.alert(self)
        if self.settings.get("notify_sound", True):
            QApplication.beep()

    def auto_split_and_generate(self) -> None:
        """Generate menu > "Auto-split then generate": turns every
        `[Speaker:FX]:`-tagged span (and, with "Split by paragraph" on,
        each span's paragraphs) into clips, then batch-generates them. A
        tag's FX name becomes the clip's `overrides["fx_preset"]` when that
        preset exists (grill TE12). Clips whose text hasn't changed since they
        were made stay as they are (grill PG36). While a generate runs the new clips join
        its queue."""
        if self.generate_blocked():
            QMessageBox.warning(self, tr("Busy"), tr("Finish or cancel the current job before auto-splitting."))
            return

        triples, unmatched = plan_auto_split_clips(
            self.document, split_by_paragraph=self.settings.get("auto_split_by_paragraph", False)
        )

        if unmatched:
            names = ", ".join(sorted(set(unmatched)))
            QMessageBox.warning(
                self, tr("Unmatched speaker names"),
                tr("No character found for: {names}. Those blocks were skipped.", names=names),
            )

        if not triples and all(clip.has_placeholder for clip in self.document.clips):
            QMessageBox.information(self, tr("Nothing to split"), tr("No taggable text found to auto-split."))
            return

        option_warnings = plan_tag_option_warnings(self.document)
        commands, missing_fx = auto_split_commands(self.document, triples,
                                                   set(list_fx_preset_names(self.project_dir)))
        if missing_fx:
            QMessageBox.warning(
                self, tr("Unknown FX"),
                tr("No FX found for: {names}. Those clips use their character's FX.", names=', '.join(missing_fx)),
            )
        for command in commands:
            self.document.undo_stack.push(command)

        self.editor.rehighlight()
        self.schedule_save()
        self.refresh_timeline()
        if option_warnings:
            self.set_status(" ".join(option_warnings), "warning")
        elif not self.document.dirty_clips():
            self.set_status(tr("All clips are already generated."))

        self.timeline_dock.generate_dirty_clips_requested()

    def start_conversion(self) -> None:
        text_data = self.editor.toPlainText().strip()
        if not text_data:
            QMessageBox.warning(self, tr("Empty"), tr("No text to process."))
            return

        if isinstance(self.backend, MissingBackend):
            self.set_status(tr("{message}: can't generate.", message=self.backend.message), "warning")
            return
        if not self.backend.is_ready():
            QMessageBox.information(self, tr("Wait"), tr("Engine is initializing... please wait 2 seconds and try "
                                                         "again."))
            return

        config = self._assemble_config()
        # The whole-document and JIT paths resolve a bundled voice from this
        # project's dir first, like a clip does.
        config["project_dir"] = self.project_dir

        self._converting = True
        self.set_ui_state(True)
        self.transport_dock.set_progress(0, "")

        self.backend.convert_document(text_data, config, jit=self.jit_enabled)

    def cancel_conversion(self) -> None:
        self._text_read_stop.set()
        self._proof_cancel.set()
        for backend in self._backends.values():
            backend.cancel()
        self.cancel_queue()
        self.set_status(tr("Cancelling... waiting for workers..."), "warning")

    # --- keyboard map slots (keymap.KEYS) ---------------------------------

    def toggle_playback(self) -> None:
        self.transport.toggle()

    def pause_key(self) -> None:
        self.transport.pause()

    def jump_back_key(self) -> None:
        """J: jumps back `keymap.JUMP_BACK_S` and keeps the transport's
        state (it has no backward playback). L and the speed keys are
        `ListenThroughMixin`'s."""
        self.transport.seek(max(0.0, self.transport.position() - keymap.JUMP_BACK_S))

    def go_to_start(self) -> None:
        self.transport.stop()

    def go_to_end(self) -> None:
        self.transport.seek(self.transport.duration())

    def _clip_start_times(self) -> list:
        return sorted({placed.start_s for placed in self.current_arrangement().placed})

    def _marker_times(self) -> list:
        return [marker["seconds"] for marker in marker_ops.list_markers(self.level.document.settings)]

    def go_to_previous_clip(self) -> None:
        """Seeks to the start of the clip before the playhead; from the first
        clip it goes to 0."""
        now = self.transport.position()
        target = keymap.previous_time(self._clip_start_times(), now)
        if target is None and now > keymap.JUMP_EPSILON_S:
            target = 0.0
        if target is not None:
            self.transport.seek(target)

    def go_to_next_clip(self) -> None:
        target = keymap.next_time(self._clip_start_times(), self.transport.position())
        if target is not None:
            self.transport.seek(target)

    def go_to_previous_marker(self) -> None:
        target = keymap.previous_time(self._marker_times(), self.transport.position())
        if target is None:
            self.set_status(tr("No marker before the playhead."), "warning")
        else:
            self.transport.seek(target)

    def go_to_next_marker(self) -> None:
        target = keymap.next_time(self._marker_times(), self.transport.position())
        if target is None:
            self.set_status(tr("No marker after the playhead."), "warning")
        else:
            self.transport.seek(target)

    def zoom_timeline_to_fit(self) -> None:
        self.timeline_dock.timeline_view.zoom_to_fit()

    def toggle_snap_to_grid(self) -> None:
        button = self.timeline_dock.snap_button
        button.toggle()
        self.set_status(tr("Snap to grid on.") if button.isChecked() else tr("Snap to grid off."))

    def delete_selected_bed(self) -> bool:
        """Delete on the timeline: removes the selected music bed (its
        transcript line goes with it, one undo step). Any other clip stays,
        since deleting it would delete its text."""
        selected = self.selection.selected_clip_id
        clip = self.level.document.get_clip(selected) if selected else None
        if clip is None or not clip.is_bed:
            self.set_status(tr("Select a music bed to delete it."), "warning")
            return False
        self.timeline_dock.on_bed_action_requested(clip.id, "remove")
        return True

    def generate_stale_key(self) -> None:
        """Ctrl+G: the Generate button's action. While a generate runs it
        queues; another job refuses it."""
        if self.generate_blocked():
            return
        self.on_generate_clicked()

    def find_in_transcript(self) -> None:
        """Edit > Find (Ctrl+F): the find bar under the transcript."""
        self.transcript_dock.show_find(replace=False)

    def replace_in_transcript(self) -> None:
        """Edit > Find and Replace (Ctrl+H): the find bar with its replace row."""
        self.transcript_dock.show_find(replace=True)

    def find_next_match(self) -> None:
        """Edit > Find Next (F3); opens the bar when it is closed."""
        self.transcript_dock.find_step(forward=True)

    def find_previous_match(self) -> None:
        """Edit > Find Previous (Shift+F3)."""
        self.transcript_dock.find_step(forward=False)

    def cancel_generate_key(self) -> None:
        """Esc: only armed while a generate runs (`_arm_generate_keys`)."""
        if self._generating:
            self.cancel_conversion()

    # --- transport / playhead (section 5) ----------------------------------

    def current_arrangement(self):
        if self._arrangement is None:
            self._arrangement = self.build_arrangement()
        return self._arrangement

    def _on_schedule_timer(self) -> None:
        """The debounced rebuild. While the pool is still making renders
        (`_prewarm_renders`, or a waveform's), it waits and asks again: the
        rebuild would render every clip the memo lacks on this thread, next
        to the workers rendering the same ones. The transport plays the old
        schedule meanwhile, for at most `SCHEDULE_PREWARM_WAIT_MS`."""
        if post.busy() and self._schedule_waited_ms < SCHEDULE_PREWARM_WAIT_MS:
            self._schedule_waited_ms += SCHEDULE_REBUILD_DEBOUNCE_MS
            self._schedule_timer.start()
            return
        self._schedule_waited_ms = 0
        self._rebuild_transport_schedule()

    def _rebuild_transport_schedule(self) -> None:
        """The transport's schedule from the arrangement and the mix plan
        (`daw/mixplan.py`): muted and soloed-out tracks are left out; the
        track's gain, pan and automation and the clip's fades ride each
        entry. A clip's fade-in goes on its first segment and its fade-out
        on its last. A segment with a `range` becomes a sliced entry; a
        music bed plays its trim range, once per loop pass
        (`beds.playable_segments`), and the joins between an imported
        recording's ranges crossfade (`imported.segment_plays`, which reads
        `playable_segments`). A clip on a ducked track carries `duck`, and
        speech carries `sidechain`, for the mixer's ducking."""
        with self.inputs_scope():
            self._rebuild_transport_schedule_in_scope()

    def _rebuild_transport_schedule_in_scope(self) -> None:
        level = self.level
        self._arrangement = self.build_arrangement(level)
        rate = self.project_sample_rate()
        mixes = clip_mixes(level.document, self._arrangement)
        schedule = []
        memo = {}
        for placed in self._arrangement.placed:
            mix = mixes.get(placed.clip.id)
            if placed.estimated or mix is None:
                continue
            # A clip whose start, segments, post config and mix didn't move
            # keeps its entries from the last rebuild.
            entry_key = self._schedule_entry_key(placed, mix, level)
            hit = self._schedule_memo.get((id(level), placed.clip.id))
            if entry_key is not None and hit is not None and hit[0] == entry_key:
                schedule.extend(hit[1])
                memo[(id(level), placed.clip.id)] = hit
                continue
            entries = []
            post_config = self.post_config_for_clip(placed.clip, level)
            if placed.clip.is_nested:
                # A subproject plays its mixdown (NP2).
                path = self.nested_audio_path(placed.clip, level)
                if path:
                    entries.append(ScheduledClip(
                        clip_id=placed.clip.id, start_s=placed.start_s, path=path, post_config=post_config,
                        gain=mix.gain, pan=mix.pan, automation=mix.automation,
                        fade_in_s=mix.fade_in_s, fade_out_s=mix.fade_out_s,
                        duck=mix.duck, sidechain=mix.sidechain,
                    ))
                schedule.extend(entries)
                continue
            # One ScheduledClip per segment so multi-segment clips play
            # back to back at their real (rendered) offsets. An imported
            # clip's ranges crossfade at each join (`segment_plays`).
            offset = placed.start_s
            for play in segment_plays(placed.clip, mix.fade_in_s, mix.fade_out_s):
                segment, range_s = play.segment, play.range_s
                entries.append(ScheduledClip(
                    clip_id=placed.clip.id, start_s=offset, path=segment.audio_path, post_config=post_config,
                    gain=mix.gain, pan=mix.pan, automation=mix.automation,
                    fade_in_s=play.fade_in_s, fade_out_s=play.fade_out_s,
                    slice=play.play_range_s, duck=mix.duck, sidechain=mix.sidechain,
                ))
                try:
                    offset += post.rendered_duration_s(segment.audio_path, post_config, rate,
                                                       hint=post.duration_hint(segment, post_config),
                                                       range_s=range_s)
                except Exception:
                    offset += segment.duration or 0.0
            schedule.extend(entries)
            if entry_key is not None:
                memo[(id(level), placed.clip.id)] = (entry_key, entries)
        self._schedule_memo = memo
        self.transport.load(schedule, sample_rate=self.project_sample_rate(),
                            total_duration_s=self._arrangement.total_duration_s,
                            alt_schedule=self._original_schedule(level, self._arrangement),
                            duck_db=duck_db_setting(level.document))
        self._apply_monitor_mode()
        if self._resume_playhead_s is not None:
            self.transport.seek(self._resume_playhead_s)
            self._resume_playhead_s = None
        if self.timeline_dock is not None:
            self.timeline_dock.timeline_view.set_arrangement(self._arrangement)
        self.transport_dock.set_position(self.transport.position(), self.transport.duration())

    def _schedule_entry_key(self, placed, mix, level):
        """What a clip's transport entries are built from, or None for a
        subproject or a music bed (few, and read from other files): its
        start, its post config's memo token and key, its segments and how
        many renders of each the memo holds, and its mix."""
        clip = placed.clip
        if clip.has_placeholder:
            return None
        token, _config, key = self._post_entry(clip, level)
        segments = tuple((s.audio_path, s.duration, s.onset_s, s.tail_s, tuple(s.range) if s.range else None,
                          post.render_count(s.audio_path)) for s in clip.segments)
        return (placed.start_s, token, key, segments, mix, self.project_sample_rate())

    def _original_schedule(self, level, arrangement) -> list:
        """The transport's alt schedule (phase 5 D5): the level's source
        track sliced per clip by its reference range
        (`kokoro_gui.daw.reference.reference_slices`), at unity, with no
        track controls or post: the original is a reference, not part of
        the mix. [] without a source track."""
        path = project_io.source_track_path(level.document, level.project_dir)
        if path is None:
            return []
        offset = source_track_settings(level.document.settings)["offset_s"]
        return [ScheduledClip(clip_id=clip_id, start_s=start_s, path=path, slice=slice_s)
                for clip_id, start_s, slice_s in reference_slices(arrangement, offset)]

    def _on_transport_position(self, seconds: float) -> None:
        self.transport_dock.set_position(seconds, self.transport.duration())
        if self.timeline_dock is not None:
            self.timeline_dock.timeline_view.set_playhead(seconds)
        arrangement = self.current_arrangement()
        playing = None
        word = None
        if self.transport.is_playing:
            hits = arrangement.at_time(seconds)
            # The line being read, not the music under it.
            hits = [h for h in hits if not h.clip.is_bed] or hits
            playing = hits[0].clip.id if hits else None
            if hits:
                word = self.word_at(hits[0], seconds)
        self.selection.set_playing_clip(playing)
        if self.editor is not None:
            # The transcript shows the focus; the transport plays the level.
            self.editor.set_playing_word(word if self.focus is self.level else None)

    def word_at(self, placed, seconds: float):
        """`(start, end)` document offsets of the word the playhead is on
        inside `placed`, or None. Segment by cumulative duration, word by
        time, then the word's offset in the clip's spoken text mapped back
        through the lexicon and the stripped markup
        (`lexicon.spoken(..., with_spans=True)`) to the transcript."""
        for segment, seg_start, scale in segment_timeline(placed):
            words = segment.words or []
            seg_end = seg_start + float(segment.duration or 0.0) * scale
            if not words or not (seg_start <= seconds < seg_end):
                continue
            local = (seconds - seg_start) / scale if scale else 0.0
            index = next((i for i, w in enumerate(words) if w[1] <= local < w[2]), None)
            if index is None:
                return None
            return self._word_offsets(placed.clip, segment, index)
        return None

    def _word_offsets(self, clip, segment, word_index: int):
        """Document offsets of word `word_index` of `segment`: the n-th
        whitespace word of the segment's text, found in the clip's spoken
        text from where the segment's text starts."""
        from kokoro_gui.engine.lexicon import original_span, spoken as spoken_with_spans

        document = self.level.document
        extent = document.clip_extent(clip.id)
        if extent is None:
            return None
        clip_text = document.clip_text(clip)
        spoken, spans = spoken_with_spans(clip_text, self.settings.get("lexicon", {}), with_spans=True)
        seg_words = (segment.text or "").split()
        if word_index >= len(seg_words):
            return None
        cursor = spoken.find(seg_words[0]) if seg_words else -1
        cursor = max(cursor, 0)
        for i, token in enumerate(seg_words):
            found = spoken.find(token, cursor)
            if found < 0:
                return None
            if i == word_index:
                start, end = original_span(spans, found, found + len(token))
                return extent[0] + start, extent[0] + max(end, start + 1)
            cursor = found + len(token)
        return None

    def seek_to_offset(self, offset: int) -> bool:
        """Ctrl+click in the transcript, a plain click with Options > Click
        moves timeline on, and its context menu: seek the transport to the
        word at document `offset`. Between words it is the word before. A
        clip with no word times has no exact place for a word, so the place
        is estimated from how far into the text it is. The end of a line
        counts as its last word. False when the offset isn't inside a placed
        clip, or when the transcript shows a subproject the transport isn't
        playing."""
        if self.focus is not self.level:
            return False
        document = self.document
        clip = document.clip_covering(offset)
        if clip is None and 0 < offset <= len(document.text) and document.text[offset - 1] != "\n":
            offset -= 1
            clip = document.clip_covering(offset)
        if clip is None:
            return False
        placed = self.current_arrangement().by_clip_id().get(clip.id)
        if placed is None:
            return False
        target, best = None, -1
        for segment, seg_start, scale in segment_timeline(placed):
            for index, word in enumerate(segment.words or []):
                span = self._word_offsets(clip, segment, index)
                if span is not None and best < span[0] <= offset:
                    target, best = seg_start + float(word[1]) * scale, span[0]
        if target is None:
            target = placed.start_s
            extent = document.clip_extent(clip.id)
            if extent is not None and not clip.has_placeholder and not any(s.words for s in clip.segments):
                target += placed.duration_s * (offset - extent[0]) / max(1, extent[1] - extent[0])
        self.transport.seek(target)
        return True

    # --- split and join clips (plan 10) ------------------------------------

    def _playhead_clip(self):
        """The clip under the playhead in the level the timeline shows: the
        selected one when several overlap, never a music bed or a
        subproject. None when the playhead is in a gap."""
        hits = [placed for placed in self.build_arrangement().at_time(self.transport.position())
                if not placed.clip.has_placeholder]
        selected = self.selection.selected_clip_id
        for placed in hits:
            if placed.clip.id == selected:
                return placed.clip
        return hits[0].clip if hits else None

    def split_offset_at(self, clip_id: str, seconds: float):
        """The document offset `split_clip_at` would cut `clip_id` at for
        timeline time `seconds`, or None (`daw/split_join.py`)."""
        document = self.level.document
        clip = document.get_clip(clip_id)
        extent = document.clip_extent(clip_id)
        placed = self.build_arrangement().by_clip_id().get(clip_id)
        if clip is None or extent is None or placed is None:
            return None
        return split_join.offset_at(placed, seconds, document.clip_text(clip), extent[0],
                                    lambda segment, index: self._word_offsets(clip, segment, index))

    def split_clip_at(self, clip_id: str, seconds: float) -> bool:
        """Cuts the clip in two at the word timeline time `seconds` falls on
        (the block menu's "Split here" passes the clicked time). One undo
        step; False with a status line when there is no place to cut."""
        document = self.level.document
        clip = document.get_clip(clip_id)
        if clip is None:
            return False
        offset = self.split_offset_at(clip_id, seconds)
        if offset is None:
            self.set_status(tr("No word boundary to cut this clip at."), "warning")
            return False
        problem = document.split_problem(clip, offset)
        if problem:
            self.set_status(problem, "warning")
            return False
        document.undo_stack.push(SplitClipCommand(clip_id, offset))
        self._after_split_or_join()
        self.set_status(tr("Split the clip in two."), "success")
        return True

    def record_guide_take(self, clip_id: str | None = None):
        """Opens the Record guide take panel (plan 31) on `clip_id`, else the
        selected clip, else the one under the playhead. Only a speech clip
        takes one: not a subproject, a music bed or an imported recording.
        Returns the panel, or None with a status line."""
        from kokoro_gui.qt.guide_take import GuideTakePanel

        if not clip_id:
            clip_id = self.selection.selected_clip_id
        if not clip_id:
            playhead = self._playhead_clip()
            clip_id = playhead.id if playhead is not None else None
        project = self.project_of_clip_id(clip_id) if clip_id else None
        clip = project.document.get_clip(clip_id) if project is not None else None
        if clip is None or clip.source != "generated":
            self.set_status(tr("Select a speech clip to record a guide take on."), "warning")
            return None
        panel = self.guide_take_panel
        if panel is None:
            panel = self.guide_take_panel = GuideTakePanel(self, clip.id)
        else:
            panel.set_clip(clip.id)
        panel.show()
        panel.raise_()
        panel.activateWindow()
        return panel

    def record_guide_take_key(self) -> None:
        """The timeline's R key."""
        self.record_guide_take()

    def split_clip_at_playhead(self) -> bool:
        """Edit > Split Clip at Playhead and the timeline's S key."""
        clip = self._playhead_clip()
        if clip is None:
            self.set_status(tr("Put the playhead on a clip to split it."), "warning")
            return False
        return self.split_clip_at(clip.id, self.transport.position())

    def _join_pair(self):
        """`(first, second)` for Join with Next Clip: the selected clip, else
        the one under the playhead, and the clip after it. None when
        either is missing."""
        document = self.level.document
        selected = self.selection.selected_clip_id
        first = document.get_clip(selected) if selected else None
        first = first or self._playhead_clip()
        second = document.next_clip(first.id) if first is not None else None
        return (first, second) if second is not None else None

    def join_clip_with_next(self, clip_id: str) -> bool:
        """Joins the clip with the one after it, one undo step. False with a
        status line when they can't join (`Document.join_problem`)."""
        document = self.level.document
        first = document.get_clip(clip_id)
        second = document.next_clip(clip_id) if first is not None else None
        if second is None:
            self.set_status(tr("There is no clip after this one to join."), "warning")
            return False
        problem = document.join_problem(first, second)
        if problem:
            self.set_status(problem, "warning")
            return False
        document.undo_stack.push(JoinClipsCommand(first.id, second.id))
        self._after_split_or_join()
        self.set_status(tr("Joined the two clips."), "success")
        return True

    def join_selected_with_next(self) -> bool:
        """Edit > Join with Next Clip."""
        pair = self._join_pair()
        if pair is None:
            self.set_status(tr("Select a clip that has another clip after it."), "warning")
            return False
        return self.join_clip_with_next(pair[0].id)

    def _after_split_or_join(self) -> None:
        if self.editor is not None:
            self.editor.rehighlight()
        self.schedule_save()
        self.refresh_timeline()

    def _sync_split_join_actions(self) -> None:
        """Edit menu `aboutToShow`: Split is on when the playhead sits on a
        clip with a place to cut, Join when the selected clip (or the one
        under the playhead) can join the clip after it."""
        document = self.level.document
        clip = self._playhead_clip()
        offset = self.split_offset_at(clip.id, self.transport.position()) if clip is not None else None
        problem = tr("Put the playhead on a clip.") if clip is None else (
            tr("Put the playhead between two words of the clip.") if offset is None
            else document.split_problem(clip, offset))
        self.split_clip_action.setEnabled(problem is None)
        self.split_clip_action.setToolTip(problem or tr(SPLIT_CLIP_TIP))
        pair = self._join_pair()
        problem = tr("Select a clip with another clip after it.") if pair is None else document.join_problem(*pair)
        self.join_clip_action.setEnabled(problem is None)
        self.join_clip_action.setToolTip(problem or tr(JOIN_CLIP_TIP))

    # --- filler words (plan 32) ------------------------------------------

    def remove_filler_words(self) -> int:
        """Edit > Remove Filler Words: lists the fillers in the recordings of
        the transcript on screen, asks which to cut (`FillerDialog`), and
        removes the checked ones as one undo step. Returns how many it cut."""
        from kokoro_gui.daw import fillers
        from kokoro_gui.qt.filler_dialog import FillerDialog

        editor = self.editor
        hits = fillers.find_fillers(self.document) if editor is not None else []
        if not hits:
            self.set_status(tr("No filler words found in the recordings."), "info")
            return 0
        dialog = FillerDialog(self.document, hits, self)
        if not self._ask_fillers(dialog):
            return 0
        removed = editor.delete_ranges([(hit.start, hit.end) for hit in dialog.checked_fillers()])
        if removed:
            self.set_status(ntr("Removed {n} filler word.", "Removed {n} filler words.", removed), "success")
        return removed

    # --- dialogue attribution (plan 26) ------------------------------------

    def attribute_dialogue(self):
        """Edit > Attribute Dialogue: opens the modeless review dialog for
        the project on screen, over the selection when there is one.
        Returns the dialog, or None when it couldn't open."""
        from kokoro_gui.qt.attribution_dialog import AttributionDialog

        dialog = getattr(self, "_attribution_dialog", None)
        if dialog is not None:
            dialog.raise_()
            dialog.activateWindow()
            return dialog
        editor = self.editor
        if editor is None:
            return None
        if self.is_busy():
            QMessageBox.warning(self, tr("Busy"), tr("Finish or cancel the current job before attributing dialogue."))
            return None
        cursor = editor.textCursor()
        selection = (cursor.selectionStart(), cursor.selectionEnd()) if cursor.hasSelection() else None
        dialog = AttributionDialog(self, self.document, editor, selection, self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._attribution_dialog = dialog
        dialog.finished.connect(lambda _result: setattr(self, "_attribution_dialog", None))
        dialog.show()
        return dialog

    def _ask_fillers(self, dialog) -> bool:
        """Runs the filler dialog; True on Remove. Its own method so tests
        answer it without a modal."""
        return dialog.exec() == dialog.DialogCode.Accepted

    def play_clip(self, clip_id: str) -> bool:
        """The gutter's play button on an imported recording clip (phase 5
        P3): the transport plays on from the clip's placed start. False
        when the clip isn't placed in the level the transport plays."""
        if self.focus is not self.level:
            return False
        # Typing defers the timeline refresh, which is what starts the
        # schedule timer: run both so the clip just typed is placed.
        self.flush_updates()
        if self._schedule_timer.isActive():
            self._schedule_timer.stop()
            self._rebuild_transport_schedule()
        placed = self.current_arrangement().by_clip_id().get(clip_id)
        if placed is None:
            return False
        self.transport.seek(placed.start_s)
        self.transport.play()
        return True

    # --- word alignment (phase 2, C1) ------------------------------------------

    def _engine_has_word_timing(self, clip) -> bool:
        """True when generation already stamps word times for `clip`:
        Kokoro and Dummy in English (KPipeline's other languages yield no
        tokens), never Audio8."""
        backend = self.backend_for(clip)
        return backend.word_timing_for(self._assemble_generation_config(clip).get("lang_code"))

    def schedule_word_alignment(self, clip_ids, force: bool = False) -> bool:
        """Runs Whisper over each listed clip's segments that have no word
        times, on a worker thread, and stores the aligned words
        (`daw/wordalign.py`). Automatic after a generate only for engines
        without token timing; `force` (the timeline's "Align words") runs
        it for any clip and re-aligns segments that have words. Never
        dirties a clip: words aren't a generation input. False when nothing
        was scheduled."""
        from kokoro_gui.qt import asr_prompt

        if self._word_align_thread is not None:
            return False
        jobs = []
        for clip_id in clip_ids:
            project = self.project_of_clip_id(clip_id)
            clip = project.document.get_clip(clip_id) if project is not None else None
            if clip is None or clip.is_nested or (not force and self._engine_has_word_timing(clip)):
                continue
            for segment in clip.segments:
                if segment.audio_path and (force or not segment.words):
                    jobs.append((clip.id, segment.id, segment.audio_path, segment.text))
        if not jobs or (self._word_align_declined and not force):
            return False
        choice, _downloading = asr_prompt.confirm_whisper_download(self)
        if choice != asr_prompt.PROCEED:
            self._word_align_declined = True
            return False

        def _work():
            from kokoro_gui.engine import asr

            out = []
            for done, (clip_id, segment_id, path, text) in enumerate(jobs, start=1):
                self._wordAlignProgress.emit(done, len(jobs))
                try:
                    heard = asr.transcribe_wav_words(path, "whisper")
                except Exception:  # noqa: BLE001 - one bad file skips one segment
                    continue
                self.remember_heard(path, heard)
                out.append((clip_id, segment_id, wordalign.align(text, heard)))
            self._wordsAligned.emit(out)

        self._word_align_thread = threading.Thread(target=_work, name="word-align", daemon=True)
        self._word_align_thread.start()
        return True

    def wait_for_word_alignment(self, timeout_s: float = 30.0) -> None:
        """Test hook: blocks until the alignment thread finishes and its
        result has been applied."""
        thread = self._word_align_thread
        if thread is not None:
            thread.join(timeout_s)
        QApplication.processEvents()

    def _on_word_align_progress(self, done: int, total: int) -> None:
        self.set_status(tr("Aligning words {done}/{total}", done=done, total=total), "busy")

    def _on_words_aligned(self, results) -> None:
        self._word_align_thread = None
        by_id = {}
        for clip in (c for project in self.projects.values() for c in project.document.clips):
            for segments in (clip.segments, *clip.takes.values()):
                for segment in segments:
                    by_id[segment.id] = segment
        applied = 0
        for _clip_id, segment_id, words in results:
            segment = by_id.get(segment_id)
            if segment is not None:
                segment.words = words
                applied += 1
        if applied:
            self.schedule_save()
        self.set_status(tr("Aligned words for {applied} segment(s).", applied=applied),
                        "success" if applied else "info")

    def _on_transport_state(self, state: str) -> None:
        self.transport_dock.set_playing(state == "playing")
        if state != "playing":
            self.selection.set_playing_clip(None)

    def _on_loop_toggled(self, checked: bool) -> None:
        self.transport.loop = checked

    # --- undo/redo -----------------------------------------------------------

    def undo(self) -> None:
        self._flush_character_edits()
        self.editor.undo_coordinator.undo()

    def redo(self) -> None:
        self._flush_character_edits()
        self.editor.undo_coordinator.redo()

    def _flush_character_edits(self) -> None:
        """An edit still resting in the Characters window becomes a step of
        its own first."""
        if self._characters_dialog is not None:
            self._characters_dialog.flush_edits()

    def after_undo_or_redo(self, command) -> None:
        """A character the command changed goes to its library entry too, as
        the edit itself did (WF5)."""
        for step in getattr(command, "commands", None) or [command]:
            if isinstance(step, CharacterFieldsCommand):
                character = self.document.get_character(step.character_id)
                if character is not None:
                    self.commit_character_edit(character)

    # --- lifecycle -----------------------------------------------------------

    def closeEvent(self, event) -> None:
        """Grill TB12: a dirty project asks Save / Discard / Cancel. Save runs
        in the background and closes the window when it succeeds; a failure
        keeps the window open with the error. Then close-time GC, and
        eviction of every project dir but the one launch resumes (TB13)."""
        if not self._closed:
            # Before the transport stops and rewinds.
            self._remember_view(keep_playhead=self._view_saved_on_close)
            self._view_saved_on_close = True
        if self.guide_take_panel is not None:
            self.guide_take_panel.stop()  # closes the input stream; keeps the take
        try:
            self.transport.stop()
        except Exception:
            pass
        if self._closed:
            super().closeEvent(event)
            return
        if self._generating:
            # PG2: a running generate asks first. Cancelling waits for the
            # engines to stop, so the window closes again from the finish
            # handler (`set_ui_state`) instead of blocking the GUI thread.
            event.ignore()
            if not self._close_after_cancel:
                if self._ask_cancel_generate_to_quit():
                    self._close_after_cancel = True
                    self.cancel_conversion()
                else:
                    self._view_saved_on_close = False
            return
        if self._io_thread is not None and not self._closing_after_save:
            event.ignore()
            return
        self._layout_timer.stop()
        self.save_settings()  # captures the layout too
        if self.root.project_dir and not self._closing_after_save and self.any_project_dirty():
            choice = self._ask_close_choice()
            if choice == "cancel":
                self._view_saved_on_close = False
                event.ignore()
                return
            if choice == "save":
                path = self.project_path or self._save_as_path_dialog()
                if not path:
                    event.ignore()
                    return
                if not self.project_path:
                    self.project_path = path
                    project_io.remember_recent(self.settings, path)
                event.ignore()

                def _then():
                    self._closing_after_save = True
                    self.close()

                self._save_bundle(path, then=_then)
                return
            self._teardown_project(discard=True)
        keep = None
        last = self.settings.get("last_project")
        if self.root.project_dir and last and self.project_path and os.path.abspath(last) == self.project_path:
            keep = self.root.project_dir
        if self.root.project_dir:
            self._teardown_project(discard=False)
        self._release_all_parked()
        try:
            project_io.evict_project_dirs(keep)
        except OSError:
            pass
        qt_settings.save_settings(CONFIG_FILE, self.settings)
        self._closed = True
        self._remove_preview_file()
        if self._models_window is not None:
            self._models_window.done(0)  # its takes are temp files
        if self.mixing_dock is not None:
            self.mixing_dock.remove_preview_file()
        for engine_id, backend in self._backends.items():
            if engine_id == self._primary_engine_id:
                continue
            try:
                backend.stop()
            except Exception:
                pass
        super().closeEvent(event)
