"""
Shared fixtures for the KokoroGUI test suite.

Policy: every test that generates a config dict should build it through
`make_config`, which defaults `caching=False`. Only tests/test_caching.py
is allowed to override that to True (enforced by
tests/test_meta_caching_policy.py). This keeps caching off by default
without every test having to remember to pass it explicitly.
"""
import os
import re
import time
import threading
import concurrent.futures
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

import kokoro_engine
from kokoro_engine import KokoroEngine
from kokoro_gui.engine import runtime
from kokoro_gui.engine.wordtiming import TimedResult, even_tokens

# One shared timestamp per pytest invocation, mirroring the Qt frontend's
# "%Y%m%d%H%M%S" timecode convention (kokoro_gui/qt/app.py).
_RUN_TS = time.strftime("%Y%m%d%H%M%S")


# ---------------------------------------------------------------------------
# Engine-level fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True, scope="session")
def _verify_derived_state():
    """Verify mode for the whole suite (kokoro_gui/daw/revision.py): every
    cached index or dirty set is also computed from scratch, and a mismatch
    raises `derived.StaleCacheError`. Every test that edits a document and
    then reads a highlight, a stale flag or a placement is also a test that
    the edit invalidated the caches."""
    from kokoro_gui.daw import revision

    revision.set_verify(True)
    yield
    revision.set_verify(False)


@pytest.fixture(autouse=True, scope="session")
def _optional_engines_registered():
    """LuxTTS's and Pokka's packages are optional and CI doesn't have them. The tests give them a fake
    loader, so they are registered either way."""
    from kokoro_gui.engines import luxtts, pokka, registry

    for adapter in (luxtts.LuxTTSBackendAdapter, pokka.PokkaBackendAdapter):
        registry.register_engine(adapter.id, adapter, display_name=adapter.display_name)


@pytest.fixture
def isolated_dirs(tmp_path, monkeypatch):
    """Redirect the shared storage dirs (`kokoro_gui/engine/runtime.py`) into
    tmp_path."""
    custom_voices = tmp_path / "custom_voices"
    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "out"
    for d in (custom_voices, cache_dir, out_dir):
        d.mkdir()
    monkeypatch.setattr(runtime, "CUSTOM_VOICES_DIR", str(custom_voices))
    monkeypatch.setattr(runtime, "CACHE_DIR", str(cache_dir))
    # generation_stats.py reads/writes this qualified through runtime (same
    # convention as CACHE_DIR above) - redirect it too, or every real
    # _process_text_async run in the suite would write a real
    # generation_stats.json into the repo working directory.
    monkeypatch.setattr(runtime, "STATS_FILE", str(tmp_path / "generation_stats.json"))
    # The global character library (kokoro_gui/daw/library.py), same idea.
    from kokoro_gui.daw import library as library_module
    monkeypatch.setattr(library_module, "LIBRARY_DIR", str(tmp_path / "characters"))
    return SimpleNamespace(custom_voices=custom_voices, cache_dir=cache_dir, out_dir=out_dir)


@pytest.fixture
def engine(isolated_dirs, monkeypatch):
    # Never touch the real audio device from a test.
    monkeypatch.setattr(runtime, "playback", MagicMock())
    e = KokoroEngine()
    yield e
    e.worker.stop()


@pytest.fixture
def real_engine(isolated_dirs, monkeypatch):
    """Real, unmocked KokoroEngine for tests/integration's opt-in real-pipeline
    tests. Identical to `engine` (isolated custom_voices/cache dirs, mocked
    playback so audio never touches the real audio device) but never
    combined with `fake_pipeline` - get_thread_pipeline/KPipeline resolve to
    the real kokoro.KPipeline, so synthesis actually runs torch + espeak-ng."""
    monkeypatch.setattr(runtime, "playback", MagicMock())
    e = KokoroEngine()
    yield e
    e.worker.stop()


class FakePipeline:
    """Mimics kokoro.KPipeline's calling convention without any model/espeak-ng."""

    def __init__(self, lang_code="a", segment_duration_s=0.05, sr=24000):
        self.lang_code = lang_code
        self.voices = {}
        self._sr = sr
        self._dur = segment_duration_s

    def __call__(self, text, voice=None, speed=1.0, split_pattern=r"\n+"):
        try:
            pieces = re.split(split_pattern, text) if split_pattern else [text]
            parts = [t.strip() for t in pieces if t.strip()]
        except re.error:
            parts = []
        if not parts:
            parts = [text]
        n = max(1, int(self._sr * self._dur))
        for p in parts:
            audio = (0.1 * np.sin(2 * np.pi * 220 * np.arange(n) / self._sr)).astype(np.float32)
            # Unpacks as the triple and carries `tokens`, like KPipeline's Result.
            yield TimedResult(p, "", audio, even_tokens(p, n / self._sr))

    def load_voice(self, name):
        return torch.zeros(510, 1, 256)

    def g2p(self, text):
        """misaki's English shape: `(phonemes, tokens)`, a token having
        `text` and `phonemes`. Here each word's phonemes are its letters
        upper-cased, and a bare number is spelled "NUM"."""
        tokens = [SimpleNamespace(text=word, phonemes="NUM" if word.isdigit() else word.upper(), whitespace=" ")
                  for word in text.split()]
        return " ".join(t.phonemes for t in tokens), tokens


@pytest.fixture
def fake_pipeline(monkeypatch):
    fp = FakePipeline()
    monkeypatch.setattr(kokoro_engine, "get_thread_pipeline", lambda lang_code="a": fp)
    monkeypatch.setattr(kokoro_engine, "KPipeline", lambda lang_code="a", **kwargs: fp)
    monkeypatch.setattr(kokoro_engine, "_G2P_PIPELINES", {})
    return fp


@pytest.fixture
def callback_recorder(engine):
    rec = SimpleNamespace(statuses=[], progresses=[], finished=threading.Event())
    engine.on_status = lambda msg, is_err: rec.statuses.append((msg, is_err))
    engine.on_progress = lambda *a: rec.progresses.append(a)
    engine.on_finish = lambda: rec.finished.set()
    return rec


def wait_for_finish(rec, timeout=30):
    assert rec.finished.wait(timeout), "engine.on_finish was never called within timeout"


@pytest.fixture
def make_config(isolated_dirs):
    def _make(**overrides):
        cfg = {
            "voice": "af_heart",
            "speed": 1.0,
            "lang_code": "a",
            "segment_target_words": 40,
            "out_dir": str(isolated_dirs.out_dir),
            "filename": "output",
            "time_id": "0",
            "format": "wav",
            "num_threads": 1,
            "combine": True,
            "separate": True,
            "export_subtitles": False,
            "caching": False,  # hard default OFF - see module docstring
            "lexicon": {},
        }
        cfg.update(overrides)
        return cfg
    return _make


@pytest.fixture
def timestamped_output_dir(request):
    """
    tests/output/<run-timestamp>/<slugified-nodeid>/ - for tests whose generated
    audio should persist for manual inspection (real-pipeline integration tests,
    and a couple of "leaves_inspectable_output" smoke tests). Not used by
    throwaway unit tests, which use tmp_path/isolated_dirs instead.
    """
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", request.node.nodeid)
    d = Path(__file__).parent / "output" / _RUN_TS / slug
    d.mkdir(parents=True, exist_ok=True)
    return d


def espeak_available():
    # kokoro_engine never shells out to an `espeak-ng` CLI - phonemization
    # goes through misaki -> phonemizer's EspeakWrapper, pointed at the DLL
    # and data dir that the `espeakng_loader` package bundles/resolves
    # (see misaki/espeak.py). That's the actual runtime dependency, so
    # check for it directly instead of probing PATH for a binary the app
    # doesn't use.
    try:
        import espeakng_loader
        return (
            os.path.isfile(espeakng_loader.get_library_path())
            and os.path.isdir(espeakng_loader.get_data_path())
        )
    except Exception:
        return False


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(text: str) -> str:
    """Strips ANSI color/reset escape sequences from `text`. Some
    subprocess-spawning tests (test_asr.py/test_engines_audio8.py's
    `test_importing_module_does_not_load_the_model`) assert an exact match on
    a child process's captured stdout; under some runners (e.g. PyCharm's
    test runner, which sets env vars that make libraries in the import chain
    think they're attached to a color-capable console) a trailing `\x1b[0m`
    reset code leaks into that output even though nothing in the actual
    assertion cares about color. Plain terminal/CI runs don't hit this, so
    it's invisible there - this just makes the assertion robust either way."""
    return _ANSI_ESCAPE_RE.sub("", text)


# ---------------------------------------------------------------------------
# GUI-level fixtures
# ---------------------------------------------------------------------------
#
# The Tk frontend (gui.py, kokoro_gui/ui/) has been retired now that the Qt
# frontend (kokoro_gui/qt/) reached parity - see PLAN_qt_and_engine_abstraction.md.
# StubEngine stays here (not moved into tests/gui_qt/) because it's imported
# by tests/gui_qt/conftest.py's `qt_app` fixture too.

class StubEngine:
    """Drop-in replacement for KokoroEngine used by GUI tests - never touches
    the real Kokoro pipeline/model."""

    id = "kokoro"

    def __init__(self):
        self.pipeline = object()  # truthy - passes the "engine still initializing" gate
        self.worker = SimpleNamespace(run_coro=MagicMock(return_value=concurrent.futures.Future()))
        self.cancel_event = threading.Event()
        self.on_progress = None
        self.on_status = None
        self.on_finish = None
        self.init_pipeline_async = MagicMock(return_value=None)
        self.start_conversion = MagicMock()
        self.start_jit_conversion = MagicMock()
        self.generate_preview = MagicMock()
        self.generate_clip_audio = MagicMock()
        self.generate_dirty_clips = MagicMock()
        self.mix_voices = MagicMock()
        self.mix_tensor = MagicMock()
        self.extract_text_from_file = MagicMock(return_value="")
        self.load_fx_preset = MagicMock(return_value=None)
        self.cancel = MagicMock()

    # The segment-key trio CachingMixin gives real engines
    # (kokoro_gui/engine/caching.py): the adapter forwards to these.
    def engine_version(self):
        from kokoro_gui.engine.caching import get_engine_version

        return get_engine_version("kokoro")

    def cache_key_extra(self, config):
        return {}

    def resolve_voice_path(self, name, project_dir=None):
        from kokoro_gui.engine.voices import VoiceMixingMixin

        return VoiceMixingMixin.resolve_voice_path(self, name, project_dir)

    def resolve_voice_file(self, name, project_dir=None):
        resolved = self.resolve_voice_path(name, project_dir)
        return resolved if os.path.isabs(resolved) and os.path.isfile(resolved) else None


@pytest.fixture
def toneclone_plugin(monkeypatch):
    """Registers tests/plugins/toneclone.py through the real discovery path:
    `importlib.metadata.entry_points` hands out a `kokorogui.engines` entry
    point for it and `load_engines()` loads it. Unregistered afterwards, so
    no other test sees a fourth engine."""
    import importlib.metadata

    from kokoro_gui import engines
    from kokoro_gui.engines import registry

    entry_point = importlib.metadata.EntryPoint(
        name="toneclone", value="tests.plugins.toneclone:ToneCloneAdapter", group=engines.ENTRY_POINT_GROUP)
    real_entry_points = importlib.metadata.entry_points

    def entry_points(**params):
        if params.get("group") == engines.ENTRY_POINT_GROUP:
            return [entry_point]
        return real_entry_points(**params)

    monkeypatch.setattr(importlib.metadata, "entry_points", entry_points)
    registry.list_engines()  # the built-ins first, as at startup
    engines.load_engines()
    yield entry_point
    registry.unregister_engine("toneclone")
