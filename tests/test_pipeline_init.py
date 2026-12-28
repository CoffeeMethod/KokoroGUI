"""Tests for kokoro_engine.KokoroEngine.init_pipeline_async's fallback when
a foreign-format lang_code reaches KPipeline directly.

Motivating bug report: a user who'd previously used the Audio8 backend (whose
lang_code values are full language names, e.g. "English" - see
kokoro_gui/engines/audio8_tts.py) saw "Pipeline Init Failed" on every launch
with the Kokoro engine active, even though the Settings dock's own combo
(kokoro_gui/qt/docks/settings_dock.py's SchemaFormWidget._set_combo)
reconciles an unrecognized stored value to a valid default when building the
Language field - confirmed independently, against the user's real
config_qt.json, to correctly resolve "English" to "a" before ever calling
init_pipeline_async. Since the exact mechanism by which a foreign value
still reached the real kokoro.KPipeline (whose own internal validation
raised the reported error) couldn't be pinned down further without a live
repro, this fallback hardens init_pipeline_async itself as a second,
independent line of defense - whatever reaches it, a value KPipeline
rejects gets one retry against Kokoro's own safe default instead of
surfacing a raw third-party AssertionError.
"""
import asyncio
import threading
from types import SimpleNamespace

import kokoro_engine


def test_falls_back_to_safe_default_when_lang_code_is_invalid(engine, monkeypatch):
    calls = []

    def fake_kpipeline(lang_code="a", **_kwargs):
        calls.append(lang_code)
        if lang_code != "a":
            raise AssertionError((lang_code, {"a": "American English"}))
        return object()

    monkeypatch.setattr(kokoro_engine, "KPipeline", fake_kpipeline)

    result = asyncio.run(engine.init_pipeline_async("English"))

    assert result is True
    assert calls == ["English", "a"]  # tried the given value, then fell back once
    assert engine.pipeline is not None


def test_does_not_retry_when_the_safe_default_itself_fails(engine, monkeypatch):
    """"a" failing is a real problem (missing model, no network, etc.) - not
    the foreign-lang_code case this fallback exists for - so it must not
    mask that failure behind a pointless second attempt with the same
    value."""
    calls = []

    def fake_kpipeline(lang_code="a", **_kwargs):
        calls.append(lang_code)
        raise RuntimeError("no network")

    monkeypatch.setattr(kokoro_engine, "KPipeline", fake_kpipeline)

    result = asyncio.run(engine.init_pipeline_async("a"))

    assert result is False
    assert calls == ["a"]


def test_valid_lang_code_succeeds_without_a_retry(engine, monkeypatch):
    calls = []

    def fake_kpipeline(lang_code="a", **_kwargs):
        calls.append(lang_code)
        return object()

    monkeypatch.setattr(kokoro_engine, "KPipeline", fake_kpipeline)

    result = asyncio.run(engine.init_pipeline_async("b"))

    assert result is True
    assert calls == ["b"]


def test_ensure_ready_loads_on_the_engines_worker(engine, monkeypatch):
    """The adapter's `ensure_ready` (what the GUI calls) runs the load on
    the engine's own worker and answers `is_ready` afterwards."""
    from kokoro_gui.engines.kokoro import KokoroBackendAdapter

    calls = []
    monkeypatch.setattr(kokoro_engine, "PIPELINE_DEVICE", None)
    monkeypatch.setattr(kokoro_engine, "KPipeline", lambda lang_code="a", **kw: calls.append((lang_code, kw)) or object())
    backend = KokoroBackendAdapter(engine)
    assert backend.is_ready() is False

    assert backend.ensure_ready("b", device="cpu").result(timeout=10) is True

    assert calls == [("b", {"repo_id": "hexgrad/Kokoro-82M", "device": "cpu"})]
    assert backend.is_ready() is True


def test_every_pipeline_names_its_repo(monkeypatch):
    """Without `repo_id`, `KPipeline` prints "WARNING: Defaulting repo_id to ..." on every load, which the
    command line's stderr can't have."""
    asked = []

    def pipeline(lang_code="a", **kwargs):
        asked.append(kwargs.get("repo_id"))
        if lang_code == "English":
            raise AssertionError(lang_code)
        return SimpleNamespace(lang_code=lang_code, g2p=lambda text: "")

    monkeypatch.setattr(kokoro_engine, "KPipeline", pipeline)
    monkeypatch.setattr(kokoro_engine, "PIPELINE_DEVICE", None)
    monkeypatch.setattr(kokoro_engine, "thread_local", threading.local())
    monkeypatch.setattr(kokoro_engine, "_G2P_PIPELINES", {})
    kokoro_engine.KokoroModel().load("English", None)
    kokoro_engine.get_thread_pipeline("a")
    kokoro_engine.explain_text("Hello.", "a")
    assert asked == ["hexgrad/Kokoro-82M"] * 4
