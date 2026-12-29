"""Tests for process_chunk_task's caching logic (kokoro_gui/engine/caching.py)
and the compute_cache_key helper it's built on
(PLAN_qt_and_engine_abstraction.md workstream 2).

This is the ONLY test module allowed to pass caching=True - see
tests/test_meta_caching_policy.py for the enforced guard.
"""
from pathlib import Path
import asyncio
import os

import numpy as np
import pytest
import soundfile as sf

import kokoro_engine
from kokoro_gui.engine.caching import CACHE_SCHEMA_VERSION, compute_cache_key
from kokoro_gui.engines import audio8_tts
from kokoro_gui.engines.audio8_tts import Audio8Engine, Audio8ReferenceStore


def _hash(text, config, eff_speed=None, lang_code=None, engine_id="kokoro"):
    return compute_cache_key(
        text, config["voice"],
        eff_speed if eff_speed is not None else config["speed"],
        lang_code if lang_code is not None else config["lang_code"],
        engine_id,
    )


def test_cache_miss_writes_raw_pre_fx_audio(engine, fake_pipeline, isolated_dirs, make_config):
    config = make_config(caching=True, volume=0.5)
    results = engine.process_chunk_task((0, "Hello world.", config), None)

    h = _hash("Hello world.", config)
    cache_file = isolated_dirs.cache_dir / f"{h}_0.wav"
    assert cache_file.exists()

    cached_audio, _ = sf.read(str(cache_file))
    output_audio, _ = sf.read(results[0]["path"])

    # Cache stores the RAW pipeline output; the on-disk output segment has
    # volume=0.5 applied on top - so the cached peak should be noticeably louder.
    assert np.max(np.abs(cached_audio)) > np.max(np.abs(output_audio)) * 1.5


def test_cache_hit_skips_pipeline_call(engine, isolated_dirs, make_config, monkeypatch):
    config = make_config(caching=True)
    text = "Hello world."
    h = _hash(text, config)

    audio = (0.1 * np.sin(2 * np.pi * 220 * np.arange(1200) / 24000)).astype(np.float32)
    sf.write(str(isolated_dirs.cache_dir / f"{h}_0.wav"), audio, 24000)

    def _boom(lang_code="a"):
        raise AssertionError("pipeline should not be called on a cache hit")

    monkeypatch.setattr(kokoro_engine, "get_thread_pipeline", _boom)

    results = engine.process_chunk_task((0, text, config), None)

    assert len(results) == 1
    assert os.path.exists(results[0]["path"])


def test_cache_hit_touches_the_files_it_reuses(engine, isolated_dirs, make_config, monkeypatch):
    # mtime is what cache_admin.trim_segment_cache reads as "last used".
    config = make_config(caching=True)
    text = "Hello world."
    h = _hash(text, config)
    audio = (0.1 * np.sin(2 * np.pi * 220 * np.arange(1200) / 24000)).astype(np.float32)
    path = isolated_dirs.cache_dir / f"{h}_0.wav"
    sf.write(str(path), audio, 24000)
    os.utime(path, (1000, 1000))
    monkeypatch.setattr(kokoro_engine, "get_thread_pipeline",
                        lambda lang_code="a": (_ for _ in ()).throw(AssertionError("a hit must not synthesize")))

    engine.process_chunk_task((0, text, config), None)

    assert path.stat().st_mtime > 1_000_000


def test_cache_hit_still_works_when_a_file_cannot_be_touched(engine, isolated_dirs, make_config, monkeypatch):
    config = make_config(caching=True)
    text = "Hello world."
    h = _hash(text, config)
    audio = (0.1 * np.sin(2 * np.pi * 220 * np.arange(1200) / 24000)).astype(np.float32)
    sf.write(str(isolated_dirs.cache_dir / f"{h}_0.wav"), audio, 24000)
    monkeypatch.setattr(kokoro_engine, "get_thread_pipeline",
                        lambda lang_code="a": (_ for _ in ()).throw(AssertionError("a hit must not synthesize")))

    def _read_only(path, *a, **k):
        raise PermissionError("read-only volume")

    monkeypatch.setattr("kokoro_gui.engine.caching.os.utime", _read_only)

    results = engine.process_chunk_task((0, text, config), None)

    assert len(results) == 1 and os.path.exists(results[0]["path"])


def test_cache_miss_and_split_entries_leave_no_stale_mtime_behind(engine, fake_pipeline, isolated_dirs, make_config):
    # A freshly written entry is newest by construction; the pre-beta.2 split
    # entry is rewritten, so trim sees a current key, not the old one.
    text = "Hello world."
    config = make_config(caching=True)
    h = _hash(text, config)
    stale = (0.1 * np.sin(2 * np.pi * 220 * np.arange(3000) / 24000)).astype(np.float32)
    for i in (0, 1):
        path = isolated_dirs.cache_dir / f"{h}_{i}.wav"
        sf.write(str(path), stale, 24000)
        os.utime(path, (1000, 1000))

    engine.process_chunk_task((0, text, config), None)

    assert (isolated_dirs.cache_dir / f"{h}_0.wav").stat().st_mtime > 1_000_000


def test_generate_clip_audio_cache_hits_like_batch_path(engine, isolated_dirs, make_config, monkeypatch):
    # kokoro_gui/engine/conversion.py's generate_clip_audio (the per-clip
    # Generate entry point - Claude/PLAN_daw_ui_ux_redesign.md) is a thin
    # asyncio.to_thread wrapper around process_chunk_task; confirms it
    # doesn't interfere with that method's own already-tested cache-hit path.
    config = make_config(caching=True)
    text = "Hello world."
    h = _hash(text, config)

    audio = (0.1 * np.sin(2 * np.pi * 220 * np.arange(1200) / 24000)).astype(np.float32)
    sf.write(str(isolated_dirs.cache_dir / f"{h}_0.wav"), audio, 24000)

    def _boom(lang_code="a"):
        raise AssertionError("pipeline should not be called on a cache hit")

    monkeypatch.setattr(kokoro_engine, "get_thread_pipeline", _boom)

    results = asyncio.run(engine.generate_clip_audio((0, text, config)))

    assert len(results) == 1
    assert os.path.exists(results[0]["path"])


def test_cache_key_ignores_segmentation_settings(engine, fake_pipeline, make_config, monkeypatch):
    text = "Hello world."
    config1 = make_config(caching=True, segment_target_words=40)
    engine.process_chunk_task((0, text, config1), None)

    def _boom(lang_code="a"):
        raise AssertionError("pipeline should not be called - same hash should hit cache")

    monkeypatch.setattr(kokoro_engine, "get_thread_pipeline", _boom)

    # The segmentation settings decide which text a piece is, not what that
    # text sounds like, so settings that yield the same pieces hit.
    config2 = make_config(caching=True, segment_target_words=10, segment_at_pauses=False)
    results = engine.process_chunk_task((0, text, config2), None)

    assert len(results) == 1


def test_cache_partial_files_missing_forces_regeneration(engine, fake_pipeline, isolated_dirs, make_config):
    text = "Seg one is right here. Seg two is right here."
    config = make_config(caching=True, segment_target_words=5)
    h = _hash(text, config)

    # Only the first of the two expected segments is cached.
    audio = (0.1 * np.sin(2 * np.pi * 220 * np.arange(1200) / 24000)).astype(np.float32)
    sf.write(str(isolated_dirs.cache_dir / f"{h}_0.wav"), audio, 24000)

    results = engine.process_chunk_task((0, text, config), None)

    assert len(results) == 2
    assert (isolated_dirs.cache_dir / f"{h}_0.wav").exists()
    assert (isolated_dirs.cache_dir / f"{h}_1.wav").exists()


def test_cache_entry_with_more_files_than_predicted_is_a_miss(engine, fake_pipeline, isolated_dirs, make_config):
    # An entry from before 4.0.0-beta.2 holds `_0` and `_1` for a paragraph
    # that now predicts one file. Serving it would play the first part only.
    text = "Hello world."
    config = make_config(caching=True)
    h = _hash(text, config)

    stale = (0.1 * np.sin(2 * np.pi * 220 * np.arange(3000) / 24000)).astype(np.float32)
    sf.write(str(isolated_dirs.cache_dir / f"{h}_0.wav"), stale, 24000)
    sf.write(str(isolated_dirs.cache_dir / f"{h}_1.wav"), stale, 24000)

    results = engine.process_chunk_task((0, text, config), None)

    assert len(results) == 1
    # The model ran (the fake writes 1200 samples, the stale file had 3000),
    # and the extra file is gone so the entry hits next time.
    assert sf.info(str(isolated_dirs.cache_dir / f"{h}_0.wav")).frames == 1200
    assert not (isolated_dirs.cache_dir / f"{h}_1.wav").exists()


def test_pitch_affects_cache_key(engine, fake_pipeline, isolated_dirs, make_config):
    text = "Hello world."
    config_a = make_config(caching=True, pitch=0.0)
    config_b = make_config(caching=True, pitch=5.0)

    engine.process_chunk_task((0, text, config_a), None)
    engine.process_chunk_task((0, text, config_b), None)

    cache_files = list(isolated_dirs.cache_dir.glob("*_0.wav"))
    assert len(cache_files) == 2


def test_speed_affects_cache_key(engine, fake_pipeline, isolated_dirs, make_config):
    text = "Hello world."
    config_a = make_config(caching=True, speed=1.0)
    config_b = make_config(caching=True, speed=1.5)

    engine.process_chunk_task((0, text, config_a), None)
    engine.process_chunk_task((0, text, config_b), None)

    cache_files = list(isolated_dirs.cache_dir.glob("*_0.wav"))
    assert len(cache_files) == 2


# --- Workstream 2 hardening: compute_cache_key in isolation -----------------

def test_compute_cache_key_is_deterministic_and_sha256():
    h1 = compute_cache_key("Hello.", "af_heart", 1.0, "a")
    h2 = compute_cache_key("Hello.", "af_heart", 1.0, "a")

    assert h1 == h2
    assert len(h1) == 64  # sha256 hex digest, not md5's 32
    assert all(c in "0123456789abcdef" for c in h1)


def test_compute_cache_key_takes_only_what_it_needs():
    # Not a whole config dict - just the inputs that actually determine a
    # segment's content. out_dir/filename/format/normalize/trim/the FX
    # chain/num_threads/etc. never even get a chance to leak into the hash,
    # because the function has nowhere to read them from. `extra` is the one
    # deliberate escape hatch - see test_compute_cache_key_extra_* below.
    import inspect

    params = list(inspect.signature(compute_cache_key).parameters)
    assert params == ["text", "voice", "eff_speed", "lang_code", "engine_id", "engine_version", "extra",
                      "schema_version", "voice_fingerprint_value"]


def test_compute_cache_key_differs_by_each_input():
    base = compute_cache_key("Hello.", "af_heart", 1.0, "a")

    assert compute_cache_key("Goodbye.", "af_heart", 1.0, "a") != base
    assert compute_cache_key("Hello.", "af_bella", 1.0, "a") != base
    assert compute_cache_key("Hello.", "af_heart", 1.5, "a") != base
    assert compute_cache_key("Hello.", "af_heart", 1.0, "b") != base
    assert compute_cache_key("Hello.", "af_heart", 1.0, "a", engine_id="dummy") != base
    assert compute_cache_key("Hello.", "af_heart", 1.0, "a", engine_version="1.2.3") != \
        compute_cache_key("Hello.", "af_heart", 1.0, "a", engine_version="1.2.4")


# --- Workstream 2 hardening: cache invalidation through process_chunk_task --

def test_custom_voice_content_change_invalidates_cache(engine, fake_pipeline, isolated_dirs, make_config):
    """Remixing and re-saving a custom voice under the same name (a real
    workflow - VoiceMixingMixin.mix_voices) must invalidate old cache
    entries for that name, since the name alone no longer identifies what
    was actually generated."""
    voice_path = isolated_dirs.custom_voices / "MyMix.pt"
    voice_path.write_bytes(b"tensor-content-v1")
    resolved = engine.resolve_voice_path("MyMix")

    text = "Hello world."
    config = make_config(caching=True, voice=resolved)

    engine.process_chunk_task((0, text, config), None)
    files_v1 = set(isolated_dirs.cache_dir.glob("*_0.wav"))
    assert len(files_v1) == 1

    # Re-save under the same path/name with different content - and force a
    # different mtime so the in-memory fingerprint cache can't coast on a
    # coarse filesystem timestamp resolution masking the change.
    voice_path.write_bytes(b"tensor-content-v2-longer-and-different")
    future = os.path.getmtime(voice_path) + 5
    os.utime(voice_path, (future, future))

    engine.process_chunk_task((0, text, config), None)
    files_v2 = set(isolated_dirs.cache_dir.glob("*_0.wav"))

    assert len(files_v2) == 2
    assert files_v1 < files_v2  # old entry untouched, a new one was added


def test_engine_id_change_invalidates_cache(engine, fake_pipeline, isolated_dirs, make_config):
    text = "Hello world."
    config_a = make_config(caching=True, engine_id="kokoro")
    config_b = make_config(caching=True, engine_id="some-other-engine")

    engine.process_chunk_task((0, text, config_a), None)
    engine.process_chunk_task((0, text, config_b), None)

    cache_files = list(isolated_dirs.cache_dir.glob("*_0.wav"))
    assert len(cache_files) == 2


def test_engine_version_change_invalidates_cache(engine, fake_pipeline, isolated_dirs, make_config, monkeypatch):
    import kokoro_gui.engine.caching as caching_mod

    text = "Hello world."
    config = make_config(caching=True)

    monkeypatch.setattr(caching_mod, "get_engine_version", lambda engine_id="kokoro": "1.0.0")
    engine.process_chunk_task((0, text, config), None)

    monkeypatch.setattr(caching_mod, "get_engine_version", lambda engine_id="kokoro": "2.0.0")
    engine.process_chunk_task((0, text, config), None)

    cache_files = list(isolated_dirs.cache_dir.glob("*_0.wav"))
    assert len(cache_files) == 2


def test_compute_cache_key_extra_none_matches_no_extra_arg():
    """`extra` is additive - omitting it entirely and passing `extra=None`
    must hash identically, and both must match what the function produced
    before `extra` existed (Kokoro's/Dummy's call sites never pass it)."""
    without_arg = compute_cache_key("Hello.", "af_heart", 1.0, "a")
    with_none = compute_cache_key("Hello.", "af_heart", 1.0, "a", extra=None)
    with_empty = compute_cache_key("Hello.", "af_heart", 1.0, "a", extra={})
    assert without_arg == with_none == with_empty


def test_compute_cache_key_extra_dict_changes_hash():
    """Audio8Engine folds a reference transcript into `extra` so editing the
    transcript for the same reference wav (same name, same content hash)
    still invalidates the cache - see kokoro_gui/engines/audio8_tts.py's
    process_chunk_task."""
    base = compute_cache_key("Hello.", "/refs/alice.wav", 1.0, "English", engine_id="audio8",
                              extra={"ref_transcript": "Hi there."})
    changed = compute_cache_key("Hello.", "/refs/alice.wav", 1.0, "English", engine_id="audio8",
                                 extra={"ref_transcript": "Hi there!"})
    same = compute_cache_key("Hello.", "/refs/alice.wav", 1.0, "English", engine_id="audio8",
                              extra={"ref_transcript": "Hi there."})
    assert base != changed
    assert base == same


def test_schema_version_bump_invalidates_cache(engine, fake_pipeline, isolated_dirs, make_config, monkeypatch):
    import kokoro_gui.engine.caching as caching_mod

    text = "Hello world."
    config = make_config(caching=True)

    engine.process_chunk_task((0, text, config), None)

    monkeypatch.setattr(caching_mod, "CACHE_SCHEMA_VERSION", CACHE_SCHEMA_VERSION + 1)
    engine.process_chunk_task((0, text, config), None)

    cache_files = list(isolated_dirs.cache_dir.glob("*_0.wav"))
    assert len(cache_files) == 2


# --- Audio8Engine: its own hand-rolled caching (kokoro_gui/engines/audio8_tts.py) --
#
# Audio8Engine doesn't use CachingMixin (see that module's docstring - 24000Hz
# hardcoding vs. its own 44100Hz), but still participates in the same
# CACHE_DIR via compute_cache_key directly, with a reference transcript
# folded in through the new `extra` parameter above.

def test_audio8_process_chunk_task_caching_keys_on_transcript(isolated_dirs, tmp_path, monkeypatch):
    """Same reference wav, different transcript (the 'auto-transcript was
    wrong, I fixed it' workflow) must be treated as a cache miss."""
    import numpy as np

    monkeypatch.setattr(audio8_tts, "AUDIO8_REFS_DIR", str(tmp_path / "audio8_refs"))

    wav_path = tmp_path / "ref.wav"
    ref_audio = (0.1 * np.sin(2 * np.pi * 220 * np.arange(1600) / 16000)).astype(np.float32)
    sf.write(str(wav_path), ref_audio, 16000)
    Audio8ReferenceStore.save_reference("Eve", str(wav_path), "Original transcript.")

    engine = Audio8Engine()
    try:
        def _fake_segment(text, ref_wav_path, ref_transcript, speed, lang_code, **kwargs):
            t = np.arange(2200) / 44100
            return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        monkeypatch.setattr(engine, "generate_segment", _fake_segment)

        voice_path = engine.resolve_voice_path("Eve")
        config = {
            "lang_code": "English", "voice": voice_path, "speed": 1.0,
            "filename": "out", "time_id": "1", "out_dir": str(isolated_dirs.out_dir),
            "format": "wav", "caching": True, "apply_fx": False,
        }
        engine.process_chunk_task((0, "Hello there.", config), None)
        first_cache_files = set(isolated_dirs.cache_dir.glob("*_0.wav"))
        assert len(first_cache_files) == 1

        # Re-save the same name with a different transcript (same wav content).
        Audio8ReferenceStore.save_reference("Eve", str(wav_path), "Corrected transcript!")
        engine.process_chunk_task((0, "Hello there.", config), None)
        second_cache_files = set(isolated_dirs.cache_dir.glob("*_0.wav"))

        assert len(second_cache_files) == 2
        assert first_cache_files < second_cache_files
    finally:
        engine.worker.stop()


def test_audio8_process_chunk_task_caching_keys_on_sampling_knobs(isolated_dirs, tmp_path, monkeypatch):
    """Changing a sampling knob (temperature/top_p/top_k/max_new_tokens)
    changes what the model would generate, so it must be a cache miss too -
    same reasoning as the transcript test above, folded into `extra` the
    same way."""
    import numpy as np

    monkeypatch.setattr(audio8_tts, "AUDIO8_REFS_DIR", str(tmp_path / "audio8_refs"))

    wav_path = tmp_path / "ref.wav"
    ref_audio = (0.1 * np.sin(2 * np.pi * 220 * np.arange(1600) / 16000)).astype(np.float32)
    sf.write(str(wav_path), ref_audio, 16000)
    Audio8ReferenceStore.save_reference("Faye", str(wav_path), "Faye's reference line.")

    engine = Audio8Engine()
    try:
        def _fake_segment(text, ref_wav_path, ref_transcript, speed, lang_code, **kwargs):
            t = np.arange(2200) / 44100
            return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        monkeypatch.setattr(engine, "generate_segment", _fake_segment)

        voice_path = engine.resolve_voice_path("Faye")
        config = {
            "lang_code": "English", "voice": voice_path, "speed": 1.0,
            "filename": "out", "time_id": "1", "out_dir": str(isolated_dirs.out_dir),
            "format": "wav", "caching": True, "apply_fx": False, "temperature": 0.8,
        }
        engine.process_chunk_task((0, "Hello there.", config), None)
        first_cache_files = set(isolated_dirs.cache_dir.glob("*_0.wav"))
        assert len(first_cache_files) == 1

        config["temperature"] = 1.2  # only the sampling knob changes
        engine.process_chunk_task((0, "Hello there.", config), None)
        second_cache_files = set(isolated_dirs.cache_dir.glob("*_0.wav"))

        assert len(second_cache_files) == 2
        assert first_cache_files < second_cache_files
    finally:
        engine.worker.stop()


def test_audio8_process_chunk_task_caches_every_segment_in_a_multi_segment_chunk(isolated_dirs, tmp_path, monkeypatch):
    """A chunk that splits into more than one segment (two sentences over
    a five-word target) must
    cache/read *every* segment - not just the first - on both the write and
    the cache-hit path."""
    import numpy as np

    monkeypatch.setattr(audio8_tts, "AUDIO8_REFS_DIR", str(tmp_path / "audio8_refs"))

    wav_path = tmp_path / "ref.wav"
    ref_audio = (0.1 * np.sin(2 * np.pi * 220 * np.arange(1600) / 16000)).astype(np.float32)
    sf.write(str(wav_path), ref_audio, 16000)
    Audio8ReferenceStore.save_reference("Zoe", str(wav_path), "Zoe's reference line.")

    engine = Audio8Engine()
    try:
        def _fake_segment(text, ref_wav_path, ref_transcript, speed, lang_code, **kwargs):
            t = np.arange(2200) / 44100
            return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        monkeypatch.setattr(engine, "generate_segment", _fake_segment)

        voice_path = engine.resolve_voice_path("Zoe")
        config = {
            "lang_code": "English", "voice": voice_path, "speed": 1.0, "segment_target_words": 5,
            "filename": "out", "time_id": "1", "out_dir": str(isolated_dirs.out_dir),
            "format": "wav", "caching": True, "apply_fx": False,
        }
        text = "Segment one is right here. Segment two is right here."

        files = engine.process_chunk_task((0, text, config), None)
        assert len(files) == 2
        cache_files = set(isolated_dirs.cache_dir.glob("*.wav"))
        assert len(cache_files) == 2  # _0.wav and _1.wav

        # Cache hit path must also produce both segments, not just the first.
        def _boom(*a, **k):
            raise AssertionError("generate_segment should not be called on a cache hit")
        monkeypatch.setattr(engine, "generate_segment", _boom)

        files_hit = engine.process_chunk_task((0, text, config), None)
        assert len(files_hit) == 2
    finally:
        engine.worker.stop()


# --- segment_naming: "cache_key" (Claude/old/PLAN_tbaw_bundle.md sections 2.3, 3) ---
#
# Every clip generation runs in this mode: `out_dir` is the cache, the file
# is named by the segment key, `CACHE_DIR` is untouched, and a present file
# is never overwritten - the take bumps instead (TB8).

def _project_config(make_config, project_dir, **overrides):
    return make_config(out_dir=str(project_dir), segment_naming="cache_key", raw_output=True, **overrides)


def test_cache_key_naming_writes_one_file_named_by_the_key_and_nothing_in_cache_dir(
        engine, fake_pipeline, isolated_dirs, make_config, tmp_path):
    from kokoro_gui.engine.caching import segment_key

    project = tmp_path / "audio"
    project.mkdir()
    config = _project_config(make_config, project)

    results = engine.process_chunk_task((0, "Hello world.", config), None)

    key = segment_key("Hello world.", config, engine)
    assert len(results) == 1
    assert results[0]["path"] == os.path.join(str(project), f"{key}_0.wav")
    assert results[0]["cache_key"] == key
    assert results[0]["take"] == 0
    assert results[0]["engine_version"] == engine.engine_version()
    assert results[0]["raw"] is True
    assert sorted(os.listdir(project)) == [f"{key}_0.wav"]
    assert list(isolated_dirs.cache_dir.iterdir()) == []


def test_cache_key_naming_hit_returns_the_present_files_without_a_write(
        engine, fake_pipeline, isolated_dirs, make_config, tmp_path, monkeypatch):
    project = tmp_path / "audio"
    project.mkdir()
    config = _project_config(make_config, project)
    first = engine.process_chunk_task((0, "Hello world.", config), None)
    mtime = os.path.getmtime(first[0]["path"])

    def _boom(lang_code="a"):
        raise AssertionError("pipeline should not be called on a hit")

    monkeypatch.setattr(kokoro_engine, "get_thread_pipeline", _boom)
    second = engine.process_chunk_task((0, "Hello world.", config), None)

    assert [r["path"] for r in second] == [r["path"] for r in first]
    assert os.path.getmtime(second[0]["path"]) == mtime
    assert second[0]["duration"] == pytest.approx(first[0]["duration"], abs=1e-3)


def test_regenerate_bumps_the_take_and_leaves_the_present_file_alone(
        engine, fake_pipeline, isolated_dirs, make_config, tmp_path):
    project = tmp_path / "audio"
    project.mkdir()
    config = _project_config(make_config, project)
    first = engine.process_chunk_task((0, "Hello world.", config), None)
    before = Path(first[0]["path"]).read_bytes()

    second = engine.process_chunk_task((0, "Hello world.", {**config, "regenerate": True}), None)

    assert second[0]["take"] == 1
    assert second[0]["path"] != first[0]["path"]
    assert second[0]["cache_key"] != first[0]["cache_key"]
    assert Path(first[0]["path"]).read_bytes() == before
    assert len(os.listdir(project)) == 2

    # The dirty path for the bumped clip (take 1, no regenerate) is a hit.
    third = engine.process_chunk_task((0, "Hello world.", {**config, "take": 1}), None)
    assert third[0]["path"] == second[0]["path"]
    assert len(os.listdir(project)) == 2


def test_two_identical_clips_in_one_batch_never_clobber_each_other(
        engine, fake_pipeline, isolated_dirs, make_config, tmp_path, monkeypatch):
    """With num_threads=2 both clips see the file absent at the same time.
    The `O_EXCL` reservation makes the second one land on take 1 (or, when
    the first finishes before the second checks, share the file); either
    way nothing writes over a file another clip references."""
    import threading

    project = tmp_path / "audio"
    project.mkdir()
    config = _project_config(make_config, project, num_threads=2)

    gate = threading.Barrier(2, timeout=10)
    real_pipeline = fake_pipeline

    class _SlowPipeline:
        def __call__(self, *args, **kwargs):
            gate.wait()  # both clips are past the hit check before either writes
            yield from real_pipeline(*args, **kwargs)

        lang_code = "a"

    monkeypatch.setattr(kokoro_engine, "get_thread_pipeline", lambda lang_code="a": _SlowPipeline())

    outcomes = asyncio.run(engine.generate_dirty_clips([
        ("clip-a", "Hello world.", config), ("clip-b", "Hello world.", config),
    ]))

    assert all(o["success"] for o in outcomes)
    paths = {o["results"][0]["path"] for o in outcomes}
    takes = sorted(o["results"][0]["take"] for o in outcomes)
    assert takes == [0, 1]
    assert len(paths) == 2
    assert all(os.path.getsize(p) > 100 for p in paths)
    assert not any(f.endswith(".reserved") for f in os.listdir(project))


def test_audio8_cache_key_naming_names_files_by_the_shared_key(isolated_dirs, tmp_path, monkeypatch):
    """Audio8's key folds the transcript in through `cache_key_extra`; the
    file stem is that same key (one function for both, section 2.3)."""
    import numpy as np

    from kokoro_gui.engine.caching import segment_key

    monkeypatch.setattr(audio8_tts, "AUDIO8_REFS_DIR", str(tmp_path / "audio8_refs"))
    wav_path = tmp_path / "ref.wav"
    sf.write(str(wav_path), (0.1 * np.sin(np.arange(1600) / 10)).astype(np.float32), 16000)
    Audio8ReferenceStore.save_reference("Eve", str(wav_path), "Original transcript.")
    project = tmp_path / "audio"
    project.mkdir()

    engine = Audio8Engine()
    try:
        monkeypatch.setattr(engine, "generate_segment",
                            lambda *a, **k: (0.1 * np.sin(np.arange(2200) / 10)).astype(np.float32))
        config = {
            "lang_code": "English", "voice": "Eve", "speed": 1.0,
            "out_dir": str(project), "format": "wav", "segment_naming": "cache_key", "engine_id": "audio8",
        }
        results = engine.process_chunk_task((0, "Hello there.", {**config, "voice": engine.resolve_voice_path("Eve")}), None)
        key = segment_key("Hello there.", config, engine)
        assert os.path.basename(results[0]["path"]) == f"{key}_0.wav"
        assert results[0]["engine_version"] == audio8_tts.TTS_MODEL_ID

        Audio8ReferenceStore.save_reference("Eve", str(wav_path), "Corrected transcript!")
        assert segment_key("Hello there.", config, engine) != key
    finally:
        engine.worker.stop()



# ---------------------------------------------------------------------------
# one file per piece (pieces from kokoro_gui/engine/segmenting.py)
# ---------------------------------------------------------------------------

def test_process_chunk_task_writes_one_file_per_piece_even_when_the_pipeline_splits_one(
        engine, isolated_dirs, make_config, monkeypatch):
    """KPipeline can yield two results for one long piece; they are joined
    so the file count is the predicted count."""
    calls = []

    class SplittingPipeline:
        def __call__(self, text, voice=None, speed=1.0, split_pattern=r"\n+"):
            calls.append((text, split_pattern))
            halves = 2 if text.startswith("Long") else 1
            for _ in range(halves):
                yield text, "", np.full(1200, 0.1, dtype=np.float32)

    monkeypatch.setattr(kokoro_engine, "get_thread_pipeline", lambda lang_code="a": SplittingPipeline())
    config = make_config(segment_target_words=5)
    text = "Short one is here now. Long one is here now. Short two is here now."
    results = engine.process_chunk_task((0, text, config), None)

    assert [r["text"] for r in results] == [
        "Short one is here now.", "Long one is here now.", "Short two is here now.",
    ]
    assert [split for _t, split in calls] == [None, None, None]
    assert sf.info(results[1]["path"]).frames == 2400
    assert sf.info(results[0]["path"]).frames == 1200


# ---------------------------------------------------------------------------
# word timings, onset and tail (phase 2, C1)
# ---------------------------------------------------------------------------

def test_process_chunk_task_offsets_token_times_of_later_results_in_a_piece(
        engine, isolated_dirs, make_config, monkeypatch):
    from kokoro_gui.engine.wordtiming import TimedResult, TimedToken

    class TokenPipeline:
        def __call__(self, text, voice=None, speed=1.0, split_pattern=r"\n+"):
            # Two results for one piece: 0.05s each at 24 kHz.
            yield TimedResult(text, "", np.full(1200, 0.1, dtype=np.float32),
                              [TimedToken("first", 0.0, 0.02), TimedToken(",", 0.02, 0.03)])
            yield TimedResult(text, "", np.full(1200, 0.1, dtype=np.float32),
                              [TimedToken("second", 0.01, 0.04), TimedToken("gap", None, None)])

    monkeypatch.setattr(kokoro_engine, "get_thread_pipeline", lambda lang_code="a": TokenPipeline())
    results = engine.process_chunk_task((0, "First, second.", make_config()), None)

    assert results[0]["words"] == [["first", 0.0, 0.02], ["second", 0.06, 0.09]]


def test_process_chunk_task_measures_onset_and_tail_from_the_raw_audio(
        engine, isolated_dirs, make_config, monkeypatch):
    audio = np.zeros(2400, dtype=np.float32)
    audio[240:2160] = 0.5  # 0.01s of silence each side at 24 kHz

    class PaddedPipeline:
        def __call__(self, text, voice=None, speed=1.0, split_pattern=r"\n+"):
            yield text, "", audio

    monkeypatch.setattr(kokoro_engine, "get_thread_pipeline", lambda lang_code="a": PaddedPipeline())
    result = engine.process_chunk_task((0, "Padded.", make_config(trim_silence=True)), None)[0]

    assert result["onset_s"] == pytest.approx(0.01)
    assert result["tail_s"] == pytest.approx(0.01)
    assert result["words"] == []


def test_cache_key_hit_measures_onset_and_tail_from_the_file(engine, isolated_dirs, make_config, fake_pipeline,
                                                             tmp_path):
    config = make_config(segment_naming="cache_key", out_dir=str(tmp_path / "gen"))
    os.makedirs(config["out_dir"], exist_ok=True)
    first = engine.process_chunk_task((0, "Hello again.", config), None)[0]
    hit = engine.process_chunk_task((0, "Hello again.", config), None)[0]

    assert hit["path"] == first["path"]
    assert hit["onset_s"] == pytest.approx(first["onset_s"], abs=1e-4)
    assert hit["tail_s"] == pytest.approx(first["tail_s"], abs=1e-4)


# -- headless (Claude/PLAN_headless_cli_mcp.md, H6) ----------------------------------


def test_a_headless_update_of_one_paragraph_in_three_is_one_model_call(isolated_dirs, tmp_path, monkeypatch):
    from kokoro_gui.engines.dummy import DummyModel
    from kokoro_gui.headless.render import render_script

    spoken = []
    real = DummyModel.synthesize

    def synthesize(self, text, *args):
        spoken.append(text)
        return real(self, text, *args)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(DummyModel, "synthesize", synthesize)
    first = render_script("One.\n\nTwo.\n\nThree.", engine="dummy")
    assert (first.regenerated, spoken) == (3, ["One.", "Two.", "Three."])
    again = render_script("One.\n\nTwo, but longer.\n\nThree.", engine="dummy", update=first.project_path)
    assert (again.clips, again.regenerated, spoken[3:]) == (3, 1, ["Two, but longer."])
    assert [w["word"] for w in again.words] == ["One.", "Two,", "but", "longer.", "Three."]


def test_a_headless_phrase_spoken_twice_is_one_model_call_and_keeps_its_words(isolated_dirs, tmp_path, monkeypatch):
    from kokoro_gui.engines.dummy import DummyModel
    from kokoro_gui.headless.speak import speak

    spoken = []
    real = DummyModel.synthesize

    def synthesize(self, text, *args):
        spoken.append(text)
        return real(self, text, *args)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(DummyModel, "synthesize", synthesize)
    first = speak("Hello there.", engine="dummy")
    again = speak("Hello there.", engine="dummy")
    other = speak("Hello there.", engine="dummy", speed=1.5)
    assert spoken == ["Hello there."] * 2
    assert (first.cached, again.cached, other.cached) == (False, True, False)
    assert again.words == first.words and len(first.words) == 2
    assert again.duration_s == first.duration_s and again.path != first.path
