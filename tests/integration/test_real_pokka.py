"""Opt-in: real Pokka speech, checked by transcribing it with Whisper.

    python -m pytest -m integration tests/integration/test_real_pokka.py -s

One test speaks with a built-in voice. The other clones two Kokoro voices, so no recording is needed, and checks
the pitch as well as the words: a clone that fell back to one default voice would still say the right words.
Downloads about 2.5 GB the first time (Pokka, Kokoro, Whisper).
"""
import re

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("pokka")
pytestmark = pytest.mark.integration

REFERENCE = "Good morning everyone. I would like to welcome you to the city library, where the reading room opens at nine."
SPOKEN = ("The quick brown fox jumps over the lazy dog, and then it runs home. "
          "By the time it gets there, the rain has stopped and the moon is out.")


def _words(text):
    return re.findall(r"[a-z']+", text.lower())


def _word_error_rate(expected, heard):
    expected, heard = _words(expected), _words(heard)
    row = list(range(len(heard) + 1))
    for i, word in enumerate(expected, 1):
        last, row[0] = row[0], i
        for j, other in enumerate(heard, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (word != other))
    return row[-1] / len(expected)


def _median_pitch(path):
    import librosa

    audio, rate = librosa.load(path, sr=16000)
    pitch, _voiced, _p = librosa.pyin(audio, fmin=60, fmax=400, sr=rate)
    return float(np.nanmedian(pitch))


@pytest.fixture
def backend(isolated_dirs):
    from kokoro_gui.engines.pokka import PokkaBackendAdapter

    backend = PokkaBackendAdapter()
    yield backend
    backend.engine.worker.stop()


def _speak(backend, voice, folder):
    """One clip through the engine's normal path. Returns its file, after Whisper has checked it."""
    from kokoro_gui.engine import asr

    folder.mkdir(parents=True, exist_ok=True)
    config = {"voice": voice, "speed": 1.0, "lang_code": "en", "out_dir": str(folder), "segment_naming": "cache_key",
              "engine_id": "pokka"}
    assert backend.ensure_ready("en", "auto").result(120)
    segment, = backend.generate_clip((0, SPOKEN, config)).result(120)
    heard = asr.transcribe_wav(segment["path"])
    rate = _word_error_rate(SPOKEN, heard)
    print(f"\n{voice}: {segment['duration']:.1f} s, word error rate {rate:.1%}, in {segment['path']}\n  heard: {heard}")
    assert rate <= 0.1
    assert len(segment["words"]) == len(_words(SPOKEN))
    assert segment["words"][-1][2] <= segment["duration"] + 0.1
    return segment["path"]


def test_a_built_in_voice_says_what_it_was_given(backend, timestamped_output_dir):
    _speak(backend, "en-us-f", timestamped_output_dir)


def test_clones_of_two_kokoro_voices_keep_their_words_and_their_pitch(backend, timestamped_output_dir, tmp_path):
    from kokoro import KPipeline

    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cpu")
    for kokoro_voice in ("af_heart", "am_michael"):
        wav = tmp_path / f"{kokoro_voice}.wav"
        sf.write(str(wav), np.concatenate([np.asarray(r.audio) for r in pipeline(REFERENCE, voice=kokoro_voice)]), 24000)
        backend.voice_store.save_reference(kokoro_voice, str(wav), "")
        clone = _speak(backend, kokoro_voice, timestamped_output_dir)
        original, cloned = _median_pitch(str(wav)), _median_pitch(clone)
        print(f"  median pitch: {kokoro_voice} {original:.0f} Hz, its clone {cloned:.0f} Hz")
        assert cloned == pytest.approx(original, rel=0.2)
