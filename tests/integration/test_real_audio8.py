"""Opt-in: real Audio8 speech, checked by transcribing it with Whisper.

    python -m pytest -m integration tests/integration/test_real_audio8.py -s

Run it after any change to torch, transformers or kokoro_gui/vendor/arktts. A model that loads wrong still
returns audio and raises nothing; it just speaks gibberish, which only listening finds. Kokoro makes the
reference voice, so no recording is needed. Downloads about 5 GB the first time (Kokoro, Audio8 TTS and ASR,
Whisper) and takes a minute or two on a CPU.
"""
import re

import numpy as np
import pytest
import soundfile as sf

pytestmark = pytest.mark.integration

REFERENCE = "Good morning everyone. I would like to welcome you to the city library, where the reading room opens at nine."
# Two sentences: Audio8 ASR can return an empty string for a recording of a few seconds.
SPOKEN = ("The quick brown fox jumps over the lazy dog, and then it runs home. "
          "By the time it gets there, the rain has stopped and the moon is out.")


def _words(text):
    return re.findall(r"[a-z']+", text.lower())


def _share_heard(expected, heard):
    heard = _words(heard)
    return sum(word in heard for word in _words(expected)) / len(_words(expected))


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    from kokoro import KPipeline

    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cpu")
    audio = np.concatenate([np.asarray(result.audio) for result in pipeline(REFERENCE, voice="af_heart")])
    path = tmp_path_factory.mktemp("audio8") / "reference.wav"
    sf.write(str(path), audio, 24000)
    return str(path)


def test_audio8_says_what_it_was_given(reference, timestamped_output_dir, monkeypatch, tmp_path):
    import torch

    from kokoro_gui.engine import asr
    from kokoro_gui.engines import audio8_tts

    monkeypatch.setattr(audio8_tts, "AUDIO8_REFS_DIR", str(tmp_path / "refs"))
    engine = audio8_tts.Audio8Engine()
    try:
        torch.manual_seed(0)
        audio = engine.generate_segment(
            SPOKEN, reference, REFERENCE, 1.0, "English",
            sampling={"max_new_tokens": 400, "temperature": 0.8, "top_p": 0.95, "top_k": 50})
    finally:
        engine.worker.stop()
    timestamped_output_dir.mkdir(parents=True, exist_ok=True)
    path = timestamped_output_dir / "audio8.wav"
    sf.write(str(path), audio, audio8_tts.SAMPLE_RATE)

    for listener in ("whisper", "audio8"):
        heard = asr.transcribe_wav(str(path), engine=listener)
        print(f"\n{listener} heard: {heard}")
        assert _share_heard(SPOKEN, heard) >= 0.8, f"{listener} heard {heard!r} in {path}"
