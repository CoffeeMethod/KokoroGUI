"""Pokka's voices, References, speed and takes on a fake model, without downloads."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

from kokoro_gui.engine.caching import segment_key
from kokoro_gui.engine.runner import EngineRunner
from kokoro_gui.engines import pokka

SECOND = 24000


def _spoken(hit_cap=False):
    return (np.full(SECOND, 0.1, dtype=np.float32),
            {"chunks": [{"hit_cap": hit_cap}],
             "words": [{"word": "Hello", "start_s": 0.2, "end_s": 0.6}, {"word": "there", "start_s": 0.6, "end_s": 0.9}]})


@pytest.fixture
def fake():
    return SimpleNamespace(generate=MagicMock(return_value=_spoken()),
                           encode_voice=MagicMock(return_value=np.zeros((125, 32), dtype=np.float32)))


@pytest.fixture
def model(fake, isolated_dirs):
    return pokka.PokkaModel(loader=MagicMock(return_value=fake))


@pytest.fixture
def backend(model):
    engine = EngineRunner(model)
    yield pokka.PokkaBackendAdapter(engine=engine)
    engine.worker.stop()


@pytest.fixture
def reference(tmp_path):
    path = tmp_path / "ref.wav"
    sf.write(str(path), np.full(40 * 8000, 0.1, dtype=np.float32), 8000)
    return str(path)


def test_a_built_in_voice_gets_its_own_accent_in_english_only(model, fake):
    model.synthesize("Hello there.", "en-gb-m", 1.0, "en", {})
    assert fake.generate.call_args.kwargs["voice"] == "en-gb-m"
    assert fake.generate.call_args.kwargs["variety"] == "en-GB"
    model.synthesize("Bonjour.", "en-gb-m", 1.0, "fr", {})
    assert fake.generate.call_args.kwargs["lang"] == "fr"
    assert fake.generate.call_args.kwargs["variety"] is None


def test_a_reference_is_encoded_once_and_read_up_to_its_limit(model, fake, reference):
    model.synthesize("Hello there.", reference, 1.0, "en", {})
    model.synthesize("Again.", reference, 1.0, "en", {})
    fake.encode_voice.assert_called_once()
    audio, = fake.encode_voice.call_args.args
    assert len(audio) == pokka.MAX_REFERENCE_S * 8000 and fake.encode_voice.call_args.kwargs == {"sample_rate": 8000}
    assert fake.generate.call_args.kwargs["voice"].shape == (125, 32)

    sf.write(reference, np.full(4 * 8000, 0.2, dtype=np.float32), 8000)  # same name, another recording
    model.synthesize("Hello there.", reference, 1.0, "en", {})
    assert fake.encode_voice.call_count == 2


def test_speed_stretches_the_audio_and_the_word_times(model):
    plain = model.synthesize("Hello there.", "en-us-f", 1.0, "en", {})
    fast = model.synthesize("Hello there.", "en-us-f", 2.0, "en", {})
    assert len(plain.audio) == SECOND and plain.words == [["Hello", 0.2, 0.6], ["there", 0.6, 0.9]]
    assert fast.audio.dtype == np.float32 and len(fast.audio) == pytest.approx(SECOND / 2, rel=0.02)
    assert fast.words == [["Hello", 0.1, 0.3], ["there", 0.3, 0.45]]


def test_a_regenerate_reads_with_another_seed(model, fake):
    for params in ({}, {}, {"regenerate": True}):
        model.synthesize("Hello there.", "en-us-f", 1.0, "en", params)
    first, second, regenerated = (call.kwargs["seed"] for call in fake.generate.call_args_list)
    assert first == second == pokka.DEFAULT_SEED != regenerated


def test_a_cut_off_piece_is_tried_again(model, fake):
    fake.generate.side_effect = [_spoken(hit_cap=True), _spoken()]
    model.synthesize("Hello there.", "en-us-f", 1.0, "en", {})
    assert [call.kwargs["seed"] for call in fake.generate.call_args_list] == [470, 471]


def test_an_unknown_voice_is_named_and_empty_text_loads_nothing(model):
    assert model.synthesize("  ", "en-us-f", 1.0, "en", {}).audio.size == 0
    model._loader.assert_not_called()
    with pytest.raises(ValueError, match="no voice named gone"):
        model.synthesize("Hello.", "gone", 1.0, "en", {})


def test_only_another_device_loads_the_model_again(model):
    model.load("en", "cuda")
    model.load("fr")
    model.synthesize("Hello.", "en-us-f", 1.0, "en", {})
    assert [call.args for call in model._loader.call_args_list] == [("cuda",)]
    model.load("en", "cpu")
    assert model._loader.call_args.args == ("cpu",)


def test_saved_references_are_listed_after_the_built_in_voices_and_bundled(backend, reference):
    pokka.PokkaReferenceStore.save_reference("Narrator", reference, "")
    voices = [v.id for v in backend.get_voices("fr")]
    assert voices == ["fr", "Narrator"]
    assert len(backend.get_voices(None)) == len(pokka.VOICES) + 1
    assets, _meta = backend.collect_project_assets({"Narrator", "en-us-f"})
    assert sorted(a.bundle_path for a in assets) == ["engines/pokka/refs/Narrator.txt", "engines/pokka/refs/Narrator.wav"]


def test_the_key_follows_the_temperature_and_the_reference(backend, reference):
    saved = pokka.PokkaReferenceStore.save_reference("Narrator", reference, "")
    config = {"voice": "Narrator", "speed": 1.0, "lang_code": "en"}
    first = segment_key("Hello.", config, backend)
    assert segment_key("Hello.", {**config, "temperature": pokka.DEFAULT_TEMPERATURE}, backend) == first
    assert segment_key("Hello.", {**config, "temperature": 0.6}, backend) != first
    sf.write(saved, np.zeros(8000, dtype=np.float32), 8000)
    assert segment_key("Hello.", config, backend) != first


@pytest.mark.parametrize("version, reason", [((3, 11), "Python 3.12"), ((3, 12), "requirements-pokka.txt")])
def test_without_the_package_the_reason_says_what_to_do(monkeypatch, version, reason):
    monkeypatch.setattr(pokka.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(pokka.sys, "version_info", version)
    assert reason in pokka.missing_reason()
