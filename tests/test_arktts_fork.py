"""KokoroGUI's fork of the Audio8 TTS code (kokoro_gui/vendor/arktts), on a tiny
random model. The audio codec has fixed, full-size layers, so it is only looked
at on the meta device; tests/integration/test_real_audio8.py runs the real one."""
import json
import re
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from kokoro_gui.vendor.arktts import loading
from kokoro_gui.vendor.arktts.codec import ArkttsCodec
from kokoro_gui.vendor.arktts.configuration import ArkttsConfig
from kokoro_gui.vendor.arktts.modeling import ArkttsModel, _filter_scores
from kokoro_gui.vendor.arktts.processing import ArkttsProcessor

ROOT = Path(__file__).resolve().parent.parent

TINY = dict(
    vocab_size=64, dim=16, n_layer=2, n_head=4, n_local_heads=2, head_dim=4, intermediate_size=32, max_seq_len=48,
    codebook_size=16, num_codebooks=3, semantic_begin_id=40, semantic_end_id=55, n_fast_layer=1, fast_dim=16,
    fast_n_head=4, fast_n_local_heads=2, fast_head_dim=4, fast_intermediate_size=32, eos_token_id=2, pad_token_id=0,
)


@pytest.fixture
def config():
    return ArkttsConfig(**TINY)


@pytest.fixture
def model(config):
    torch.manual_seed(0)
    return ArkttsModel(config).eval()


@pytest.fixture
def tokenizer():
    tokenizer = Tokenizer(WordLevel({"[UNK]": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    return tokenizer


def _generate(model, seed=0, **kwargs):
    prefix, suffix = torch.tensor([[3, 4, 5]]), torch.tensor([[6, 7]])
    generator = torch.Generator().manual_seed(seed)
    return model.generate(prefix, suffix, generator=generator, **{"max_new_tokens": 5, "top_k": 10, **kwargs})


# -- loading ----------------------------------------------------------------------

@pytest.fixture
def weights(tmp_path, monkeypatch, config, model, tokenizer):
    """A folder with a tiny model's files, in place of the hub."""
    (tmp_path / "config.json").write_text(json.dumps({**TINY, "model_type": "arktts", "dropout": 0.0}))
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    state = {name: tensor.to(torch.bfloat16).contiguous() for name, tensor in model.state_dict().items()}
    save_file(state, str(tmp_path / "model.safetensors"))
    monkeypatch.setattr(loading, "_fetch", lambda filename: str(tmp_path / filename))
    monkeypatch.setattr(loading, "_load_codec", lambda _config: torch.nn.Linear(1, 1))
    return tmp_path, state


def test_a_loaded_model_has_real_position_tables(weights, config):
    """transformers 5 left them at zero, which raised nothing and made the speech gibberish."""
    model, _processor = loading.load_model()
    for table, length, dim in ((model.freqs_cis, config.max_seq_len, config.head_dim),
                               (model.fast_freqs_cis, config.num_codebooks, config.fast_head_dim)):
        assert table.shape == (length, dim // 2, 2)
        angle = torch.arange(length).float()  # the first pair turns by one radian per position
        expected = torch.stack((angle.cos(), angle.sin()), dim=-1)
        assert torch.allclose(table[:, 0].float(), expected, atol=1e-2)


def test_load_model_reads_the_weights_as_float32(weights):
    model, processor = loading.load_model()
    assert isinstance(processor, ArkttsProcessor) and not model.training
    for name, tensor in model.state_dict().items():
        if not name.startswith("codec."):
            assert tensor.dtype == torch.float32 and torch.equal(tensor, weights[1][name].float())


@pytest.mark.parametrize("change", ["missing", "unexpected"])
def test_weights_that_do_not_match_the_code_fail_to_load(weights, change):
    folder, state = weights
    if change == "missing":
        state.pop("norm.weight")
    else:
        state["extra.weight"] = torch.zeros(1)
    save_file(state, str(folder / "model.safetensors"))
    with pytest.raises(RuntimeError, match="norm.weight|extra.weight"):
        loading.load_model()


def test_every_download_is_pinned(monkeypatch):
    """`codec.pth` used to come from the repo's main branch whatever revision was asked for."""
    asked = []
    monkeypatch.setattr(loading, "try_to_load_from_cache", lambda *a, **k: None)
    monkeypatch.setattr(loading, "hf_hub_download", lambda repo, name, revision: asked.append((repo, name, revision)))
    loading._fetch("codec.pth")
    assert asked == [(loading.REPO_ID, "codec.pth", loading.REVISION)]
    assert all(re.fullmatch("[0-9a-f]{40}", revision) for _repo, revision in loading.CACHED_SOURCES)


def test_a_copy_downloaded_under_the_old_name_is_used(monkeypatch):
    old = loading.CACHED_SOURCES[-1]
    monkeypatch.setattr(loading, "try_to_load_from_cache",
                        lambda repo, name, revision: f"cached/{name}" if (repo, revision) == old else None)
    monkeypatch.setattr(loading, "hf_hub_download", lambda *a, **k: pytest.fail("downloaded"))
    assert loading._fetch("model.safetensors") == "cached/model.safetensors"


def test_no_model_repo_can_run_code_here():
    for path in [ROOT / "kokoro_engine.py", *(ROOT / "kokoro_gui").rglob("*.py")]:
        assert not re.search(r"trust_remote_code\s*=\s*True", path.read_text(encoding="utf-8")), path


# -- generating -------------------------------------------------------------------

def test_generate_returns_codes_in_range_and_repeats_with_a_seed(model, config):
    codes = _generate(model)
    assert codes.shape[:2] == (1, config.num_codebooks) and 0 < codes.shape[2] <= 5
    assert codes.min() >= 0 and codes.max() < config.codebook_size
    assert torch.equal(codes, _generate(model))


def test_generate_stops_at_the_end_token(model, config, monkeypatch):
    tokens = iter([41, 42, config.eos_token_id])
    monkeypatch.setattr(model, "_sample_semantic", lambda *a, **k: torch.tensor([next(tokens)]))
    codes = _generate(model)
    assert codes[0, 0].tolist() == [1, 2]


def test_generate_stops_at_the_models_length(model, config, monkeypatch):
    monkeypatch.setattr(model, "_sample_semantic", lambda *a, **k: torch.tensor([41]))
    assert _generate(model, max_new_tokens=1000).shape[2] == config.max_seq_len - 5
    with pytest.raises(ValueError, match="Prompt length"):
        model.generate(torch.ones((1, config.max_seq_len), dtype=torch.long), torch.ones((1, 1), dtype=torch.long))


def test_cached_steps_match_reading_the_whole_text_at_once(model, config):
    """The key and value cache changes the speed and not the scores."""
    from kokoro_gui.vendor.arktts.modeling import ArkttsKVCache

    def caches():
        return [ArkttsKVCache(1, config.max_seq_len, config.n_local_heads, config.head_dim, model.embeddings.weight)
                for _ in model.layers]

    ids = torch.zeros((1, config.num_codebooks + 1, 6), dtype=torch.long)
    ids[0, 0] = torch.tensor([3, 4, 41, 42, 5, 6])
    ids[0, 1:, 2:4] = torch.tensor([[1, 2], [3, 4], [5, 6]])
    with torch.inference_mode():
        positions = torch.arange(6)
        whole, _ = model._slow_step(ids, positions, positions[None], torch.ones((1, 6)), caches())
        kept = caches()
        model._slow_step(ids[..., :5], positions[:5], positions[None, :5], torch.ones((1, 5)), kept)
        stepped, _ = model._slow_step(ids[..., 5:], positions[5:], positions[None, 5:], torch.ones((1, 6)), kept)
    assert torch.allclose(whole, stepped, atol=1e-5)


def test_the_reference_goes_between_the_two_halves_of_the_prompt(model, config):
    codes = torch.tensor([[[1, 2], [3, 4], [5, 6]]])
    prompt = model._prepare_prompt(torch.tensor([[7, 8]]), torch.tensor([[9]]), codes)
    begin = config.semantic_begin_id
    assert prompt[0].tolist() == [[7, 8, begin + 1, begin + 2, 9], [0, 0, 1, 2, 0], [0, 0, 3, 4, 0], [0, 0, 5, 6, 0]]


@pytest.mark.parametrize("bad", [{"temperature": 0}, {"top_k": 0}, {"top_p": 0.0}, {"top_p": 1.5},
                                 {"max_new_tokens": 0}])
def test_generate_refuses_settings_it_cannot_use(model, bad):
    with pytest.raises(ValueError):
        _generate(model, **bad)


def test_filter_scores():
    scores = torch.tensor([[1.0, 4.0, 2.0, 3.0]])
    kept = _filter_scores(scores, 2, 1.0, 0.5)
    assert kept.tolist() == [[float("-inf"), 8.0, float("-inf"), 6.0]]
    assert torch.isfinite(_filter_scores(scores, 4, 0.01, 1.0)).sum() == 1  # the best one always stays


def test_nothing_generated_decodes_to_no_sound(model, config):
    waveforms, lengths = model.decode_audio(torch.zeros((1, config.num_codebooks, 0), dtype=torch.long))
    assert waveforms.shape == (1, 0) and lengths.tolist() == [0]


def test_the_codec_builds():
    with torch.device("meta"):
        codec = ArkttsCodec(ArkttsConfig())
    assert codec.quantizer.semantic_quantizer.quantizers[0].codebook.weight.shape == (4096, 8)


# -- the processor ----------------------------------------------------------------

def test_processor_reads_and_resamples_a_stereo_reference(tokenizer, config, tmp_path):
    path = tmp_path / "ref.wav"
    sf.write(str(path), np.full((2205, 2), 0.25, dtype=np.float32), 22050)
    inputs = ArkttsProcessor(tokenizer, config)(text="hi", reference_audio=str(path), reference_text="there")
    assert inputs["reference_audio_values"].shape == (1, 1, 4410)
    assert inputs["reference_audio_lengths"].tolist() == [4410]


def test_processor_reads_saved_codes(tokenizer, config, tmp_path):
    path = tmp_path / "codes.npy"
    np.save(path, np.ones((config.num_codebooks, 4), dtype=np.int64))
    inputs = ArkttsProcessor(tokenizer, config)(text="hi", reference_codes=str(path), reference_text="there")
    assert inputs["reference_codes"].shape == (1, config.num_codebooks, 4)


def test_processor_never_unpickles_codes(tokenizer, config, tmp_path):
    path = tmp_path / "codes.npy"
    np.save(path, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError, match="allow_pickle"):
        ArkttsProcessor(tokenizer, config)(text="hi", reference_codes=str(path), reference_text="there")


@pytest.mark.parametrize("codes", [np.zeros((2, 4)), np.zeros((3, 0)), np.full((3, 4), 16), np.full((3, 4), -1)])
def test_processor_refuses_codes_the_model_cannot_have(tokenizer, config, codes):
    with pytest.raises(ValueError, match="reference codes"):
        ArkttsProcessor(tokenizer, config)(text="hi", reference_codes=codes, reference_text="there")


def test_processor_needs_text_and_a_transcript(tokenizer, config):
    processor = ArkttsProcessor(tokenizer, config)
    with pytest.raises(ValueError, match="text must not be empty"):
        processor(text="  \n ")
    with pytest.raises(ValueError, match="reference_text is required"):
        processor(text="hi", reference_codes=np.zeros((3, 4)))
