"""kokoro_gui/engine/audio8_asr.py on a tiny random model with the real file's tensor names."""
import re

import numpy as np
import pytest
import soundfile as sf
import torch
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from kokoro_gui.engine import audio8_asr
from kokoro_gui.engine.audio8_asr import AUDIO_TOKEN, Audio8Recognizer

TOKENS = ("<|end|>", AUDIO_TOKEN, "<|user|>", "<|begin_of_audio|>", "<|end_of_audio|>", "<|assistant|>")
CONFIG = {
    "vocab_size": 32, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
    "num_key_value_heads": 2, "hidden_act": "silu", "max_position_embeddings": 256, "rms_norm_eps": 1e-6,
    "tie_word_embeddings": True, "bos_token_id": 1, "eos_token_id": 1, "pad_token_id": 1, "rope_theta": 5000.0,
    "audio_token_id": 2, "merge_factor": 4, "qwen3_asr_mlp_tower_layers": 1,
    "qwen3_asr_audio_config": {
        "num_mel_bins": 16, "encoder_layers": 1, "encoder_attention_heads": 2, "encoder_ffn_dim": 16, "d_model": 8,
        "output_dim": 12, "n_window": 50, "n_window_infer": 800, "downsample_hidden_size": 4,
        "activation_function": "gelu",
    },
}


def _linear(state, name, inputs, outputs, bias=True):
    state[f"{name}.weight"] = torch.randn(outputs, inputs) * 0.1
    if bias:
        state[f"{name}.bias"] = torch.zeros(outputs)


def _norm(state, name, size):
    state[f"{name}.weight"], state[f"{name}.bias"] = torch.ones(size), torch.zeros(size)


@pytest.fixture
def state():
    torch.manual_seed(0)
    state = {}
    for name, channels in (("conv2d1", 1), ("conv2d2", 4), ("conv2d3", 4)):
        state[f"audio_encoder.{name}.weight"] = torch.randn(4, channels, 3, 3) * 0.1
        state[f"audio_encoder.{name}.bias"] = torch.zeros(4)
    _linear(state, "audio_encoder.conv_out", 8, 8, bias=False)
    layer = "audio_encoder.layers.0"
    for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        _linear(state, f"{layer}.self_attn.{name}", 8, 8)
    _linear(state, f"{layer}.fc1", 8, 16)
    _linear(state, f"{layer}.fc2", 16, 8)
    for name in (f"{layer}.self_attn_layer_norm", f"{layer}.final_layer_norm", "audio_encoder.ln_post"):
        _norm(state, name, 8)
    _linear(state, "audio_encoder.proj1", 8, 8)
    _linear(state, "audio_encoder.proj2", 8, 12)
    _linear(state, "audio_mlp_tower.layers.0.fc1", 12, 48)
    _linear(state, "audio_mlp_tower.layers.0.fc2", 48, 12)
    for name in ("audio_mlp_tower.layers.0.norm", "audio_mlp_tower.final_norm", "audio_projector.0"):
        _norm(state, name, 12)
    _linear(state, "audio_projector.1", 12, 16)
    model = "language_model.model"
    state[f"{model}.embed_tokens.weight"] = torch.randn(32, 16) * 0.1
    for name in ("q_proj", "k_proj", "v_proj"):
        _linear(state, f"{model}.layers.0.self_attn.{name}", 16, 16)
    _linear(state, f"{model}.layers.0.self_attn.o_proj", 16, 16, bias=False)
    for name, inputs, outputs in (("gate_proj", 16, 32), ("up_proj", 16, 32), ("down_proj", 32, 16)):
        _linear(state, f"{model}.layers.0.mlp.{name}", inputs, outputs, bias=False)
    for name in ("layers.0.input_layernorm", "layers.0.post_attention_layernorm", "norm"):
        state[f"{model}.{name}.weight"] = torch.ones(16)
    return {name: tensor.to(torch.bfloat16) for name, tensor in state.items()}


@pytest.fixture
def tokenizer():
    vocabulary = {"[UNK]": 0, **{token: i + 1 for i, token in enumerate(TOKENS)}}
    vocabulary.update({f"w{i}": i for i in range(len(vocabulary), 32)})
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.add_special_tokens([AddedToken(token, special=True) for token in TOKENS])
    return tokenizer


@pytest.fixture
def recognizer(state, tokenizer):
    return Audio8Recognizer(CONFIG, tokenizer, state)


def _wav(path, seconds, rate=16000, channels=1):
    noise = np.random.default_rng(0).normal(0, 0.1, (int(seconds * rate), channels)).astype(np.float32)
    sf.write(str(path), noise, rate)
    return str(path)


def test_the_position_tables_and_the_rope_base_are_set(recognizer):
    """Neither is in the weights file, and a wrong one fails silently."""
    table = recognizer.encoder.positional_embedding.positional_embedding
    assert table[0].tolist() == [0.0] * 4 + [1.0] * 4 and table[1:].abs().sum() > 0
    frequencies = recognizer.language.model.rotary_emb.inv_freq
    assert torch.allclose(frequencies, 5000.0 ** (-torch.arange(0, 8, 2).float() / 8))


def test_the_output_layer_is_the_embedding(recognizer):
    assert torch.equal(recognizer.language.lm_head.weight, recognizer.language.get_input_embeddings().weight)


@pytest.mark.parametrize("name", ["audio_encoder.ln_post.weight", "audio_projector.1.bias",
                                  "language_model.model.norm.weight"])
def test_a_missing_tensor_fails_to_load(state, tokenizer, name):
    del state[name]
    with pytest.raises(RuntimeError, match="Missing key"):
        Audio8Recognizer(CONFIG, tokenizer, state)


def test_an_unknown_tensor_fails_to_load(state, tokenizer):
    state["surprise.weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="surprise.weight"):
        Audio8Recognizer(CONFIG, tokenizer, state)


@pytest.mark.parametrize("seconds", [0.3, 1.0, 2.35, 31.0])
def test_the_whole_recording_becomes_tokens(recognizer, seconds):
    """12.5 a second. The model's own code dropped what came after 30 seconds."""
    samples = np.zeros(int(seconds * 16000), dtype=np.float32)
    seen = []
    encode = recognizer.encoder.forward
    recognizer.encoder.forward = lambda mel, input_features_mask: (
        seen.append(int(input_features_mask.sum())) or encode(mel, input_features_mask))
    audio = recognizer._embed_audio(samples)
    frames = len(samples) // 160
    assert seen == [frames]
    assert audio.shape == ((frames + 1) // 2 // 4, 16)


def test_transcribe_returns_words(recognizer, tmp_path):
    text = recognizer.transcribe(_wav(tmp_path / "a.wav", 0.5, rate=22050, channels=2), max_new_tokens=4)
    assert isinstance(text, str) and "<|" not in text and len(text.split()) <= 4


def test_an_empty_recording_is_refused(recognizer, tmp_path):
    with pytest.raises(ValueError, match="empty"):
        recognizer.transcribe(_wav(tmp_path / "a.wav", 0))


def test_every_download_is_pinned(monkeypatch):
    asked = []
    monkeypatch.setattr(audio8_asr, "try_to_load_from_cache", lambda *a, **k: None)
    monkeypatch.setattr(audio8_asr, "hf_hub_download", lambda repo, name, revision: asked.append((repo, revision)))
    audio8_asr._fetch("config.json")
    assert asked == [(audio8_asr.REPO_ID, audio8_asr.REVISION)]
    assert re.fullmatch("[0-9a-f]{40}", audio8_asr.REVISION)
