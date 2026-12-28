"""Runs the Audio8-ASR-0.1B weights with classes transformers ships, and no code from the model's repo.

The model is Qwen3-ASR's audio encoder, a small MLP and a Qwen2 language model. The repo's own Python is
CC-BY-NC-4.0 like its weights and this project is Apache-2.0, so none of it is copied here: the encoder and
the language model come from transformers (Apache-2.0) and the rest is written for this app from the shapes in
the weights file. The weights stay non-commercial.

Each part is built directly and filled with a strict `load_state_dict`, not with `from_pretrained`: transformers 5
builds a model without values and leaves whatever the weights file lacks to the model's own code.

Imports torch and transformers at the top; `engine/asr.py` imports this module only when it loads the model.
"""
from __future__ import annotations

import json

import librosa
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM, WhisperFeatureExtractor
from transformers.models.qwen3_asr.configuration_qwen3_asr import Qwen3ASREncoderConfig
from transformers.models.qwen3_asr.modeling_qwen3_asr import Qwen3ASREncoder

# The organization renamed itself from Audio8 to Edge0; the old name is a redirect.
REPO_ID = "Edge0/Audio8-ASR-0.1B"
REVISION = "301135bbedbcd4fffdcbc0c3a5ef15b78087b3e6"
# The second is the commit KokoroGUI used before, with identical data files, so a copy already
# downloaded under the old name is used.
CACHED_SOURCES = (
    (REPO_ID, REVISION),
    ("Audio8/Audio8-ASR-0.1B", "8487da63d581fa4fc9b5c60444cb57c3a523d7aa"),
)

SAMPLE_RATE = 16000
AUDIO_TOKEN = "<|audio|>"
_ENCODER_FIELDS = ("num_mel_bins", "encoder_layers", "encoder_attention_heads", "encoder_ffn_dim", "d_model",
                   "output_dim", "n_window", "n_window_infer", "downsample_hidden_size", "activation_function")
_LANGUAGE_FIELDS = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                    "num_key_value_heads", "hidden_act", "max_position_embeddings", "rms_norm_eps",
                    "tie_word_embeddings", "bos_token_id", "eos_token_id", "pad_token_id")


def _fetch(filename: str) -> str:
    for repo_id, revision in CACHED_SOURCES:
        path = try_to_load_from_cache(repo_id, filename, revision=revision)
        if isinstance(path, str):
            return path
    return hf_hub_download(REPO_ID, filename, revision=REVISION)


class _ResidualMlp(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.fc1 = nn.Linear(size, size * 4)
        self.fc2 = nn.Linear(size * 4, size)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class _AudioAdapter(nn.Module):
    """From the encoder's output to vectors the language model reads as tokens."""

    def __init__(self, encoder_size: int, size: int, layers: int, text_size: int):
        super().__init__()
        self.proj1 = nn.Linear(encoder_size, encoder_size)
        self.proj2 = nn.Linear(encoder_size, size)
        self.layers = nn.ModuleList(_ResidualMlp(size) for _ in range(layers))
        self.final_norm = nn.LayerNorm(size)
        self.out_norm = nn.LayerNorm(size)
        self.out = nn.Linear(size, text_size)

    def forward(self, x, tokens: int):
        x = self.proj2(F.gelu(self.proj1(x)))
        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)
        if x.shape[0] != tokens:
            x = F.adaptive_avg_pool1d(x.T[None], tokens)[0].T
        return self.out(self.out_norm(x))


# Tensor name prefixes in model.safetensors, and where each goes. The first match wins.
_PARTS = (
    ("audio_encoder.proj1.", "adapter", "proj1."),
    ("audio_encoder.proj2.", "adapter", "proj2."),
    ("audio_encoder.", "encoder", ""),
    ("audio_mlp_tower.", "adapter", ""),
    ("audio_projector.0.", "adapter", "out_norm."),
    ("audio_projector.1.", "adapter", "out."),
    ("language_model.", "language", ""),
)


def _split_state(state: dict) -> dict:
    parts: dict = {"encoder": {}, "adapter": {}, "language": {}}
    for name, tensor in state.items():
        for prefix, part, renamed in _PARTS:
            if name.startswith(prefix):
                parts[part][renamed + name[len(prefix):]] = tensor.float()
                break
        else:
            raise RuntimeError(f"model.safetensors has a tensor this code doesn't know: {name}")
    return parts


class Audio8Recognizer:
    def __init__(self, config: dict, tokenizer: Tokenizer, state: dict):
        audio = config["qwen3_asr_audio_config"]
        encoder_config = Qwen3ASREncoderConfig(**{key: audio[key] for key in _ENCODER_FIELDS})
        language_config = Qwen2Config(
            **{key: config[key] for key in _LANGUAGE_FIELDS},
            rope_parameters={"rope_type": "default", "rope_theta": config["rope_theta"]},
        )
        self.tokenizer = tokenizer
        self.audio_token_id = config["audio_token_id"]
        self.merge_factor = config["merge_factor"]
        self.chunk_frames = encoder_config.n_window * 2
        self.features = WhisperFeatureExtractor(feature_size=encoder_config.num_mel_bins, sampling_rate=SAMPLE_RATE)
        self.encoder = Qwen3ASREncoder(encoder_config)
        self.adapter = _AudioAdapter(encoder_config.d_model, encoder_config.output_dim,
                                     config["qwen3_asr_mlp_tower_layers"], language_config.hidden_size)
        self.language = Qwen2ForCausalLM(language_config)

        parts = _split_state(state)
        # The output layer is tied to the embedding, so the file has it once.
        parts["language"].setdefault("lm_head.weight", parts["language"]["model.embed_tokens.weight"])
        for name, module in (("encoder", self.encoder), ("adapter", self.adapter), ("language", self.language)):
            module.load_state_dict(parts[name], strict=True)
            module.requires_grad_(False)
            module.eval()

    def _embed_audio(self, samples) -> torch.Tensor:
        mel = self.features(samples, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding="longest",
                            truncation=False)["input_features"].float()
        frames = mel.shape[-1]
        # The encoder takes whole one-second chunks and a mask of what is real.
        padding = -frames % self.chunk_frames
        mask = F.pad(torch.ones((1, frames), dtype=torch.long), (0, padding))
        encoded = self.encoder(F.pad(mel, (0, padding)), input_features_mask=mask).last_hidden_state
        return self.adapter(encoded, max((frames + 1) // 2 // self.merge_factor, 1))

    @torch.inference_mode()
    def transcribe(self, wav_path: str, max_new_tokens: int = 128) -> str:
        """The words in a sound file, at any rate and channel count."""
        samples, _rate = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
        if len(samples) < SAMPLE_RATE // 100:
            raise ValueError("the recording is empty")
        audio = self._embed_audio(samples)
        prompt = f"<|user|><|begin_of_audio|>{AUDIO_TOKEN * audio.shape[0]}<|end_of_audio|><|assistant|>"
        ids = torch.tensor([self.tokenizer.encode(prompt, add_special_tokens=False).ids])
        embeddings = self.language.get_input_embeddings()(ids)
        embeddings[ids == self.audio_token_id] = audio
        # With `inputs_embeds` the output holds only the new tokens.
        output = self.language.generate(
            inputs_embeds=embeddings, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
            do_sample=False)
        return self.tokenizer.decode(output[0].tolist(), skip_special_tokens=True).strip()


def load_recognizer() -> Audio8Recognizer:
    """Downloads what the Hugging Face cache lacks: data files only."""
    with open(_fetch("config.json"), encoding="utf-8") as handle:
        config = json.load(handle)
    return Audio8Recognizer(config, Tokenizer.from_file(_fetch("tokenizer.json")), load_file(_fetch("model.safetensors")))
