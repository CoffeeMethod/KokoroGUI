# Modified from Audio8-TTS-Preview-0.6b (Apache-2.0). See README.md in this folder.
"""The model's `config.json` as a plain dataclass."""
from __future__ import annotations

import json
from dataclasses import dataclass, fields


@dataclass
class ArkttsConfig:
    vocab_size: int = 155776
    dim: int = 896
    n_layer: int = 24
    n_head: int = 14
    n_local_heads: int = 2
    head_dim: int = 64
    intermediate_size: int = 4864
    max_seq_len: int = 2048
    rope_base: float = 1_000_000.0
    norm_eps: float = 1e-6
    attention_qkv_bias: bool = True
    attention_qk_norm: bool = False
    attention_o_bias: bool = False
    codebook_size: int = 4096
    num_codebooks: int = 10
    semantic_begin_id: int = 151678
    semantic_end_id: int = 155773
    n_fast_layer: int = 4
    fast_dim: int = 896
    fast_n_head: int = 14
    fast_n_local_heads: int = 2
    fast_head_dim: int = 64
    fast_intermediate_size: int = 4864
    fast_attention_qkv_bias: bool = False
    fast_attention_qk_norm: bool = False
    fast_attention_o_bias: bool = False
    norm_fastlayer_input: bool = True
    codec_sample_rate: int = 44100
    codec_post_n_layer: int = 8
    codec_post_n_head: int = 16
    codec_post_n_local_heads: int = 8
    codec_post_intermediate_size: int = 1216
    ras_window_size: int = 10
    ras_temperature: float = 1.0
    ras_top_p: float = 0.9
    eos_token_id: int = 151645
    pad_token_id: int = 151643

    @classmethod
    def from_json_file(cls, path: str) -> "ArkttsConfig":
        """Reads the fields above and ignores the rest (training and transformers settings)."""
        with open(path, encoding="utf-8") as handle:
            values = json.load(handle)
        return cls(**{f.name: values[f.name] for f in fields(cls) if f.name in values})
