# Modified from Audio8-TTS-Preview-0.6b (Apache-2.0). See README.md in this folder.
"""The speech model: a 24-layer "slow" transformer picks one semantic token per audio frame, and a
4-layer "fast" one fills in the frame's other nine codebooks. `codec.py` turns frames into sound.

Attribute names match the tensor names in `model.safetensors`; renaming one breaks loading."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from .codec import ArkttsCodec
from .configuration import ArkttsConfig


class ArkttsKVCache:
    """Preallocated keys and values for every position the attention can reach."""

    def __init__(self, batch_size: int, max_length: int, heads: int, head_dim: int, like: Tensor):
        shape = (batch_size, heads, max_length, head_dim)
        self.keys = like.new_zeros(shape)
        self.values = like.new_zeros(shape)

    def update(self, cache_position: Tensor, keys: Tensor, values: Tensor) -> tuple[Tensor, Tensor]:
        self.keys[:, :, cache_position] = keys
        self.values[:, :, cache_position] = values
        return self.keys, self.values


class ArkttsRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        normalized = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight


def _precompute_rope(length: int, head_dim: int, base: float) -> Tensor:
    frequencies = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    phases = torch.outer(torch.arange(length), frequencies)
    # Rounded to bfloat16 because the model was trained with the table in it.
    values = torch.polar(torch.ones_like(phases), phases)
    return torch.stack((values.real, values.imag), dim=-1).to(torch.bfloat16)


def _apply_rope(x: Tensor, rope: Tensor) -> Tensor:
    shaped = x.float().reshape(*x.shape[:-1], -1, 2)
    # [T, D, 2] is one table for the whole batch, [B, T, D, 2] one per row.
    rope = rope[None, :, None] if rope.ndim == 3 else rope[:, :, None]
    output = torch.stack(
        (
            shaped[..., 0] * rope[..., 0] - shaped[..., 1] * rope[..., 1],
            shaped[..., 1] * rope[..., 0] + shaped[..., 0] * rope[..., 1],
        ),
        dim=-1,
    )
    return output.flatten(3).to(x.dtype)


class ArkttsAttention(nn.Module):
    def __init__(self, dim: int, n_head: int, n_local_heads: int, head_dim: int, qkv_bias: bool,
                 output_bias: bool, qk_norm: bool, norm_eps: float, use_sdpa: bool):
        super().__init__()
        self.wqkv = nn.Linear(dim, (n_head + 2 * n_local_heads) * head_dim, bias=qkv_bias)
        self.wo = nn.Linear(n_head * head_dim, dim, bias=output_bias)
        self.n_head = n_head
        self.n_local_heads = n_local_heads
        self.head_dim = head_dim
        self.use_sdpa = use_sdpa
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = ArkttsRMSNorm(head_dim, norm_eps)
            self.k_norm = ArkttsRMSNorm(head_dim, norm_eps)

    def forward(self, x: Tensor, rope: Tensor, attention_mask: Tensor, cache_position: Tensor,
                cache: ArkttsKVCache) -> Tensor:
        batch, length, _ = x.shape
        query_size = self.n_head * self.head_dim
        kv_size = self.n_local_heads * self.head_dim
        query, key, value = self.wqkv(x).split((query_size, kv_size, kv_size), dim=-1)
        query = query.view(batch, length, self.n_head, self.head_dim)
        key = key.view(batch, length, self.n_local_heads, self.head_dim)
        value = value.view(batch, length, self.n_local_heads, self.head_dim)
        if self.qk_norm:
            query = self.q_norm(query)
            key = self.k_norm(key)
        query = _apply_rope(query, rope).transpose(1, 2)
        key = _apply_rope(key, rope).transpose(1, 2)
        key, value = cache.update(cache_position, key, value.transpose(1, 2))
        repeats = self.n_head // self.n_local_heads
        key = key.repeat_interleave(repeats, dim=1)
        value = value.repeat_interleave(repeats, dim=1)
        if self.use_sdpa:
            output = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask)
        else:
            scores = query @ key.transpose(-2, -1) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~attention_mask, float("-inf"))
            output = torch.softmax(scores, dim=-1) @ value
        return self.wo(output.transpose(1, 2).reshape(batch, length, query_size))


class ArkttsFeedForward(nn.Module):
    def __init__(self, dim: int, intermediate_size: int):
        super().__init__()
        self.w1 = nn.Linear(dim, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, dim, bias=False)
        self.w3 = nn.Linear(dim, intermediate_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class ArkttsTransformerBlock(nn.Module):
    def __init__(self, dim: int, intermediate_size: int, *attention, norm_eps: float, use_sdpa: bool):
        super().__init__()
        self.attention = ArkttsAttention(dim, *attention, norm_eps=norm_eps, use_sdpa=use_sdpa)
        self.feed_forward = ArkttsFeedForward(dim, intermediate_size)
        self.ffn_norm = ArkttsRMSNorm(dim, norm_eps)
        self.attention_norm = ArkttsRMSNorm(dim, norm_eps)

    def forward(self, x, rope, attention_mask, cache_position, cache):
        hidden = x + self.attention(self.attention_norm(x), rope, attention_mask, cache_position, cache)
        return hidden + self.feed_forward(self.ffn_norm(hidden))


def _causal_mask(attention_mask: Tensor, query_positions: Tensor, key_length: int) -> Tensor:
    """True where a query may look: not ahead of itself, and not at padding or an unwritten slot."""
    attention_mask = F.pad(attention_mask, (0, key_length - attention_mask.shape[1]))
    key_positions = torch.arange(key_length, device=attention_mask.device)
    causal = key_positions[None, :] <= query_positions[:, None]
    return causal[None, None] & attention_mask[:, None, None, :].bool()


def _sample(scores: Tensor, generator=None) -> Tensor:
    probabilities = torch.softmax(scores, dim=-1)
    random = torch.rand(probabilities.shape, dtype=probabilities.dtype, device=probabilities.device,
                        generator=generator)
    return torch.argmax(probabilities / -torch.log(random), dim=-1)


def _filter_scores(scores: Tensor, top_k: int, top_p: float, temperature: float) -> Tensor:
    """Top-k and top-p over the unscaled scores, and the temperature last. The common order is the
    other way round; this one is what the model's authors use."""
    sorted_scores, order = torch.sort(scores, descending=True, dim=-1)
    cumulative = torch.cumsum(torch.softmax(sorted_scores, dim=-1), dim=-1)
    rank = torch.arange(scores.shape[-1], device=scores.device)
    remove = (cumulative > top_p) | (rank >= top_k)
    remove[..., 0] = False
    remove = torch.zeros_like(remove).scatter(1, order, remove)
    return scores.masked_fill(remove, float("-inf")) / max(temperature, 1e-5)


class ArkttsModel(nn.Module):
    def __init__(self, config: ArkttsConfig):
        super().__init__()
        self.config = config
        self.embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.codebook_embeddings = nn.Embedding(config.codebook_size * config.num_codebooks, config.dim)
        self.layers = nn.ModuleList([
            ArkttsTransformerBlock(
                config.dim, config.intermediate_size, config.n_head, config.n_local_heads,
                config.head_dim, config.attention_qkv_bias, config.attention_o_bias,
                config.attention_qk_norm, norm_eps=config.norm_eps, use_sdpa=True,
            )
            for _ in range(config.n_layer)
        ])
        self.norm = ArkttsRMSNorm(config.dim, config.norm_eps)
        self.fast_project_in = (
            nn.Linear(config.dim, config.fast_dim) if config.fast_dim != config.dim else nn.Identity()
        )
        self.fast_embeddings = nn.Embedding(config.codebook_size, config.fast_dim)
        self.fast_layers = nn.ModuleList([
            ArkttsTransformerBlock(
                config.fast_dim, config.fast_intermediate_size, config.fast_n_head,
                config.fast_n_local_heads, config.fast_head_dim, config.fast_attention_qkv_bias,
                config.fast_attention_o_bias, config.fast_attention_qk_norm,
                norm_eps=config.norm_eps, use_sdpa=False,
            )
            for _ in range(config.n_fast_layer)
        ])
        self.fast_norm = ArkttsRMSNorm(config.fast_dim, config.norm_eps)
        self.fast_output = nn.Linear(config.fast_dim, config.codebook_size, bias=False)
        # Not in the weights file. transformers 5 left both at zero, and the model spoke gibberish.
        self.register_buffer(
            "freqs_cis", _precompute_rope(config.max_seq_len, config.head_dim, config.rope_base), persistent=False)
        self.register_buffer(
            "fast_freqs_cis", _precompute_rope(config.num_codebooks, config.fast_head_dim, config.rope_base),
            persistent=False)
        self.codec: Optional[ArkttsCodec] = None  # `loading.load_model` sets it

    @property
    def device(self) -> torch.device:
        return self.embeddings.weight.device

    # -- one step ------------------------------------------------------------------

    def _embed(self, input_ids: Tensor) -> Tensor:
        """`[B, 1 + num_codebooks, T]` ids to `[B, T, dim]`. A text position has no codebooks."""
        offsets = torch.arange(self.config.num_codebooks, device=input_ids.device) * self.config.codebook_size
        codebooks = self.codebook_embeddings(input_ids[:, 1:] + offsets[None, :, None]).sum(dim=1)
        tokens = input_ids[:, 0]
        semantic = (tokens >= self.config.semantic_begin_id) & (tokens <= self.config.semantic_end_id)
        return self.embeddings(tokens) + torch.where(semantic[..., None], codebooks, 0.0)

    def _slow_step(self, input_ids, cache_position, position_ids, attention_mask, caches) -> tuple[Tensor, Tensor]:
        """The next semantic token's scores, and the hidden state the fast transformer starts from."""
        hidden = self._embed(input_ids)
        rope = self.freqs_cis[position_ids]
        mask = _causal_mask(attention_mask, cache_position, self.config.max_seq_len)
        for layer, cache in zip(self.layers, caches):
            hidden = layer(hidden, rope, mask, cache_position, cache)
        hidden = hidden[:, -1:]
        normalized = self.norm(hidden)
        logits = F.linear(normalized, self.embeddings.weight)[:, -1]
        return logits, normalized if self.config.norm_fastlayer_input else hidden

    def _fast_step(self, hidden: Tensor, position: int, caches) -> Tensor:
        cache_position = torch.tensor([position], device=hidden.device)
        rope = self.fast_freqs_cis[cache_position]
        everything = torch.ones((hidden.shape[0], self.config.num_codebooks), device=hidden.device, dtype=torch.bool)
        mask = _causal_mask(everything, cache_position, self.config.num_codebooks)
        for layer, cache in zip(self.fast_layers, caches):
            hidden = layer(hidden, rope, mask, cache_position, cache)
        return self.fast_output(self.fast_norm(hidden))[:, -1]

    # -- sampling ------------------------------------------------------------------

    def _sample_semantic(self, logits, top_k, top_p, temperature, previous, generator) -> Tensor:
        """One of the semantic tokens or the end token. A token already in the last
        `ras_window_size` ones is drawn again at a higher temperature, which breaks loops."""
        cfg = self.config
        allowed = torch.full_like(logits, float("-inf"))
        allowed[:, cfg.semantic_begin_id:cfg.semantic_end_id + 1] = logits[:, cfg.semantic_begin_id:cfg.semantic_end_id + 1]
        allowed[:, cfg.eos_token_id] = logits[:, cfg.eos_token_id]
        normal = _sample(_filter_scores(allowed, top_k, top_p, temperature), generator)
        # Drawn even when it goes unused, so a seed gives the same speech as the original code.
        high = _sample(_filter_scores(allowed, top_k, cfg.ras_top_p, cfg.ras_temperature), generator)
        if previous is None:
            return normal
        repeated = (previous == normal[:, None]).any(dim=1) & (normal != cfg.eos_token_id)
        return torch.where(repeated, high, normal)

    def _generate_codebooks(self, slow_hidden, semantic, top_k, top_p, temperature, caches, generator) -> Tensor:
        """The frame's `[B, num_codebooks]` codes, the first of which is the semantic token's."""
        self._fast_step(self.fast_project_in(slow_hidden), 0, caches)
        current = (semantic - self.config.semantic_begin_id).clamp(0, self.config.codebook_size - 1)
        codebooks = [current]
        for position in range(1, self.config.num_codebooks):
            scores = self._fast_step(self.fast_embeddings(current)[:, None], position, caches)
            current = _sample(_filter_scores(scores, top_k, top_p, temperature), generator)
            codebooks.append(current)
        return torch.stack(codebooks, dim=1)

    # -- the public calls ----------------------------------------------------------

    def _prepare_prompt(self, prefix: Tensor, suffix: Tensor, codes: Optional[Tensor]) -> Tensor:
        """`[1, 1 + num_codebooks, T]`: the text, with the reference voice's frames in the middle."""
        frames = prefix.new_zeros((1, 0)) if codes is None else codes[:, 0] + self.config.semantic_begin_id
        tokens = torch.cat((prefix, frames, suffix), dim=1)
        prompt = tokens.new_zeros((1, self.config.num_codebooks + 1, tokens.shape[1]))
        prompt[:, 0] = tokens
        if codes is not None:
            start = prefix.shape[1]
            prompt[:, 1:, start:start + codes.shape[2]] = codes
        return prompt

    @torch.inference_mode()
    def generate(self, prefix_input_ids: Tensor, suffix_input_ids: Tensor,
                 reference_codes: Optional[Tensor] = None, reference_audio_values: Optional[Tensor] = None,
                 reference_audio_lengths: Optional[Tensor] = None, *, max_new_tokens: int = 512,
                 temperature: float = 0.7, top_p: float = 0.9, top_k: int = 50, generator=None) -> Tensor:
        """The spoken text as `[1, num_codebooks, frames]` codes. Takes what the processor returns."""
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if reference_audio_values is not None:
            reference_codes, lengths = self.encode_audio(reference_audio_values, reference_audio_lengths)
            reference_codes = reference_codes[:, :, :int(lengths[0])]
        prompt = self._prepare_prompt(
            prefix_input_ids.to(self.device), suffix_input_ids.to(self.device),
            None if reference_codes is None else reference_codes.to(self.device))
        cfg, width = self.config, prompt.shape[-1]
        if width >= cfg.max_seq_len:
            raise ValueError(f"Prompt length {width} must be smaller than {cfg.max_seq_len}")
        max_new_tokens = min(int(max_new_tokens), cfg.max_seq_len - width)

        like = self.embeddings.weight
        slow_caches = [ArkttsKVCache(1, cfg.max_seq_len, cfg.n_local_heads, cfg.head_dim, like) for _ in self.layers]
        fast_caches = [ArkttsKVCache(1, cfg.num_codebooks, cfg.fast_n_local_heads, cfg.fast_head_dim, like)
                       for _ in self.fast_layers]
        positions = torch.arange(width, device=self.device)
        mask = torch.ones((1, width), dtype=torch.long, device=self.device)
        logits, slow_hidden = self._slow_step(prompt, positions, positions[None], mask, slow_caches)
        previous = None
        frames = []
        for step in range(max_new_tokens):
            semantic = self._sample_semantic(logits, top_k, top_p, temperature, previous, generator)
            codebooks = self._generate_codebooks(
                slow_hidden, semantic, top_k, top_p, temperature, fast_caches, generator)
            if int(semantic) == cfg.eos_token_id:
                break
            frames.append(codebooks)
            if previous is None:  # the first token never enters the window, as in the original
                previous = semantic.new_zeros((1, cfg.ras_window_size))
            else:
                previous = previous.roll(-1, dims=1)
                previous[:, -1] = semantic
            if step + 1 == max_new_tokens:
                break
            position = torch.tensor([width + step], device=self.device)
            mask = F.pad(mask, (0, 1), value=1)
            column = torch.cat((semantic[:, None], codebooks), dim=1)[..., None]
            with sdpa_kernel(SDPBackend.MATH):
                logits, slow_hidden = self._slow_step(column, position, position[None], mask, slow_caches)
        if not frames:
            return prompt.new_zeros((1, cfg.num_codebooks, 0))
        return torch.stack(frames, dim=2)

    @torch.inference_mode()
    def encode_audio(self, audio_values: Tensor, audio_lengths: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        """`[B, 1, samples]` at 44.1 kHz to `(codes, code_lengths)`."""
        parameter = next(self.codec.parameters())
        return self.codec.encode(audio_values.to(device=parameter.device, dtype=parameter.dtype), audio_lengths)

    @torch.inference_mode()
    def decode_audio(self, codes: Tensor) -> tuple[Tensor, Tensor]:
        """`[1, num_codebooks, frames]` codes to `(waveforms, lengths)` at 44.1 kHz."""
        if codes.shape[-1] == 0:
            waveforms = torch.zeros((1, 0), device=codes.device)
        else:
            waveforms = self.codec.decode(codes)[:, 0].float()
        return waveforms, torch.tensor([waveforms.shape[-1]] * waveforms.shape[0], device=codes.device)

    def generate_audio(self, *args, **kwargs) -> tuple[Tensor, Tensor, Tensor]:
        """`generate` and `decode_audio`: `(waveforms, lengths, codes)`."""
        codes = self.generate(*args, **kwargs)
        return *self.decode_audio(codes), codes
