# Modified from Audio8-TTS-Preview-0.6b (Apache-2.0). See README.md in this folder.
"""Turns text and a reference voice into the tensors `ArkttsModel.generate` takes."""
from __future__ import annotations

import os
import re

import numpy as np
import torch
from tokenizers import Tokenizer

from .configuration import ArkttsConfig

_SPEAKER_TAG = re.compile(r"<\|speaker:\d+\|>")


def _clean_text(text: str) -> str:
    return " ".join(str(text).split())


class ArkttsProcessor:
    def __init__(self, tokenizer: Tokenizer, config: ArkttsConfig):
        self.tokenizer = tokenizer
        self.num_codebooks = config.num_codebooks
        self.codebook_size = config.codebook_size
        self.sampling_rate = config.codec_sample_rate

    @classmethod
    def from_file(cls, tokenizer_json: str, config: ArkttsConfig) -> "ArkttsProcessor":
        """Reads `tokenizer.json` with the `tokenizers` library itself. transformers rebuilds a
        tokenizer it loads, and how it does that changes between versions."""
        return cls(Tokenizer.from_file(tokenizer_json), config)

    def _encode(self, *parts: str) -> torch.Tensor:
        # Part by part: the model was trained on prompts tokenized this way.
        ids = [i for part in parts for i in self.tokenizer.encode(part, add_special_tokens=False).ids]
        return torch.tensor([ids], dtype=torch.long)

    def _prompt(self, text: str, reference_text: str | None, has_reference: bool):
        target = _clean_text(text)
        if not target:
            raise ValueError("text must not be empty")
        ask = ("<|im_start|>user\n", target, "<|im_end|>\n", "<|im_start|>assistant\n<|voice|>")
        if not has_reference:
            return (self._encode("<|im_start|>system\n", "convert the provided text to speech", "<|im_end|>\n", *ask),
                    self._encode())
        if not reference_text:
            raise ValueError("reference_text is required when a reference voice is provided")
        said = _clean_text(reference_text)
        if not _SPEAKER_TAG.search(said):
            said = f"<|speaker:0|>{said}"
        prefix = self._encode(
            "<|im_start|>system\n",
            "convert the provided text to speech reference to the following:\n\nText:\n",
            said,
            "\n\nSpeech:\n",
        )
        return prefix, self._encode("<|im_end|>\n", *ask)

    def _load_audio(self, path) -> torch.Tensor:
        import soundfile as sf

        samples, rate = sf.read(str(path), dtype="float32", always_2d=True)
        audio = torch.from_numpy(np.ascontiguousarray(samples.mean(axis=1)))
        if audio.numel() == 0:
            raise ValueError("reference audio must not be empty")
        if rate != self.sampling_rate:
            from torchaudio.functional import resample

            audio = resample(audio, int(rate), self.sampling_rate)
        return audio

    def _load_codes(self, codes) -> torch.Tensor:
        if isinstance(codes, (str, os.PathLike)):
            codes = np.load(codes, allow_pickle=False)
        codes = torch.as_tensor(codes, dtype=torch.long)
        if codes.ndim != 2 or codes.shape[0] != self.num_codebooks or codes.shape[1] == 0:
            raise ValueError(f"reference codes must have shape [{self.num_codebooks}, T>0], got {tuple(codes.shape)}")
        if codes.min() < 0 or codes.max() >= self.codebook_size:
            raise ValueError(f"reference codes must be in [0, {self.codebook_size - 1}]")
        return codes

    def __call__(self, text: str, reference_text: str | None = None, reference_audio=None,
                 reference_codes=None) -> dict[str, torch.Tensor]:
        """One text. The voice is `reference_audio` (a sound file) or `reference_codes` (what
        `ArkttsModel.encode_audio` made of one, as an array or an `.npy` path), and either needs
        `reference_text`, the words said in it."""
        if reference_audio is not None and reference_codes is not None:
            raise ValueError("Provide reference_audio or reference_codes, not both")
        prefix, suffix = self._prompt(text, reference_text,
                                      reference_audio is not None or reference_codes is not None)
        data = {"prefix_input_ids": prefix, "suffix_input_ids": suffix}
        if reference_codes is not None:
            data["reference_codes"] = self._load_codes(reference_codes)[None]
        if reference_audio is not None:
            audio = self._load_audio(reference_audio)
            data["reference_audio_values"] = audio[None, None]
            data["reference_audio_lengths"] = torch.tensor([audio.numel()], dtype=torch.long)
        return data
