# Modified from Audio8-TTS-Preview-0.6b (Apache-2.0). See README.md in this folder.
"""Finds the weights and builds the model. Only data files come from the hub, never code."""
from __future__ import annotations

import torch
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from safetensors.torch import load_file

from .codec import ArkttsCodec
from .configuration import ArkttsConfig
from .modeling import ArkttsModel
from .processing import ArkttsProcessor

# The organization renamed itself from Audio8 to Edge0; the old name is a redirect.
REPO_ID = "Edge0/Audio8-TTS-Preview-0.6b"
REVISION = "bb62f7fb854fc206ed4cfbbbda953ae3496fa3cd"

# Earlier commits with byte-identical data files. A copy KokoroGUI already downloaded under the
# old name is used instead of fetching 2.5 GB again.
CACHED_SOURCES = (
    (REPO_ID, REVISION),
    ("Audio8/Audio8-TTS-Preview-0.6b", "20e519d6e2c485ea1544f95f1fcaa6de6712bfc2"),
    ("Audio8/Audio8-TTS-Preview-0.6b", "f07040f3d151f1ba0253bfb92cb2f5dd38b44594"),
)


def _fetch(filename: str) -> str:
    for repo_id, revision in CACHED_SOURCES:
        path = try_to_load_from_cache(repo_id, filename, revision=revision)
        if isinstance(path, str):
            return path
    return hf_hub_download(REPO_ID, filename, revision=REVISION)


def _load_codec(config: ArkttsConfig) -> ArkttsCodec:
    codec = ArkttsCodec(config)
    state = torch.load(_fetch("codec.pth"), map_location="cpu", weights_only=True)
    # Position tables are computed, so the file's copies are dropped.
    state = {key: value for key, value in state.items() if not key.endswith(("freqs_cis", "causal_mask"))}
    codec.load_state_dict(state, strict=True)
    return codec


def load_model(device: str = "cpu", dtype: torch.dtype = torch.float32) -> tuple[ArkttsModel, ArkttsProcessor]:
    """`(model, processor)`, downloading what the Hugging Face cache lacks. The weights are stored
    as bfloat16 and run in `dtype`. Both files load with `strict=True`: a tensor that doesn't
    match the code raises here instead of turning into noise."""
    config = ArkttsConfig.from_json_file(_fetch("config.json"))
    processor = ArkttsProcessor.from_file(_fetch("tokenizer.json"), config)
    model = ArkttsModel(config)
    model.load_state_dict(load_file(_fetch("model.safetensors")), strict=True)
    model.to(dtype=dtype)
    model.codec = _load_codec(config)  # after `to`: the codec stays float32
    model.requires_grad_(False)
    return model.eval().to(device=device), processor
