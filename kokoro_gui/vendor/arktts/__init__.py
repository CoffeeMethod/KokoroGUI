"""KokoroGUI's fork of the Audio8 TTS model code ("ArkTTS"). See README.md in this folder.

    model, processor = load_model()
    inputs = processor(text="Hello.", reference_audio="ref.wav", reference_text="What ref.wav says.")
    waveforms, lengths, codes = model.generate_audio(**inputs, max_new_tokens=512)
"""
from .loading import CACHED_SOURCES, REPO_ID, REVISION, load_model

__all__ = ["CACHED_SOURCES", "REPO_ID", "REVISION", "load_model"]
