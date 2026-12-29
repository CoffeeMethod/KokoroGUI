"""Optional Pokka backend (https://huggingface.co/bgub/pokka). Importing this module loads nothing.

Pokka speaks 25 languages with 40 built-in voices and clones a voice from a few seconds of audio. Its
runtime is Rust and doesn't use torch: `pip install -r requirements-pokka.txt`, Python 3.12 or newer.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import random
import sys
import threading

import numpy as np

from kokoro_gui.engine.caching import voice_fingerprint
from kokoro_gui.engine.runner import EngineRunner, ModelBase
from kokoro_gui.engine.wordtiming import TimedToken, words_from_tokens
from kokoro_gui.engines.base import (
    BackendHooksMixin, ConfigField, ConfigFieldType, EngineCapabilities, Synthesis, VoiceInfo, common_fields,
)
from kokoro_gui.engines.registry import mark_unavailable, register_engine
from kokoro_gui.engines.voice_store import ReferenceStore
from kokoro_gui.i18n import N_, tr

REPO_ID = "bgub/pokka"
REVISION = "1d01f1defb43f71f35869675f0dd00be3a366ed1"
DEFAULT_TEMPERATURE = 0.25
DEFAULT_SEED = 470  # Pokka's own
MAX_REFERENCE_S = 30  # Pokka looks for up to 10 s of speech in the first 30 s
PokkaReferenceStore = ReferenceStore("pokka", requires_transcript=False)

LANGUAGES = [
    (N_("English"), "en"), (N_("Arabic"), "ar"), (N_("Bengali"), "bn"), (N_("Cantonese"), "yue"),
    (N_("Chinese"), "zh"), (N_("Czech"), "cs"), (N_("Dutch"), "nl"), (N_("French"), "fr"), (N_("German"), "de"),
    (N_("Hindi"), "hi"), (N_("Indonesian"), "id"), (N_("Italian"), "it"), (N_("Japanese"), "ja"),
    (N_("Korean"), "ko"), (N_("Persian"), "fa"), (N_("Polish"), "pl"), (N_("Portuguese"), "pt"),
    (N_("Russian"), "ru"), (N_("Spanish"), "es"), (N_("Swedish"), "sv"), (N_("Thai"), "th"), (N_("Turkish"), "tr"),
    (N_("Ukrainian"), "uk"), (N_("Urdu"), "ur"), (N_("Vietnamese"), "vi"),
]
# Listed here so the voices show before the model is loaded. Each name starts with its language's code.
VOICES = (
    "en-us-f", "en-us-f2", "en-us-m", "en-us-m2", "en-gb-f", "en-gb-m", "en-gb-m2", "en-gb-m3", "en-au-m",
    "en-intl-f", "en-intl-m", "ar", "bn", "cs", "de", "es", "es-m", "fa", "fr", "hi", "hi-m", "id", "it", "ja",
    "ja-f", "ko", "ko-f", "nl", "pl", "pt", "ru", "ru-f", "sv", "th", "tr", "uk", "ur", "vi", "yue", "zh",
)
# The pronunciation that goes with a built-in English voice.
ACCENTS = {"en-us": "en-US", "en-gb": "en-GB", "en-au": "en-AU"}


def missing_reason():
    """Why Pokka can't run here, or None when its package is installed."""
    if importlib.util.find_spec("pokka") is not None:
        return None
    if sys.version_info < (3, 12):
        return tr("Pokka needs Python 3.12 or newer")
    return tr("{package} is missing, see requirements-pokka.txt", package="pokka-tts")


def _load_pokka(device):
    from pokka import PokkaTTS

    return PokkaTTS.from_pretrained(REPO_ID, revision=REVISION, backend=device)


class PokkaModel(ModelBase):
    engine_id = "pokka"
    display_name = "Pokka"
    sample_rate = 24000
    concurrency = "shared"

    def __init__(self, loader=None):
        self._loader = loader or _load_pokka
        self._tts = None
        self._device = None
        self._lock = threading.RLock()  # a device change can load while a piece is being spoken
        self._references = {}  # content fingerprint -> encoded voice, a few kB each

    def load(self, lang_code=None, device=None):
        device = device or self._device or "auto"
        with self._lock:
            if self._tts is None or device != self._device:
                self._tts = None
                self._tts = self._loader(device)
                self._device = device
            return self._tts

    def loading_message(self):
        return tr("Loading Pokka (first use downloads about 500 MB)...")

    def engine_version(self):
        return f"{REPO_ID}:{REVISION[:12]}:{PokkaBackendAdapter.package_version()}"

    def cache_key_extra(self, config):
        return {"temperature": config.get("temperature", DEFAULT_TEMPERATURE)}

    def resolve_voice_path(self, name, project_dir=None):
        if name and os.path.isabs(name) and os.path.isfile(name):
            return name
        return PokkaReferenceStore.find_wav(name, project_dir) or super().resolve_voice_path(name)

    def _encode(self, path):
        """The Reference at `path` in the form the model reads."""
        key = voice_fingerprint(path)
        if key not in self._references:
            import soundfile as sf

            audio, rate = sf.read(path, frames=MAX_REFERENCE_S * sf.info(path).samplerate, dtype="float32")
            self._references[key] = self._tts.encode_voice(audio, sample_rate=rate)
        return self._references[key]

    def synthesize(self, text, voice, speed, lang_code, params):
        if not text or not text.strip():
            return Synthesis(np.zeros(0, dtype=np.float32))
        lang = lang_code or "en"
        # The first take is repeatable. A regenerate asks for another reading.
        seed = random.randrange(2 ** 31) if params.get("regenerate") else DEFAULT_SEED
        with self._lock:
            tts = self.load()
            accent = None
            if voice and os.path.isfile(voice):
                voice = self._encode(voice)
            elif voice in VOICES:
                accent = ACCENTS.get(voice[:5]) if lang == "en" else None
            else:
                raise ValueError(tr("Pokka has no voice named {voice}. Pick a built-in voice, or save a Reference "
                                    "in Voices.", voice=voice))
            for attempt in range(3):
                audio, info = tts.generate(text, lang=lang, voice=voice, variety=accent, seed=seed + attempt,
                                           temp=float(self.cache_key_extra(params)["temperature"]), timestamps=True)
                # A piece that hit its length limit is cut off. Pokka's advice is another seed.
                if not any(chunk.get("hit_cap") for chunk in info["chunks"]):
                    break
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if speed != 1.0 and len(audio):
            # The model has no speed setting, so its audio is stretched, pitch kept.
            from pedalboard import time_stretch

            audio = np.asarray(time_stretch(audio, self.sample_rate, speed), dtype=np.float32).reshape(-1)
        words = [TimedToken(w["word"], w["start_s"] / speed, w["end_s"] / speed) for w in info["words"]]
        return Synthesis(audio, words_from_tokens(words))


class PokkaBackendAdapter(BackendHooksMixin):
    id = "pokka"
    display_name = "Pokka (voice cloning)"
    # "named" because Voice & Clip should offer its built-in voices. The store adds the saved References to them.
    voice_kind = "named"
    voice_store = PokkaReferenceStore
    capabilities = EngineCapabilities(
        supports_voice_cloning=True, supports_multi_speaker_script=True, supports_jit_streaming=True,
        supports_word_timing=True,
        # Speed is a stretch in `synthesize`, so Fit to slot stretches the finished audio instead of regenerating.
        supports_speed=False,
    )

    def __init__(self, engine=None):
        self._engine = engine if engine is not None else EngineRunner(PokkaModel())

    @property
    def engine(self):
        return self._engine

    @classmethod
    def package_version(cls):
        try:
            return importlib.metadata.version("pokka-tts")
        except importlib.metadata.PackageNotFoundError:
            return "not installed"

    @classmethod
    def get_config_schema(cls):
        return [
            ConfigField("lang_code", N_("Language"), ConfigFieldType.CHOICE,
                        default="en", choices=list(LANGUAGES), group=N_("Generation"),
                        tooltip=N_("The language the text is in.")),
            ConfigField("voice", N_("Voice"), ConfigFieldType.CHOICE,
                        default="en-us-f", group=N_("Generation"),
                        tooltip=N_("The voice that speaks.")),
            *common_fields(max_threads=1),
            ConfigField("temperature", N_("Temperature"), ConfigFieldType.SLIDER,
                        default=DEFAULT_TEMPERATURE, min=0.0, max=1.0, step=0.05, group=N_("Model"),
                        tooltip=N_("How much the reading varies. Low is steady, high is livelier and less "
                                   "predictable.")),
        ]

    def builtin_voices(self, lang_code=None):
        return [VoiceInfo(name, name, name.split("-")[0]) for name in VOICES
                if lang_code in (None, name.split("-")[0])]

    def cancel(self):
        self._engine.cancel()


def register():
    """Registers Pokka, or marks it unavailable. The module imports either way, for a model with its own loader."""
    reason = missing_reason()
    if reason is None:
        register_engine("pokka", PokkaBackendAdapter, display_name=PokkaBackendAdapter.display_name)
    else:
        mark_unavailable("pokka", PokkaBackendAdapter.display_name, reason)


register()
