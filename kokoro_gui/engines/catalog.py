"""Every model that ships with the app, one `ModelInfo` each.

To add a model, write its module (CONTRIBUTING.md, "Adding an engine") and add
an entry to `BUILTIN_MODELS`. The entry is what loads the module
(`engines/__init__.py`) and what Options > Models shows, also when the
model's packages aren't installed. The pickers, the compare, the settings and
the command line find it from there.

A plugin has no entry here. Its adapter may carry one as a `model_info` class
attribute; without it, `registry.get_model_info` makes one from the adapter.

Texts are English, marked with `N_`, and the window translates them. Imports
no backend.
"""
from __future__ import annotations

from dataclasses import dataclass

from kokoro_gui.i18n import N_


@dataclass(frozen=True)
class ModelInfo:
    id: str
    name: str  # in full, for the pickers; the adapter's `display_name`
    module: str = ""  # what to import; "" for a plugin
    short_name: str = ""  # for the Models window; `name` when empty
    summary: str = ""  # one or two sentences
    builtin_voices: bool = False  # has voices of its own
    clones: bool = False  # speaks with a Reference
    license: str = ""  # of the weights
    homepage: str = ""  # https only
    install: str = ""  # the commands that install it, one per line

    @property
    def label(self) -> str:
        return self.short_name or self.name


BUILTIN_MODELS = (
    ModelInfo(
        id="audio8", name="Audio8 TTS (voice cloning)", short_name="Audio8",
        module="kokoro_gui.engines.audio8_tts",
        summary=N_("Clones a voice from a short recording and its transcript."),
        clones=True, license="Apache-2.0", homepage="https://huggingface.co/Edge0/Audio8-TTS-Preview-0.6b",
        install="python -m pip install -r requirements.txt",
    ),
    ModelInfo(
        id="dummy", name="Dummy (offline test tone)", short_name="Dummy",
        module="kokoro_gui.engines.dummy",
        summary=N_("Plays a tone in place of speech. For testing the app without a model."),
    ),
    ModelInfo(
        id="kokoro", name="Kokoro (local)", short_name="Kokoro",
        module="kokoro_gui.engines.kokoro",
        summary=N_("Small and fast, with voices of its own that you can blend into a Mix."),
        builtin_voices=True, license="Apache-2.0", homepage="https://huggingface.co/hexgrad/Kokoro-82M",
        install="python -m pip install -r requirements.txt",
    ),
    ModelInfo(
        id="luxtts", name="LuxTTS (voice cloning)", short_name="LuxTTS",
        module="kokoro_gui.engines.luxtts",
        summary=N_("Clones a voice from a recording of at least 3 seconds. English, 48 kHz."),
        clones=True, license="Apache-2.0", homepage="https://huggingface.co/YatharthS/LuxTTS",
        install="python -m pip install -r requirements-luxtts.txt\n"
                "python -m pip install --no-deps -r requirements-luxtts-nodeps.txt",
    ),
    ModelInfo(
        id="pokka", name="Pokka (voice cloning)", short_name="Pokka",
        module="kokoro_gui.engines.pokka",
        summary=N_("Has voices of its own in many languages, and clones from a recording."),
        builtin_voices=True, clones=True, license="Apache-2.0", homepage="https://huggingface.co/bgub/pokka",
        install="python -m pip install -r requirements-pokka.txt",
    ),
)

_BY_ID = {info.id: info for info in BUILTIN_MODELS}


def get(engine_id: str):
    """The entry for `engine_id`, or None for a plugin or an unknown id."""
    return _BY_ID.get(engine_id)
