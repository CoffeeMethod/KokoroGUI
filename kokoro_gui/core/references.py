"""A cloned voice on another cloning model.

Each cloning engine keeps its References in a folder of its own
(`engines/voice_store.py`), so a character that changes engine would lose the
recording its voice comes from. This plans the copy of a Reference, wav and
transcript, from one engine's store to another's, and stages one in a scratch
folder for a comparison that keeps nothing.

Reads look in the open project's copy first, like every voice lookup; a copy
goes to the target's global store and never into a project. Save then bundles
it the way it bundles any Reference (`collect_project_assets`), so nothing
about the `.tbaw` changes. Names can come from a project and are untrusted:
one that isn't a clean file stem gets a plain name.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass

from kokoro_gui.daw.library_copy import _same_files
from kokoro_gui.daw.share import _free_name, clean_stem
from kokoro_gui.engines import registry
from kokoro_gui.engines.voice_store import ReferenceStore

# What the target holds under the Reference's name: nothing (or the same
# recording without the transcript it needs), the same Reference, or another.
NEW, SAME, CLASH = "new", "same", "clash"


@dataclass(frozen=True)
class ReferenceMove:
    name: str
    wav: str  # absolute path of the recording
    transcript: str
    status: str
    needs_transcript: bool  # the target can't speak without one and there is none


def reference_store(engine_id: str):
    """The store of a cloning engine, or None: an unknown engine, or one
    whose voices aren't recordings."""
    store = getattr(registry.get_factory(engine_id), "voice_store", None)
    clones = getattr(registry.get_capabilities(engine_id), "supports_voice_cloning", False)
    return store if clones and isinstance(store, ReferenceStore) else None


def cloned_voice(character, project_dir=None):
    """The absolute wav path `character`'s voice is cloned from, or None: a
    built-in voice, no voice, or a Reference that isn't on this machine."""
    store = reference_store(character.backend_id)
    voice = (character.preset_data or {}).get("voice")
    return store.find_wav(voice, project_dir) if store is not None and voice else None


def voice_names(character) -> list:
    """The character's voice and its variants', each once."""
    names = [(character.preset_data or {}).get("voice"), *(character.variants or {}).values()]
    return list(dict.fromkeys(n for n in names if isinstance(n, str) and n))


def plan_move(name: str, source, target, project_dir=None, builtin=()):
    """How Reference `name` gets from store `source` to `target`, or None
    when `source` has no such recording. A name in `builtin`, the target's own
    voices, clashes: a Reference saved under it would hide that voice."""
    wav = source.find_wav(name, project_dir)
    if wav is None:
        return None
    transcript = source.get_transcript(name, project_dir)
    there = target.find_wav(name, project_dir)
    if there is not None and _same_files(wav, there):
        if target.get_transcript(name, project_dir) or not target.requires_transcript:
            return ReferenceMove(name, wav, transcript, SAME, False)
        status = NEW
    elif there is not None or name in builtin:
        status = CLASH
    else:
        status = NEW
    return ReferenceMove(name, wav, transcript, status, target.requires_transcript and not transcript)


def free_name(name: str, target, project_dir=None, builtin=()) -> str:
    """`name`, or `name (2)`, `name (3)`... the first the target has nothing
    under."""
    base = clean_stem(name) or "Reference"
    return _free_name(base, lambda n: n in builtin or target.find_wav(n, project_dir) is not None)


def copy_reference(move: ReferenceMove, target, name: str, transcript: str = "") -> None:
    """Saves `move`'s recording into `target`'s global store as `name`."""
    if clean_stem(name) is None:
        raise ValueError(name)
    target.save_reference(name, move.wav, transcript or move.transcript)


def stage(scratch_dir: str, move: ReferenceMove, target, transcript: str = "") -> str:
    """Puts the recording where `target` looks first when `scratch_dir` is
    the project dir, and returns the voice name to generate with. Every
    engine reads a project's copy before its own store, so a comparison needs
    nothing saved."""
    name = "compare"
    folder = os.path.join(scratch_dir, *target.project_subdir.split("/"))
    os.makedirs(folder, exist_ok=True)
    shutil.copyfile(move.wav, os.path.join(folder, f"{name}.wav"))
    with open(os.path.join(folder, f"{name}.txt"), "w", encoding="utf-8") as f:
        f.write((transcript or move.transcript).strip())
    return name
