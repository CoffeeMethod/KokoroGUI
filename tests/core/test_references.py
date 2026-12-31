"""Moving a cloned voice between two cloning engines' stores
(`core/references.py`)."""
import os

import pytest

from kokoro_gui.core import references
from kokoro_gui.daw.models import Character
from kokoro_gui.engines.voice_store import ReferenceStore


@pytest.fixture
def stores(tmp_path):
    """`(source, target, wav maker)`; the target needs a transcript."""
    def wav(name, data=b"RIFFone"):
        path = tmp_path / name
        path.write_bytes(data)
        return str(path)

    source = ReferenceStore("one", lambda: str(tmp_path / "one"), requires_transcript=False)
    target = ReferenceStore("two", lambda: str(tmp_path / "two"))
    return source, target, wav


def test_a_new_reference_is_copied_with_its_transcript(stores):
    source, target, wav = stores
    source.save_reference("Pell", wav("a.wav"), "Mind the step.")
    move = references.plan_move("Pell", source, target)
    assert (move.status, move.needs_transcript) == (references.NEW, False)
    references.copy_reference(move, target, "Pell")
    assert target.list_references() == ["Pell"] and target.get_transcript("Pell") == "Mind the step."
    assert source.list_references() == ["Pell"]  # the original stays
    assert references.plan_move("Pell", source, target).status == references.SAME


def test_the_projects_copy_is_the_one_that_moves(stores, tmp_path):
    source, target, wav = stores
    source.save_reference("Pell", wav("a.wav"), "Library.")
    folder = tmp_path / "project" / "engines" / "one" / "refs"
    folder.mkdir(parents=True)
    (folder / "Pell.wav").write_bytes(b"RIFFproject")
    (folder / "Pell.txt").write_text("Project.", encoding="utf-8")
    move = references.plan_move("Pell", source, target, str(tmp_path / "project"))
    assert move.transcript == "Project."
    references.copy_reference(move, target, "Pell")
    with open(target.find_wav("Pell"), "rb") as f:
        assert f.read() == b"RIFFproject"


def test_another_recording_or_a_built_in_voice_of_that_name_clashes(stores):
    source, target, wav = stores
    source.save_reference("Pell", wav("a.wav"), "One.")
    target.save_reference("Pell", wav("b.wav", b"RIFFtwo"), "Two.")
    assert references.plan_move("Pell", source, target).status == references.CLASH
    assert references.free_name("Pell", target) == "Pell (2)"
    source.save_reference("en-us-f", wav("a.wav"), "One.")
    assert references.plan_move("en-us-f", source, target, builtin={"en-us-f"}).status == references.CLASH
    assert references.free_name("en-us-f", target, builtin={"en-us-f"}) == "en-us-f (2)"


def test_a_missing_transcript_is_asked_for_only_where_it_is_needed(stores):
    source, target, wav = stores
    source.save_reference("Pell", wav("a.wav"), "")
    assert references.plan_move("Pell", source, target).needs_transcript
    # The same recording is there, but without the words it needs.
    target.save_reference("Pell", wav("a.wav"), "")
    move = references.plan_move("Pell", source, target)
    assert (move.status, move.needs_transcript) == (references.NEW, True)
    references.copy_reference(move, target, "Pell", "Typed.")
    assert target.get_transcript("Pell") == "Typed."
    assert not references.plan_move("Pell", target, source).needs_transcript


def test_a_voice_that_is_no_recording_does_not_move(stores):
    source, target, _wav = stores
    assert references.plan_move("en-us-f", source, target) is None


@pytest.mark.parametrize("name", ["..", "CON", ".hidden", "a:b", ""])
def test_an_unsafe_name_never_reaches_the_target(stores, name):
    source, target, wav = stores
    move = references.ReferenceMove(name, wav("a.wav"), "", references.NEW, False)
    with pytest.raises(ValueError):
        references.copy_reference(move, target, name)
    assert references.free_name(name, target) == "Reference"
    assert not os.path.isdir(target.global_dir)


def test_staging_is_read_before_the_store_and_saves_nothing(stores, tmp_path):
    source, target, wav = stores
    source.save_reference("Pell", wav("a.wav"), "One.")
    move = references.plan_move("Pell", source, target)
    scratch = str(tmp_path / "scratch")
    voice = references.stage(scratch, move, target)
    assert target.find_wav(voice, scratch).startswith(os.path.abspath(scratch))
    assert target.get_transcript(voice, scratch) == "One."
    assert target.list_references() == []


def test_the_voice_and_variants_of_a_character():
    character = Character.from_preset_dict("Pell", {"voice": "Pell"}, backend_id="audio8")
    character.variants = {"angry": "Pell loud", "calm": "Pell"}
    assert references.voice_names(character) == ["Pell", "Pell loud"]


def test_which_engines_have_references():
    assert references.reference_store("audio8") is not None
    assert references.reference_store("kokoro") is None and references.reference_store("nobody") is None
