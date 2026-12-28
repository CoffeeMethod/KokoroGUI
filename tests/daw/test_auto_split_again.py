"""A second Auto-split (grill PG36): a clip whose text hasn't changed keeps its
settings, audio and speaker, and only new or edited text is split."""
from kokoro_gui.daw.auto_split import auto_split_commands, plan_auto_split_clips, split_clips_by_edit
from kokoro_gui.daw.models import CLIP_STAMP, IMPORTED, Character, Clip, Document, Run, Segment
from kokoro_gui.daw.serialization import document_from_dict, document_to_dict
from kokoro_gui.daw.undo import AssignCharacterCommand

ANN = "[Ann]: The lights went out."
BOB = "[Bob]: One by one."


def _doc(text, names=("Ann", "Bob")):
    document = Document(characters=[Character(name=name) for name in names])
    document.text = text
    return document


def _split(document, by_paragraph=True, fx=()):
    triples, unmatched = plan_auto_split_clips(document, by_paragraph)
    commands, _missing = auto_split_commands(document, triples, set(fx))
    for command in commands:
        document.undo_stack.push(command)
    return commands, unmatched


def _type(document, position, text, removed=0):
    now = document.text
    document.replace_text(position, removed, len(text), now[:position] + text + now[position + removed:])


def _clips(document):
    names = {c.id: c.name for c in document.characters}
    clips = sorted(document.clips, key=lambda c: document.clip_extent(c.id))
    return [(document.clip_text(c).strip(), names.get(c.character_id)) for c in clips]


def _at(document, needle):
    return next(c for c in document.clips if needle in document.clip_text(c))


def test_nothing_changed_means_nothing_happens():
    document = _doc(f"{ANN}\n\n{BOB}")
    _split(document)
    _at(document, "lights").overrides["speed"] = 1.3
    before = document_to_dict(document)
    assert _split(document) == ([], [])
    assert _split(document, by_paragraph=False) == ([], [])
    assert document_to_dict(document) == before


def test_a_speaker_chosen_by_hand_stays_but_an_edited_tag_counts():
    document = _doc(f"{ANN}\n\n{BOB}")
    _split(document)
    bob = document.characters[1].id
    _at(document, "lights").character_id = bob
    _split(document)
    assert _clips(document) == [(ANN, "Bob"), (BOB, "Bob")]

    _type(document, document.text.index("Bob]"), "Ann", removed=3)
    _split(document)
    assert _clips(document) == [(ANN, "Bob"), ("[Ann]: One by one.", "Ann")]


def test_a_paragraph_typed_after_a_clip_is_the_only_new_clip():
    document = _doc(ANN)
    _split(document)
    clip = _at(document, "lights")
    clip.overrides["speed"], clip.note = 1.3, "keep"
    clip.segments = [Segment(text="The lights went out.", cache_key="k")]
    _type(document, len(document.text), "\n\nThen it rained.")
    assert document.clip_text(clip).endswith("rained.")

    _split(document)
    assert _clips(document) == [(ANN, "Ann"), ("Then it rained.", "Ann")]
    assert _at(document, "lights") is document.get_clip(clip.id)
    assert (clip.overrides["speed"], clip.note, len(clip.segments)) == (1.3, "keep", 1)
    assert _split(document)[0] == []


def test_a_paragraph_typed_before_a_clip_leaves_it_whole():
    document = _doc("The lights went out.", names=("Ann",))
    _split(document)
    clip = document.clips[0]
    _type(document, 0, "It was late.\n\n")
    _split(document)
    assert _clips(document) == [("It was late.", "Ann"), ("The lights went out.", "Ann")]
    assert document.clip_text(document.get_clip(clip.id)) == "The lights went out."


def test_new_text_on_the_same_line_starts_right_after_the_clip():
    document = _doc("hello world", names=("Ann",))
    document.undo_stack.push(AssignCharacterCommand(0, 5, document.characters[0].id))
    assert plan_auto_split_clips(document, True)[0] == [(5, 11, document.characters[0].id)]


def test_a_typo_fix_keeps_the_clip_and_its_settings():
    document = _doc(ANN)
    _split(document)
    clip = document.clips[0]
    clip.overrides["speed"] = 1.3
    _type(document, document.text.index("lights"), "l1ghts", removed=6)
    _split(document)
    assert document.clips == [clip] and clip.overrides["speed"] == 1.3
    assert split_clips_by_edit(document)[1] == []


def test_a_tagged_line_typed_inside_a_clip_goes_to_its_speaker():
    document = _doc("[Ann]: First.\n\nLast.")
    _split(document, by_paragraph=False)
    clip = document.clips[0]
    clip.overrides["speed"] = 1.3
    _type(document, document.text.index("\n\nLast"), f"\n{BOB}")
    _split(document, by_paragraph=False)
    assert _clips(document) == [("[Ann]: First.", "Ann"), (f"{BOB}\n\nLast.", "Bob")]
    assert document.get_clip(clip.id) is clip and clip.overrides["speed"] == 1.3


def test_an_edited_clip_keeps_text_the_plan_gives_to_nobody():
    document = _doc("Some narration.")  # two characters, so no narrator
    ann, _bob = document.characters
    document.undo_stack.push(AssignCharacterCommand(0, len(document.text), ann.id))
    clip = document.clips[0]
    _type(document, len(document.text), f"\n{BOB}")
    _split(document)
    assert _clips(document) == [("Some narration.", "Ann"), (BOB, "Bob")]
    assert document.clip_text(document.get_clip(clip.id)).strip() == "Some narration."


def test_a_recording_keeps_its_speaker_after_a_tagged_line():
    document = _doc("")
    ann, bob = document.characters
    clip = Clip(character_id=ann.id, source=IMPORTED)
    document.runs = [Run(text=f"{BOB}\n\n"), Run(text="What was said.", clip_id=clip.id, kind=IMPORTED)]
    document.clips = [clip]
    _split(document, by_paragraph=False)
    assert _clips(document) == [(BOB, "Bob"), ("What was said.", "Ann")]


def test_clips_split_and_joined_by_hand_stay_that_way():
    document = _doc("[Ann]: One.\n\n[Ann]: Two.\n\n[Ann]: Three four.")
    _split(document)
    document.join_clips(_at(document, "One").id, _at(document, "Two").id)
    document.split_clip(_at(document, "Three").id, document.text.index("four"))
    before = _clips(document)
    assert _split(document) == ([], [])
    assert _clips(document) == before and len(before) == 3


def test_clips_from_an_older_project_stay_unless_a_tag_was_typed_inside():
    document = _doc(f"{ANN}\n\n{BOB}")
    _split(document)
    for clip in document.clips:
        clip.extra = {}
    _at(document, "lights").character_id = document.characters[1].id
    assert _split(document)[0] == []

    _type(document, document.text.index(BOB) - 2, "\n[Ann]: Wait.")
    _split(document)
    assert _clips(document) == [(ANN, "Bob"), ("[Ann]: Wait.", "Ann"), (BOB, "Bob")]


def test_a_pause_reaches_an_unchanged_clip_unless_its_gap_was_set_by_hand():
    document = _doc(f"{ANN}\n[pause:1]\n{BOB}")
    _split(document)
    bob = _at(document, "One by one")
    assert bob.gap_before_s == 1.0

    _type(document, document.text.index("pause:1") + 6, "2", removed=1)
    _split(document)
    assert bob.gap_before_s == 2.0

    bob.gap_before_s = 0.4
    _type(document, document.text.index("pause:2") + 6, "3", removed=1)
    assert _split(document)[0] == [] and bob.gap_before_s == 0.4


def test_an_unchanged_clip_takes_the_pause_and_the_tag_options_of_its_line():
    document = _doc("[Ann]: Before.\n\n[pause:2]\n\n[Bob, overlap:0.3]: One.")
    _split(document)
    one = _at(document, "One")
    _type(document, len(document.text), "\n\nTwo.")
    _split(document)
    two = _at(document, "Two")
    assert (one.gap_before_s, one.overrides["overlap_s"]) == (2.0, 0.3)
    assert two is not one and two.gap_before_s is None and "overlap_s" not in two.overrides


def test_an_fx_typed_into_a_tag_reaches_the_clip():
    document = _doc(ANN)
    _split(document)
    clip = document.clips[0]
    clip.overrides["speed"] = 1.3
    _type(document, document.text.index("]"), ":Radio")
    _split(document, fx=("Radio",))
    assert document.clips == [clip] and clip.overrides == {"speed": 1.3, "fx_preset": "Radio"}


def test_an_unknown_speaker_is_not_reported_for_an_unchanged_clip():
    document = _doc("[Zed]: Hello.")
    document.undo_stack.push(AssignCharacterCommand(0, len(document.text), document.characters[0].id))
    assert _split(document) == ([], [])


def test_undo_and_redo_of_a_second_split():
    document = _doc(ANN)
    _split(document)
    document.clips[0].overrides["speed"] = 1.3
    _type(document, len(document.text), f"\n\nMore.\n\n{BOB}")
    before = document_to_dict(document)
    commands, _unmatched = _split(document)
    after = _clips(document)
    assert after == [(ANN, "Ann"), ("More.", "Ann"), (BOB, "Bob")]
    for _ in commands:
        document.undo_stack.undo()
    assert document_to_dict(document) == before
    for _ in commands:
        document.undo_stack.redo()
    assert _clips(document) == after and _at(document, "lights").overrides["speed"] == 1.3


def test_the_mark_survives_a_save_and_is_optional():
    document = _doc(ANN)
    _split(document)
    data = document_to_dict(document)
    assert CLIP_STAMP in data["clips"][0]
    loaded = document_from_dict(data)
    assert split_clips_by_edit(loaded)[1] == [] and loaded.clips[0].extra == document.clips[0].extra
    del data["clips"][0][CLIP_STAMP]
    assert document_from_dict(data).clips[0].extra == {}
