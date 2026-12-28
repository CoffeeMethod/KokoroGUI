"""Tests for kokoro_gui/daw/auto_split.py's `plan_auto_split_clips` and
kokoro_gui/daw/models.py's `Document.get_character_by_name` (item 7,
"Auto-split on generation + combined-vs-separate clip generation", of the
DAW-for-text remaining-work roadmap). Mirrors tests/daw/test_assign_character.py's
conventions - plain Python, no Qt."""
from kokoro_gui.daw.auto_split import plan_auto_split_clips
from kokoro_gui.daw.models import Character, Document
from kokoro_gui.engine.text_extraction import find_character_fx_spans

# ---------------------------------------------------------------------------
# Document.get_character_by_name
# ---------------------------------------------------------------------------


def test_get_character_by_name_exact_match():
    alice = Character.from_preset_dict("Alice", {})
    doc = Document.from_plain_text("", characters=[alice])
    assert doc.get_character_by_name("Alice") is alice


def test_get_character_by_name_case_insensitive():
    alice = Character.from_preset_dict("Alice", {})
    doc = Document.from_plain_text("", characters=[alice])
    assert doc.get_character_by_name("alice") is alice
    assert doc.get_character_by_name("ALICE") is alice


def test_get_character_by_name_whitespace_tolerant():
    alice = Character.from_preset_dict("Alice", {})
    doc = Document.from_plain_text("", characters=[alice])
    assert doc.get_character_by_name("  Alice  ") is alice


def test_get_character_by_name_no_match_returns_none():
    alice = Character.from_preset_dict("Alice", {})
    doc = Document.from_plain_text("", characters=[alice])
    assert doc.get_character_by_name("Carol") is None
    assert doc.get_character_by_name(None) is None


# ---------------------------------------------------------------------------
# plan_auto_split_clips - combined mode (split_by_paragraph=False)
# ---------------------------------------------------------------------------


def test_combined_mode_one_triple_per_tagged_span():
    alice = Character.from_preset_dict("Alice", {})
    bob = Character.from_preset_dict("Bob", {})
    text = "[Alice]: Hello there.\n\n[Bob]: Hi Alice, how are you?"
    doc = Document.from_plain_text(text, characters=[alice, bob])

    triples, unmatched = plan_auto_split_clips(doc, split_by_paragraph=False)

    spans = find_character_fx_spans(text)
    assert len(spans) == 2
    assert unmatched == []
    assert triples == [
        (spans[0].start, spans[0].end, alice.id),
        (spans[1].start, spans[1].end, bob.id),
    ]


# ---------------------------------------------------------------------------
# plan_auto_split_clips - auto-split mode (split_by_paragraph=True)
# ---------------------------------------------------------------------------


def test_auto_split_mode_splits_a_paragraph_break_into_multiple_triples():
    alice = Character.from_preset_dict("Alice", {})
    bob = Character.from_preset_dict("Bob", {})
    text = (
        "[Alice]: First paragraph.\n\n"
        "Second paragraph for Alice.\n\n"
        "[Bob]: Single paragraph for Bob."
    )
    doc = Document.from_plain_text(text, characters=[alice, bob])

    triples, unmatched = plan_auto_split_clips(doc, split_by_paragraph=True)

    assert unmatched == []
    alice_triples = [t for t in triples if t[2] == alice.id]
    bob_triples = [t for t in triples if t[2] == bob.id]
    assert len(alice_triples) == 2
    assert len(bob_triples) == 1

    # Every triple's offsets round-trip back to non-empty, correctly-placed text.
    for start, end, _character_id in triples:
        assert text[start:end].strip()
    assert triples == sorted(triples, key=lambda t: t[0])


def test_auto_split_mode_skips_empty_paragraphs_within_a_span():
    alice = Character.from_preset_dict("Alice", {})
    bob = Character.from_preset_dict("Bob", {})
    # Four blank-line-separated newlines between the two sentences produce an
    # empty middle "paragraph" per str.split('\n\n') - it must be skipped,
    # not emitted as a zero-width or garbage triple.
    text = "[Alice]: First paragraph.\n\n\n\nSecond paragraph."
    doc = Document.from_plain_text(text, characters=[alice, bob])

    triples, unmatched = plan_auto_split_clips(doc, split_by_paragraph=True)

    assert unmatched == []
    assert len(triples) == 2
    for start, end, character_id in triples:
        assert character_id == alice.id
        assert text[start:end].strip()
        assert start < end


# ---------------------------------------------------------------------------
# unmatched tag names
# ---------------------------------------------------------------------------


def test_unmatched_tag_name_contributes_no_triples_and_is_reported():
    alice = Character.from_preset_dict("Alice", {})
    text = "[Carol]: I have no matching character."
    doc = Document.from_plain_text(text, characters=[alice])

    triples, unmatched = plan_auto_split_clips(doc, split_by_paragraph=False)

    assert triples == []
    assert unmatched == ["Carol"]


def test_unmatched_span_does_not_block_matched_spans():
    alice = Character.from_preset_dict("Alice", {})
    text = "[Carol]: Unknown speaker.\n\n[Alice]: Known speaker."
    doc = Document.from_plain_text(text, characters=[alice])

    triples, unmatched = plan_auto_split_clips(doc, split_by_paragraph=False)

    assert unmatched == ["Carol"]
    assert len(triples) == 1
    assert triples[0][2] == alice.id


# ---------------------------------------------------------------------------
# untagged narration (Decision 2: only default to a single character)
# ---------------------------------------------------------------------------


def test_untagged_text_assigned_to_the_sole_character():
    alice = Character.from_preset_dict("Alice", {})
    text = "Untagged narration with no tags at all."
    doc = Document.from_plain_text(text, characters=[alice])

    triples, unmatched = plan_auto_split_clips(doc, split_by_paragraph=False)

    assert unmatched == []
    assert triples == [(0, len(text), alice.id)]


def test_untagged_text_produces_no_triples_with_zero_characters():
    text = "Untagged narration with no tags at all."
    doc = Document.from_plain_text(text, characters=[])

    triples, unmatched = plan_auto_split_clips(doc, split_by_paragraph=False)

    assert triples == []
    assert unmatched == []


def test_untagged_text_produces_no_triples_with_two_or_more_characters():
    alice = Character.from_preset_dict("Alice", {})
    bob = Character.from_preset_dict("Bob", {})
    text = "Untagged narration with no tags at all."
    doc = Document.from_plain_text(text, characters=[alice, bob])

    triples, unmatched = plan_auto_split_clips(doc, split_by_paragraph=False)

    assert triples == []
    assert unmatched == []


def test_untagged_gap_before_a_tagged_span_with_sole_character():
    alice = Character.from_preset_dict("Alice", {})
    text = "Untagged intro.\n\n[Alice]: Tagged block."
    doc = Document.from_plain_text(text, characters=[alice])

    triples, unmatched = plan_auto_split_clips(doc, split_by_paragraph=False)

    assert unmatched == []
    spans = find_character_fx_spans(text)
    assert len(spans) == 1
    gap_text = text[: spans[0].start]
    assert triples == [
        (0, len(gap_text), alice.id),
        (spans[0].start, spans[0].end, alice.id),
    ]


def test_whitespace_only_gap_is_skipped():
    alice = Character.from_preset_dict("Alice", {})
    text = "   \n\n[Alice]: Tagged block."
    doc = Document.from_plain_text(text, characters=[alice])

    triples, unmatched = plan_auto_split_clips(doc, split_by_paragraph=False)

    assert unmatched == []
    spans = find_character_fx_spans(text)
    assert triples == [(spans[0].start, spans[0].end, alice.id)]


# ---------------------------------------------------------------------------
# [pause:x] markers (phase 2, A1)
# ---------------------------------------------------------------------------


def test_pause_marker_before_a_tag_is_left_untagged_and_gaps_the_next_clip():
    from kokoro_gui.daw.auto_split import plan_pause_gaps

    alice = Character.from_preset_dict("Alice", {})
    bob = Character.from_preset_dict("Bob", {})
    text = "[Alice]: Hello there.\n[pause:1.5]\n[Bob]: Hi."
    doc = Document.from_plain_text(text, characters=[alice, bob])

    triples, _ = plan_auto_split_clips(doc, split_by_paragraph=False)

    assert all("[pause" not in text[s:e] for s, e, _c in triples)
    bob_start = text.index("[Bob]")
    assert triples[-1][0] == bob_start
    assert plan_pause_gaps(doc, triples) == {bob_start: 1.5}


def test_inline_pause_marker_splits_the_range():
    from kokoro_gui.daw.auto_split import plan_pause_gaps

    alice = Character.from_preset_dict("Alice", {})
    text = "One sentence. [pause:0.5] Another one."
    doc = Document.from_plain_text(text, characters=[alice])

    triples, _ = plan_auto_split_clips(doc, split_by_paragraph=False)

    assert [text[s:e].strip() for s, e, _c in triples] == ["One sentence.", "Another one."]
    second_start = triples[1][0]
    assert plan_pause_gaps(doc, triples) == {second_start: 0.5}


def test_text_without_pause_markers_plans_as_before():
    from kokoro_gui.daw.auto_split import plan_pause_gaps

    alice = Character.from_preset_dict("Alice", {})
    doc = Document.from_plain_text("Plain narration.", characters=[alice])
    triples, _ = plan_auto_split_clips(doc, split_by_paragraph=False)
    assert triples == [(0, len("Plain narration."), alice.id)]
    assert plan_pause_gaps(doc, triples) == {}


# ---------------------------------------------------------------------------
# plan_tag_fx (grill TE12)
# ---------------------------------------------------------------------------


def test_plan_tag_fx_maps_each_triple_inside_a_tagged_span_to_its_fx():
    from kokoro_gui.daw.auto_split import plan_tag_fx

    alice = Character.from_preset_dict("Alice", {})
    bob = Character.from_preset_dict("Bob", {})
    text = "[Alice:Radio]: One.\n\nTwo.\n\n[Bob]: Three."
    doc = Document.from_plain_text(text, characters=[alice, bob])

    triples, _unmatched = plan_auto_split_clips(doc, split_by_paragraph=True)
    fx = plan_tag_fx(doc, triples)

    starts = [t[0] for t in triples]
    assert len(triples) == 3
    assert fx == {starts[0]: "Radio", starts[1]: "Radio"}


def test_assign_character_command_sets_and_undoes_clip_overrides():
    from kokoro_gui.daw.undo import AssignCharacterCommand

    alice = Character.from_preset_dict("Alice", {})
    doc = Document.from_plain_text("[Alice:Radio]: Hi.", characters=[alice])
    doc.undo_stack.push(AssignCharacterCommand(0, len(doc.text), alice.id, clip_overrides={"fx_preset": "Radio"}))
    assert doc.clips[0].overrides == {"fx_preset": "Radio"}
    doc.undo_stack.undo()
    assert doc.clips == []
    doc.undo_stack.redo()
    assert doc.clips[0].overrides == {"fx_preset": "Radio"}


# ---------------------------------------------------------------------------
# tag options (plan 24): `[Name, overlap:0.3]:`
# ---------------------------------------------------------------------------


def test_a_tag_with_options_still_matches_its_character():
    sam = Character.from_preset_dict("Sam", {})
    doc = Document.from_plain_text("[Sam, overlap:0.3]: right, exactly.", characters=[sam])
    triples, unmatched = plan_auto_split_clips(doc, split_by_paragraph=False)
    assert unmatched == []
    assert [t[2] for t in triples] == [sam.id]


def test_plan_tag_overrides_gives_the_overlap_to_the_first_range_of_a_span():
    from kokoro_gui.daw.auto_split import plan_tag_overrides

    alice = Character.from_preset_dict("Alice", {})
    sam = Character.from_preset_dict("Sam", {})
    text = "[Alice]: A long line.\n\n[Sam:Radio, overlap:0.3]: One.\n\nTwo."
    doc = Document.from_plain_text(text, characters=[alice, sam])

    triples, _unmatched = plan_auto_split_clips(doc, split_by_paragraph=True)
    overrides = plan_tag_overrides(doc, triples)

    starts = [t[0] for t in triples]
    assert len(triples) == 3
    assert overrides == {starts[1]: {"overlap_s": 0.3}}


def test_plan_tag_option_warnings_name_each_problem_once():
    from kokoro_gui.daw.auto_split import plan_tag_option_warnings

    sam = Character.from_preset_dict("Sam", {})
    doc = Document.from_plain_text("[Sam, mood:calm]: One.\n\n[Sam, mood:calm, overlap:x]: Two.", characters=[sam])
    problems = plan_tag_option_warnings(doc)
    assert len(problems) == 2
    assert "mood" in problems[0] and "overlap" in problems[1]
    assert plan_tag_option_warnings(Document.from_plain_text("[Sam]: One.", characters=[sam])) == []


# ---------------------------------------------------------------------------
# text no clip speaks (grill PG35)
# ---------------------------------------------------------------------------


def _ann_and_bob():
    return Character.from_preset_dict("Ann", {}), Character.from_preset_dict("Bob", {})


def test_a_fallback_character_takes_the_untagged_text_of_a_document_with_several():
    ann, bob = _ann_and_bob()
    doc = Document.from_plain_text("It was late.\n\n[Bob]: Hello.\n\n[Carol]: Who?", characters=[ann, bob])

    triples, unmatched = plan_auto_split_clips(doc, split_by_paragraph=False, fallback_character_id=ann.id)

    assert [(doc.text[s:e].strip(), cid) for s, e, cid in triples] == [
        ("It was late.", ann.id), ("[Bob]: Hello.", bob.id)]
    assert unmatched == ["Carol"]
    # Without one, untagged text still waits for a single-character document.
    triples, _unmatched = plan_auto_split_clips(doc, split_by_paragraph=False)
    assert [cid for _s, _e, cid in triples] == [bob.id]


def test_a_fallback_plan_goes_around_subproject_lines_and_skips_ranges_without_words():
    ann, bob = _ann_and_bob()
    text = "Before.\n\n\n\nAfter.\n\n[Bob]:\n\n[Bob]: * * *"
    doc = Document.from_plain_text(text, characters=[ann, bob])
    doc.insert_nested_clip(len("Before.\n\n"), {"kind": "embedded", "id": "x"}, "Chapter 1")

    for by_paragraph in (False, True):
        triples, _unmatched = plan_auto_split_clips(doc, by_paragraph, fallback_character_id=ann.id)
        assert [(doc.text[s:e].strip(), cid) for s, e, cid in triples] == [("Before.", ann.id), ("After.", ann.id)]
        assert not any(doc.overlaps_nested(s, e) for s, e, _cid in triples)


def test_has_unspoken_text():
    from kokoro_gui.daw.auto_split import has_unspoken_text

    ann, _bob = _ann_and_bob()

    def doc(text):
        return Document.from_plain_text(text, characters=[ann])

    assert has_unspoken_text(doc("Hello."))
    assert has_unspoken_text(doc("[Nobody]: Hello."))
    for silent in ("", " \n\n ", "[pause:2]", "* * *", "[Ann]:"):
        assert not has_unspoken_text(doc(silent)), silent

    only_nested = doc("")
    only_nested.insert_nested_clip(0, {"kind": "embedded", "id": "x"}, "Chapter 1")
    assert not has_unspoken_text(only_nested)
    beside_nested = doc("Part one.\n\n")
    beside_nested.insert_nested_clip(11, {"kind": "embedded", "id": "x"}, "Chapter 1")
    assert has_unspoken_text(beside_nested)

    partly = doc("Hello. World.")
    partly.assign_character_to_range(0, 6, ann.id)
    assert not has_unspoken_text(partly)


def test_auto_split_commands_carry_pauses_fx_and_options():
    from kokoro_gui.daw.auto_split import auto_split_commands

    ann, bob = _ann_and_bob()
    doc = Document.from_plain_text("[Ann:Radio]: One.\n\n[pause:2]\n\n[Bob:Gone, overlap:0.3]: Two.",
                                   characters=[ann, bob])
    triples, _unmatched = plan_auto_split_clips(doc, split_by_paragraph=False)

    commands, missing = auto_split_commands(doc, triples, {"Radio"})

    assert missing == ["Gone"]
    assert [c.character_id for c in commands] == [ann.id, bob.id]
    assert [c.clip_overrides for c in commands] == [{"fx_preset": "Radio"}, {"overlap_s": 0.3}]
    assert [c.clip_fields for c in commands] == [{}, {"gap_before_s": 2.0}]
