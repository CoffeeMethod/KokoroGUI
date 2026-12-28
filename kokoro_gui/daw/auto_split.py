"""Auto-split planning (item 7, "Auto-split on generation + combined-vs-
separate clip generation", of the DAW-for-text remaining-work roadmap):
turns a `[Speaker:FX]:`-tagged document (and, optionally, its untagged
narration) into a list of `(start, end, character_id)` triples ready to feed
into `Document.assign_character_to_range`-shaped calls - the automated
equivalent of invoking the transcript panel's Characters menu once per tag
(or, in "auto-split" mode, once per paragraph within each tag's span).

Pure planning, no Qt: `plan_auto_split_clips` never mutates `document` - the
caller (`QtTTSApp.auto_split_and_generate`) applies the plan by pushing one
`AssignCharacterCommand` (kokoro_gui/daw/undo.py) per triple, in ascending
`start` order, so the result is undoable like every other clip-creating
action in the app. Applying them in that order against the same, unchanging
`document.text` is safe: none of these commands are text edits, so no
triple's offsets are invalidated by an earlier one being applied first (see
`Document.assign_character_to_range`'s docstring - it only adds/removes/
splits clips, never touches `document.text`).

Two decisions this module encodes (settled in the roadmap's item 7 write-up,
not re-derived here):

- "Combined" mode = one triple per matched `[Speaker:FX]:` span (the whole
  block of text between one tag and the next, tag markup included - exactly
  `find_character_fx_spans`'s own `(start, end)`). "Auto-split" mode = the
  same spans, each additionally split on blank-line/paragraph boundaries -
  the same splitting convention `TextExtractionMixin.smart_split` uses for
  `\n\n`, replicated here (`_paragraph_ranges` below) with real offsets into
  the original document text rather than `smart_split`'s own detached text
  pieces, and skipping empty/whitespace-only pieces exactly like
  `smart_split`'s own `[c for c in chunks if c.strip()]` does.
- Untagged narration only gets auto-clipped when `document.characters` has
  EXACTLY ONE character - use that one, unambiguously. Zero or two-or-more
  characters leaves untagged stretches without a clip, exactly matching
  today's existing "some text just has no clip" state for text nobody's
  manually assigned a character to. Generating a subproject whose text no
  clip speaks (`has_unspoken_text`, grill PG35) passes a narrator as
  `fallback_character_id`, who then gets the untagged text whatever the
  number of characters.
"""
from __future__ import annotations

import copy
import re
from bisect import bisect_left, bisect_right

from kokoro_gui.engine.text_extraction import (
    PAUSE_MARKER_PATTERN, find_character_fx_spans, strip_markup, tag_overrides,
)

_PAUSE_MARKER = re.compile(PAUSE_MARKER_PATTERN)


def find_pause_markers(text: str) -> list:
    """`[(start, end, seconds)]` for every `[pause:x]` in `text`."""
    return [(m.start(), m.end(), float(m.group(1))) for m in _PAUSE_MARKER.finditer(text)]


def _has_words(text: str) -> bool:
    """Whether `text` has something to say once its tags and pause markers
    are gone: a letter or a digit, not only spaces, dashes or "* * *"."""
    return any(ch.isalnum() for ch in strip_markup(text))


def unassigned_text(document) -> str:
    """The text of `document` that no clip owns."""
    return "\n".join(run.text for run in document.runs if run.clip_id is None)


def has_unspoken_text(document) -> bool:
    """True when `document` has words and no clip that speaks: a chapter as
    the EPUB import leaves it. Subprojects and music beds don't speak its
    text, so they don't count; one spoken or recorded clip makes it a partly
    assigned document, whose loose text is left alone."""
    from kokoro_gui.daw.models import PLACEHOLDER

    if any(run.clip_id is not None and run.kind != PLACEHOLDER for run in document.runs):
        return False
    return any(run.clip_id is None and _has_words(run.text) for run in document.runs)


def _speech_clips(document) -> list:
    """`(start, end, clip)` of every clip that isn't a subproject's or a music
    bed's line, in text order."""
    out = []
    for clip in document.clips:
        extent = None if clip.has_placeholder else document.clip_extent(clip.id)
        if extent is not None:
            out.append((extent[0], extent[1], clip))
    out.sort(key=lambda c: c[0])
    return out


def split_clips_by_edit(document) -> tuple:
    """`(unchanged, edited)`, each `(start, end, clip)` in text order, for a
    second Auto-split (grill PG36). A clip is unchanged while its text is what
    it was made for (`models.CLIP_STAMP`), and a recording always is. A clip
    with no stamp, from an older project, counts as edited only when a
    speaker tag starts inside it."""
    from kokoro_gui.daw.models import CLIP_STAMP, IMPORTED, text_stamp

    text = document.text
    tags = [span.start for span in find_character_fx_spans(text)]
    unchanged, edited = [], []
    for start, end, clip in _speech_clips(document):
        stamp = clip.extra.get(CLIP_STAMP)
        if clip.source == IMPORTED:
            same = True
        elif isinstance(stamp, str):
            same = stamp == text_stamp(document.clip_text(clip))
        else:
            same = bisect_right(tags, start) == bisect_left(tags, end)
        (unchanged if same else edited).append((start, end, clip))
    return unchanged, edited


def _without_blank_lines(text: str, start: int, end: int) -> tuple:
    """`(start, end)` without the line breaks at its ends, which are the
    paragraph gap to its neighbour. A space on the same line stays."""
    piece = text[start:end]
    lead = piece[:len(piece) - len(piece.lstrip())].rfind("\n") + 1
    trail = piece[len(piece.rstrip()):].find("\n")
    return start + lead, end if trail < 0 else start + len(piece.rstrip()) + trail


def _cut_ranges(text: str, triples: list, blocked: list, borders: list, drop_wordless: bool = False) -> list:
    """The planned ranges without the `(start, end)` stretches in `blocked`,
    and cut where a stretch in `borders` starts or ends. A cut piece loses the
    blank lines at its ends, and one with no words is dropped (with `drop_wordless`, a whole range too)."""
    stops = sorted([(s, e, False) for s, e in blocked] + [(s, e, True) for s, e in borders])
    ends = [e for _s, e, _keep in stops]
    out = []
    for start, end, character_id in triples:
        pieces = []
        cursor = start
        index = bisect_right(ends, start)
        while index < len(stops) and stops[index][0] < end:
            s_start, s_end, keep = stops[index]
            pieces.append((cursor, max(cursor, s_start)))
            if keep:
                pieces.append((max(cursor, s_start), min(end, s_end)))
            cursor = max(cursor, min(end, s_end))
            index += 1
        pieces.append((cursor, end))
        for p_start, p_end in pieces:
            piece = text[p_start:p_end]
            if (p_start, p_end) == (start, end) and not drop_wordless:
                out.append((start, end, character_id))
            elif _has_words(piece):
                if (p_start, p_end) != (start, end):
                    p_start, p_end = _without_blank_lines(text, p_start, p_end)
                out.append((p_start, p_end, character_id))
    return out


def _placeholder_ranges(document) -> list:
    """`(start, end)` of each subproject and music bed line."""
    from kokoro_gui.daw.models import PLACEHOLDER

    out = []
    pos = 0
    for run in document.runs:
        if run.kind == PLACEHOLDER:
            out.append((pos, pos + len(run.text)))
        pos += len(run.text)
    return out


def _carve_pauses(text: str, triples: list, unchanged=()) -> tuple:
    """Cuts every `[pause:x]` marker out of the planned ranges, so a marker
    stays in the transcript as untagged text and is never spoken. A marker
    inside a range splits it in two. Returns `(triples, gaps)`: `gaps` maps
    a resulting range's start to the pause that precedes it, which becomes
    that clip's `gap_before_s`. A pause before one of the `unchanged` clips is
    that clip's, so no later range gets it."""
    markers = find_pause_markers(text)
    if not markers:
        return triples, {}
    out = []
    gaps = {}
    pending = None  # (where the marker ends, seconds)
    index = 0
    clip_starts = [start for start, _end, _clip in unchanged]

    def emit(start, end, character_id):
        nonlocal pending
        if not text[start:end].strip():
            return
        out.append((start, end, character_id))
        if pending is not None:
            if bisect_left(clip_starts, pending[0]) == bisect_left(clip_starts, start):
                gaps[start] = pending[1]
            pending = None

    for start, end, character_id in sorted(triples, key=lambda t: t[0]):
        while index < len(markers) and markers[index][0] < start:
            pending = markers[index][1:]
            index += 1
        cursor = start
        while index < len(markers) and markers[index][1] <= end:
            m_start, m_end, seconds = markers[index]
            emit(cursor, m_start, character_id)
            pending = (m_end, seconds)
            cursor = m_end
            index += 1
        emit(cursor, end, character_id)
    return out, gaps


def plan_pause_gaps(document, triples: list) -> dict:
    """`{start: seconds}` for the planned ranges a `[pause:x]` precedes,
    from `plan_auto_split_clips`'s triples (which have the markers carved
    out already). The caller hands each as `gap_before_s` to the
    `AssignCharacterCommand` that creates that clip."""
    return _carve_pauses(document.text, triples, split_clips_by_edit(document)[0])[1]


def plan_tag_fx(document, triples: list) -> dict:
    """`{start: fx_name}` for the planned ranges that sit inside a
    `[Name:FX]:` span, from `plan_auto_split_clips`'s triples. The caller
    sets each as the new clip's `overrides["fx_preset"]` (grill TE12)."""
    spans = [s for s in find_character_fx_spans(document.text) if s.fx_name]
    fx = {}
    for start, _end, _character_id in triples:
        for span in spans:
            if span.start <= start < span.end:
                fx[start] = span.fx_name
                break
    return fx


def plan_tag_overrides(document, triples: list) -> dict:
    """`{start: overrides}` for the planned ranges a tag's options set, from
    `plan_auto_split_clips`'s triples. `[Sam, overlap:0.3]:` gives the clip
    `{"overlap_s": 0.3}`. A tag's options belong to the clip that starts its
    line, so with "Split by paragraph" only the span's first range gets them
    (the later paragraphs follow it in order). The caller merges each into
    the new clip's overrides."""
    out = {}
    unchanged = split_clips_by_edit(document)[0]
    for span in find_character_fx_spans(document.text):
        overrides, _problems = tag_overrides(span.options)
        if not overrides:
            continue
        inside = [start for start, _end, _character_id in triples if span.start <= start < span.end]
        # An unchanged clip that starts the line has them already.
        if inside and not any(span.start <= start < min(inside) for start, _end, _clip in unchanged):
            out[min(inside)] = overrides
    return out


def plan_tag_option_warnings(document) -> list:
    """The problems `tag_overrides` finds in the document's tags (an unknown
    key, a value that isn't a number), each once, in text order."""
    seen = []
    for span in find_character_fx_spans(document.text):
        for problem in tag_overrides(span.options)[1]:
            if problem not in seen:
                seen.append(problem)
    return seen


def _assign(start, end, character_id, gap=None, overrides=None, fx_override=None):
    from kokoro_gui.daw.models import CLIP_GAP
    from kokoro_gui.daw.undo import AssignCharacterCommand

    fields = {} if gap is None else {"gap_before_s": gap}
    if fx_override is not None:
        fields["fx_override"] = fx_override
    return AssignCharacterCommand(start, end, character_id, clip_fields=fields or None, clip_overrides=overrides or None,
                                  clip_extra=None if gap is None else {CLIP_GAP: gap})


def _gap_commands(clip, gap) -> list:
    """Gives a clip that stays the pause before it, unless its gap was set by
    hand."""
    from kokoro_gui.daw.models import CLIP_GAP
    from kokoro_gui.daw.undo import SetFieldCommand

    if gap is None or gap == clip.gap_before_s or clip.gap_before_s not in (None, clip.extra.get(CLIP_GAP)):
        return []
    return [SetFieldCommand("clip", clip.id, "gap_before_s", gap),
            SetFieldCommand("clip", clip.id, "extra", gap, key=CLIP_GAP)]


def _edited_clip_commands(text, extent, clip, pieces, settings, gaps) -> list:
    """What becomes of an edited clip: it keeps one stretch of its text, with
    its settings and audio, and the others become clips. It keeps the stretch
    it was made for (without a stamp, the text before the typed tag), else text the plan gives to nobody, else the first one
    its character speaks. When every piece goes to someone else it is gone.
    A new clip of the same character carries the old one's settings."""
    from kokoro_gui.daw.models import _SLOT_KEYS, CLIP_STAMP, text_stamp
    from kokoro_gui.daw.undo import SetFieldCommand, TrimClipCommand

    stretches = list(pieces)
    cursor = extent[0]
    for start, end in [(s, e) for s, e, _cid in pieces] + [(extent[1], extent[1])]:
        if _has_words(text[cursor:start]):
            stretches.append((*_without_blank_lines(text, cursor, start), None))
        cursor = end
    stretches.sort(key=lambda s: s[0])
    stamp = clip.extra.get(CLIP_STAMP)
    if isinstance(stamp, str):
        same_text = next((s for s in stretches if text_stamp(text[s[0]:s[1]]) == stamp), None)
    else:
        same_text = stretches[0]
    keep = (same_text or next((s for s in stretches if s[2] is None), None)
            or next((s for s in stretches if s[2] == clip.character_id), None))
    commands = []
    if keep is not None:
        commands.append(TrimClipCommand(clip.id, keep[0], keep[1]))
        if keep is not same_text:
            commands.extend(SetFieldCommand("clip", clip.id, "overrides", value, key=key)
                            for key, value in settings.get(keep[0], {}).items() if clip.overrides.get(key) != value)
        commands.extend(_gap_commands(clip, gaps.get(keep[0])))
    carried = {key: copy.deepcopy(value) for key, value in clip.overrides.items() if key not in _SLOT_KEYS}
    for stretch in stretches:
        if stretch is keep:
            continue
        start, end, character_id = stretch
        own = character_id in (None, clip.character_id)
        commands.append(_assign(start, end, clip.character_id if own else character_id, gaps.get(start),
                                {**(carried if own else {}), **settings.get(start, {})},
                                copy.deepcopy(clip.fx_override) if own else None))
    return commands


def auto_split_commands(document, triples: list, known_fx) -> tuple:
    """`(commands, missing_fx)`: what makes the ranges of
    `plan_auto_split_clips` into clips, in order, each carrying the pause
    before it, its tag's FX and its tag's options. A range in an edited clip
    goes through `_edited_clip_commands`, and an unchanged clip only gets the
    pause a marker puts before it. An FX name that isn't in `known_fx` is left
    off its clip and listed in `missing_fx`, sorted."""
    text = document.text
    unchanged, edited = split_clips_by_edit(document)
    gaps = plan_pause_gaps(document, triples)
    tag_fx = plan_tag_fx(document, triples)
    tag_options = plan_tag_overrides(document, triples)
    settings = {}
    for start, _end, _character_id in triples:
        settings[start] = {"fx_preset": tag_fx[start]} if tag_fx.get(start) in known_fx else {}
        settings[start].update(tag_options.get(start, {}))

    commands = []
    if unchanged:
        ends = [(m_end, seconds) for _m_start, m_end, seconds in find_pause_markers(text)]
        for start, _end, clip in unchanged:
            index = bisect_right(ends, (start, float("inf"))) - 1
            if index >= 0 and not text[ends[index][0]:start].strip():
                commands.extend(_gap_commands(clip, ends[index][1]))
    inside: dict = {}
    starts = [start for start, _end, _clip in edited]
    for triple in triples:
        at = bisect_right(starts, triple[0]) - 1
        if at >= 0 and triple[0] < edited[at][1]:
            inside.setdefault(at, []).append(triple)
        else:
            commands.append(_assign(*triple, gaps.get(triple[0]), settings[triple[0]]))
    for at, pieces in inside.items():
        start, end, clip = edited[at]
        commands.extend(_edited_clip_commands(text, (start, end), clip, pieces, settings, gaps))
    return commands, sorted({name for name in tag_fx.values() if name not in known_fx})


def _paragraph_ranges(text: str, base_offset: int) -> list:
    """Splits `text` (a substring of the document starting at `base_offset`
    in the document's own coordinates) into `(start, end)` ranges on
    `smart_split`'s `text.split('\n\n')` boundary rule, translated back into
    absolute document offsets, skipping empty/whitespace-only pieces."""
    ranges = []
    cursor = base_offset
    pieces = text.split("\n\n")
    for i, piece in enumerate(pieces):
        piece_start = cursor
        piece_end = cursor + len(piece)
        if piece.strip():
            ranges.append((piece_start, piece_end))
        cursor = piece_end
        if i < len(pieces) - 1:
            cursor += 2  # the "\n\n" separator consumed by str.split, restored
    return ranges


def _is_blank(text: str, start: int, end: int) -> bool:
    return start >= end or not text[start:end].strip()


def _untagged_gaps(text: str, covered: list) -> list:
    """The complement of `covered` (a list of `(start, end)` ranges, already
    in ascending offset order since `find_character_fx_spans` returns
    offset-ordered spans) within `[0, len(text))`."""
    gaps = []
    cursor = 0
    for start, end in covered:
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < len(text):
        gaps.append((cursor, len(text)))
    return gaps


def plan_auto_split_clips(document, split_by_paragraph: bool, fallback_character_id=None):
    """`fallback_character_id` speaks the untagged text; without it, only a
    document with exactly one character has its untagged text planned. With
    it, text around a subproject's or a music bed's line is planned too
    instead of the whole range being dropped.

    Clips that are there already count (grill PG36): the text of an unchanged
    one is never planned, and a range is cut where an edited one starts or
    ends (`split_clips_by_edit`).

    Returns `(triples, unmatched_span_names)`:

    - `triples`: `list[(start, end, character_id)]`, ascending `start` order.
    - `unmatched_span_names`: the `speaker_name` of every tagged span that
      matched no existing `Character` (via `Document.get_character_by_name`)
      - those spans contribute zero triples and never raise; the caller
      surfaces this list as a warning rather than silently dropping it.
    """
    text = document.text
    spans = find_character_fx_spans(text)
    unchanged, edited = split_clips_by_edit(document)

    triples = []
    unmatched = []
    covered = []

    for span in spans:
        covered.append((span.start, span.end))
        character = document.get_character_by_name(span.speaker_name)
        if character is None:
            if not any(start <= span.start and _is_blank(text, end, span.end) for start, end, _clip in unchanged):
                unmatched.append(span.speaker_name)
            continue

        if split_by_paragraph:
            for p_start, p_end in _paragraph_ranges(text[span.start:span.end], span.start):
                triples.append((p_start, p_end, character.id))
        else:
            triples.append((span.start, span.end, character.id))

    narrator_id = fallback_character_id
    if narrator_id is None and len(document.characters) == 1:
        narrator_id = document.characters[0].id
    if narrator_id is not None:
        for gap_start, gap_end in _untagged_gaps(text, covered):
            if split_by_paragraph:
                for p_start, p_end in _paragraph_ranges(text[gap_start:gap_end], gap_start):
                    triples.append((p_start, p_end, narrator_id))
            elif text[gap_start:gap_end].strip():
                triples.append((gap_start, gap_end, narrator_id))

    triples.sort(key=lambda t: t[0])
    blocked = [(start, end) for start, end, _clip in unchanged]
    if fallback_character_id is not None:
        blocked.extend(_placeholder_ranges(document))
    triples = _cut_ranges(text, triples, blocked, [(start, end) for start, end, _clip in edited],
                          drop_wordless=fallback_character_id is not None)
    # A subproject's placeholder line is never retagged.
    triples = [t for t in triples if not document.overlaps_nested(t[0], t[1])]
    triples, _gaps = _carve_pauses(text, triples, unchanged)
    return triples, unmatched
