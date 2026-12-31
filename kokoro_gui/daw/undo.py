"""Undo/redo (item 4 of the DAW-for-text redesign's remaining-work roadmap):
a plain-Python `Command`/`UndoStack` pair, deliberately NOT named
`QUndoCommand`/`QUndoStack` and NOT importing anything from `PySide6`.

`kokoro_gui/daw/` is a verified zero-Qt-imports package today (see this
package's `__init__.py`) - `Document` stays constructible/testable without a
`QApplication`, and this module preserves that. This is a deliberate,
documented deviation from the more obvious "just use QUndoStack" precedent:
the one-stack-per-`Document` intent is kept, the Qt dependency is not.

Per Claude/PLAN_text_editor_redesign.md's undo-granularity grill: ordinary
interactive typing in the real GUI does NOT go through this stack at all -
it's recorded on the live `QTextDocument`'s own native undo (Qt already
coalesces keystrokes like a word processor, for free), coordinated with this
stack by `kokoro_gui.qt.transcript_editor` so Ctrl+Z pops whichever of the
two histories has the more recent action. This stack still handles every
*non-typing* document operation (character/FX assignment, clip moves, FX
overrides) - see docs/timeline_dock.py's use of `TextEditCommand` for the one
still-custom-stack text mutation, the sub-range TTS replace (a
programmatic, non-interactive text replacement triggered by a button, not
typing).

No dirty/clean-flag tracking here - the app already autosaves on every
change (see `kokoro_gui.qt.settings`), so adding one would be new, unrequested
complexity.
"""
from __future__ import annotations

import copy
import uuid
from bisect import bisect_right

# An edit that reaches more clips than this snapshots the whole run and clip
# lists, as every command used to.
SNAPSHOT_CLIP_LIMIT = 50


class Command:
    """Base class for one undoable action against a `Document`. Concrete
    commands implement `do`/`undo`; the base versions raise so a stub
    command (see `MoveClipCommand` etc. below) fails loudly if ever pushed
    before it's actually implemented, rather than silently no-op'ing."""

    def do(self, document) -> None:
        raise NotImplementedError

    def undo(self, document) -> None:
        raise NotImplementedError


class UndoStack:
    """One stack per `Document`, constructed with a reference to the
    `Document` it operates on so call sites never need to thread `document`
    through every `push`/`undo`/`redo` call themselves."""

    def __init__(self, document):
        self._document = document
        self._undo: list = []
        self._redo: list = []
        # Optional zero-arg hook, set from the Qt layer (see
        # kokoro_gui.qt.undo_coordinator.UndoCoordinator) so it can log this
        # stack's pushes into the same interleaved order log as the live
        # QTextDocument's native undo, without this module importing
        # anything Qt-related itself. `None` (the default) means nobody's
        # listening - `push`/`clear_redo` stay plain no-ops toward it.
        self.on_push = None
        # Optional `(document, command) -> Command | None`, asked after each
        # push for a command that has to ride along in the same undo step
        # (kokoro_gui/daw/lanes.py's relane). A module-level function, so a
        # deep copy of the stack never captures a bound object.
        self.follow_up = None
        # The command `undo` or `redo` moved last, for a caller that has to
        # act on what it changed (a linked character's library entry). None
        # once `take_moved` was asked.
        self._moved: "Command | None" = None

    def take_moved(self) -> "Command | None":
        """The command the last undo or redo moved, once."""
        moved, self._moved = self._moved, None
        return moved

    def push(self, command: Command) -> None:
        """Runs `command.do(document)`, records it as the most recent undoable
        action, and invalidates any redo history - a new action after an
        undo makes the undone-and-now-abandoned branch unreachable, the same
        behavior every standard undo stack has. A `follow_up` command runs
        right after and is recorded with it as one `CompositeCommand`."""
        command.do(self._document)
        if self.follow_up is not None:
            extra = self.follow_up(self._document, command)
            if extra is not None:
                extra.do(self._document)
                command = CompositeCommand([command, extra])
        self._undo.append(command)
        self._redo.clear()
        self._touch()
        if self.on_push is not None:
            self.on_push()

    def clear_redo(self) -> None:
        """Discards redo history without touching undo - called by
        `UndoCoordinator` when the live QTextDocument's native stack records
        a fresh (unrelated) edit, so a stale "redo the character
        assignment I just undid" doesn't survive an intervening edit on the
        other stack (ordinary "any new action clears redo" semantics,
        just applied across two independent stacks instead of one)."""
        self._redo.clear()

    def undo(self) -> None:
        """No-op if there's nothing to undo."""
        if not self._undo:
            return
        command = self._undo.pop()
        command.undo(self._document)
        self._moved = command
        self._redo.append(command)
        self._touch()

    def redo(self) -> None:
        """No-op if there's nothing to redo."""
        if not self._redo:
            return
        command = self._redo.pop()
        command.do(self._document)
        self._moved = command
        self._undo.append(command)
        self._touch()

    @staticmethod
    def _touch() -> None:
        """A command may edit a list or dict field in place (a
        `SetFieldCommand` with a `key`), which no attribute set reports, so
        every push, undo and redo moves the revision counters
        (kokoro_gui/daw/revision.py)."""
        from kokoro_gui.daw import revision

        revision.bump_text()
        revision.bump_model()

    def can_undo(self) -> bool:
        return bool(self._undo)

    def undo_depth(self) -> int:
        """How many commands `undo` can take back."""
        return len(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)


class CompositeCommand(Command):
    """Several commands as one undo step: `do` runs them in order, `undo`
    in reverse."""

    def __init__(self, commands):
        self.commands = list(commands)

    def do(self, document) -> None:
        for command in self.commands:
            command.do(document)

    def undo(self, document) -> None:
        for command in reversed(self.commands):
            command.undo(document)


class _EditSnapshot:
    """What `Document.replace_text` or `assign_character_to_range` over
    `[lo, hi]` can change, copied before it runs, so undoing one edit in a
    book-length document doesn't deep-copy every run and clip.

    The runs overlapping or touching `[lo, hi]`, one more on each side (a
    merge of equal-tagged neighbours can reach that far), widened to the full
    extent of every clip the range overlaps (the split rule retags each
    clip's leftover text), and the clips those runs name, with their list
    positions. The edits create new runs and clips and drop old ones; they
    change nothing else, so `restore` puts the copies back and removes
    what the edit made. It relies on the document being as the edit left it
    (the undo stack's order guarantees that).

    The whole lists are copied instead, as before, when the edit reaches more
    than `SNAPSHOT_CLIP_LIMIT` clips or the document holds imported recording
    clips (their words and segments change in place, in clips and runs
    outside any range). `seal` checks that the edit stayed inside the slice
    and, if it didn't, `restore` puts back the objects the document started
    with."""

    def __init__(self, document, lo: int, hi: int):
        from kokoro_gui.daw.models import IMPORTED

        self.whole = None
        self.fallback = None
        self.slice = None
        index = document.index()
        clips = document.clips
        if any(clip.source == IMPORTED for clip in clips):
            self._copy_whole(document)
            return
        bounds = self._bounds(index, lo, hi)
        ids = self._clip_ids(index.runs, bounds)
        for clip_id in ids:
            extent = index.extent(clip_id)
            if extent is not None:
                lo, hi = min(lo, extent[0]), max(hi, extent[1])
        bounds = self._bounds(index, lo, hi)
        ids = self._clip_ids(index.runs, bounds)
        if len(ids) > SNAPSHOT_CLIP_LIMIT:
            self._copy_whole(document)
            return
        first, stop = bounds
        self.first = first
        self.suffix = len(index.runs) - stop
        self.slice = copy.deepcopy(index.runs[first:stop])
        self.clip_ids = {clip.id for clip in clips}
        self.clips = [(i, copy.deepcopy(clip)) for i, clip in enumerate(clips) if clip.id in ids]
        self.touched_ids = ids
        # What the document held, for `restore` if the edit strays.
        self._refs = (index.runs, list(clips))

    def _copy_whole(self, document) -> None:
        self.whole = (copy.deepcopy(document.runs), copy.deepcopy(document.clips))

    @staticmethod
    def _bounds(index, lo: int, hi: int) -> tuple:
        """`(first, stop)` run indices: the runs overlapping or touching
        `[lo, hi]` and one more run each side."""
        count = len(index.runs)
        if not count:
            return 0, 0
        left = bisect_right(index.starts, max(lo - 1, 0)) - 1
        right = bisect_right(index.starts, hi) - 1
        return max(left - 1, 0), min(right + 2, count)

    @staticmethod
    def _clip_ids(runs, bounds) -> set:
        return {run.clip_id for run in runs[bounds[0]:bounds[1]] if run.clip_id is not None}

    def seal(self, document) -> None:
        """Called after the edit: gives up the slice if the edit changed a run
        or a clip outside it."""
        if self.whole is not None:
            return
        runs, now = self._refs[0], document.runs
        stop = len(runs) - self.suffix
        outside_runs = (all(a is b for a, b in zip(runs[:self.first], now[:self.first]))
                        and len(now) >= self.suffix
                        and all(a is b for a, b in zip(runs[stop:], now[len(now) - self.suffix:])))
        kept = {clip.id for clip in document.clips}
        if not outside_runs or not (self.clip_ids - self.touched_ids) <= kept:
            self.fallback, self.slice = self._refs, None

    def restore(self, document) -> None:
        if self.whole is not None:
            runs, clips = self.whole
            document.runs = copy.deepcopy(runs)
            document.clips = copy.deepcopy(clips)
        elif self.slice is None:
            runs, clips = self.fallback
            document.runs = list(runs)
            document.clips = list(clips)
        else:
            runs = document.runs
            document.runs = [*runs[:self.first], *copy.deepcopy(self.slice),
                             *runs[len(runs) - self.suffix:]]
            gone = self.touched_ids | (self._ids_now(document) - self.clip_ids)
            clips = [clip for clip in document.clips if clip.id not in gone]
            for position, clip in self.clips:
                clips.insert(position, copy.deepcopy(clip))
            document.clips = clips

    @staticmethod
    def _ids_now(document) -> set:
        return {clip.id for clip in document.clips}


class AssignCharacterCommand(Command):
    """Wraps `Document.assign_character_to_range` (the Characters-menu /
    gutter-dropdown / paste-splitting primitive). Rather than trying to
    reconstruct exactly which runs/clips a split touched, `do()` snapshots
    them BEFORE calling it (`_EditSnapshot`: the runs around the range and
    the clips they name, deep-copied; the whole lists when the range reaches
    more than `SNAPSHOT_CLIP_LIMIT` clips), and `undo()` restores them
    verbatim - `Run`/`Clip` are small plain-data dataclasses, and it
    sidesteps the lossy-reconstruction trap the retired offset-based version
    had to work around with a partial-snapshot-plus-reverse-replay (see
    `TextEditCommand` below for the same reasoning applied to text edits).

    `redo()` re-runs `do()` from the (now-restored) pre-split state, so it
    re-derives a fresh snapshot and re-applies the exact same split each
    time - correct across any number of undo/redo cycles.
    """

    def __init__(self, start: int, end: int, character_id, clip_fields: "dict | None" = None,
                 clip_overrides: "dict | None" = None, clip_extra: "dict | None" = None):
        self.start = start
        self.end = end
        self.character_id = character_id
        # Set on the new clip after the split, e.g. `{"gap_before_s": 1.5}`
        # from a `[pause:x]` marker, so a redo recreates it too.
        self.clip_fields = dict(clip_fields or {})
        # Entries merged into the new clip's `overrides`, e.g.
        # `{"fx_preset": "Radio"}` from a `[Name:Radio]:` tag (grill TE12).
        self.clip_overrides = dict(clip_overrides or {})
        # Entries merged into the new clip's `extra` (`models.CLIP_GAP`).
        self.clip_extra = dict(clip_extra or {})
        self._snapshot: "_EditSnapshot | None" = None
        self._created_track_ids: list = []
        self.new_clip_id: "str | None" = None

    def do(self, document) -> None:
        self._snapshot = snapshot = _EditSnapshot(document, self.start, self.end)
        track_ids = {t.id for t in document.tracks}
        new_clip = document.assign_character_to_range(self.start, self.end, self.character_id)
        for name, value in self.clip_fields.items():
            setattr(new_clip, name, copy.deepcopy(value))
        for key, value in self.clip_overrides.items():
            new_clip.overrides[key] = copy.deepcopy(value)
        if self.clip_extra:
            new_clip.extra = {**new_clip.extra, **copy.deepcopy(self.clip_extra)}
        self.new_clip_id = new_clip.id
        # A character's first use makes its track (grill PR4); undo takes it
        # away again.
        self._created_track_ids = [t.id for t in document.tracks if t.id not in track_ids]
        snapshot.seal(document)

    def undo(self, document) -> None:
        self._snapshot.restore(document)
        created = set(self._created_track_ids)
        if created:
            document.tracks = [t for t in document.tracks if t.id not in created]


class TrimClipCommand(Command):
    """Wraps `Document.trim_clip`: a clip shrinks to part of its text and
    keeps everything else. Auto-split uses it on an edited clip."""

    def __init__(self, clip_id: str, start: int, end: int):
        self.clip_id = clip_id
        self.start = start
        self.end = end
        self._snapshot: "_EditSnapshot | None" = None

    def do(self, document) -> None:
        extent = document.clip_extent(self.clip_id) or (self.start, self.end)
        self._snapshot = snapshot = _EditSnapshot(document, *extent)
        document.trim_clip(self.clip_id, self.start, self.end)
        snapshot.seal(document)

    def undo(self, document) -> None:
        self._snapshot.restore(document)


class SplitClipCommand(Command):
    """Wraps `Document.split_clip`: one clip cut in two at a text offset.
    Snapshots through `_EditSnapshot` over the clip's extent, like
    `AssignCharacterCommand`, so undo puts the one clip back with its
    segments, takes and fade-out and drops the second half. Redo re-runs
    `do()` and gives the second half the id it had, so a later command that
    names it still finds it."""

    def __init__(self, clip_id: str, offset: int):
        self.clip_id = clip_id
        self.offset = offset
        self.new_clip_id: "str | None" = None
        self._snapshot: "_EditSnapshot | None" = None

    def do(self, document) -> None:
        extent = document.clip_extent(self.clip_id)
        if extent is None:
            raise ValueError(f"SplitClipCommand: no clip {self.clip_id!r}")
        self._snapshot = snapshot = _EditSnapshot(document, extent[0], extent[1])
        new_clip = document.split_clip(self.clip_id, self.offset, new_id=self.new_clip_id)
        self.new_clip_id = new_clip.id
        snapshot.seal(document)

    def undo(self, document) -> None:
        self._snapshot.restore(document)


class JoinClipsCommand(Command):
    """Wraps `Document.join_clips`: the second clip's text joins the first's.
    Snapshots the range both clips and the whitespace between them cover
    (`_EditSnapshot`), so undo brings the second clip back with its audio,
    takes and settings."""

    def __init__(self, first_id: str, second_id: str):
        self.first_id = first_id
        self.second_id = second_id
        self._snapshot: "_EditSnapshot | None" = None

    def do(self, document) -> None:
        first, second = document.clip_extent(self.first_id), document.clip_extent(self.second_id)
        if first is None or second is None:
            raise ValueError("JoinClipsCommand: a clip has no text")
        self._snapshot = snapshot = _EditSnapshot(document, min(first[0], second[0]), max(first[1], second[1]))
        document.join_clips(self.first_id, self.second_id)
        snapshot.seal(document)

    def undo(self, document) -> None:
        self._snapshot.restore(document)


class TextEditCommand(Command):
    """Wraps `Document.replace_text` for one text edit - used only for
    non-interactive, custom-stack text mutations (the sub-range TTS replace
    button; see docs/timeline_dock.py), NOT for ordinary typing in the
    transcript editor, which now rides Qt's own native `QTextDocument` undo
    instead (see this module's docstring).

    Same snapshot strategy as `AssignCharacterCommand`, for the same reason:
    once an edit fully consumes a clip, there's no longer enough information
    left in `position`/`chars_removed`/`chars_added` alone to know which of
    the surviving text's *other* runs that clip's characters used to belong
    to, so a naive "replay the edit in reverse" can mis-tag the restored
    text. Snapshotting avoids the problem entirely instead of solving it.
    """

    def __init__(self, position: int, chars_removed: int, chars_added: int, new_text: str):
        self.position = position
        self.chars_removed = chars_removed
        self.chars_added = chars_added
        self.new_text = new_text
        self._snapshot: "_EditSnapshot | None" = None

    def do(self, document) -> None:
        self._snapshot = snapshot = _EditSnapshot(document, self.position, self.position + self.chars_removed)
        document.replace_text(self.position, self.chars_removed, self.chars_added, self.new_text)
        snapshot.seal(document)

    def undo(self, document) -> None:
        self._snapshot.restore(document)


class MoveClipCommand(Command):
    """Item 8 ("Drag-to-reassign a clip to a different track"): the "just
    move it visually" half of Q9's reassign-vs-move prompt - relocates a
    clip to a different track's lane while leaving every other field
    (`character_id` included) untouched. `do()` snapshots the clip's
    current `track_id` before overwriting it, so `undo()` can restore it
    verbatim. Untouched by the run-list rework - it only ever mutates a
    `Clip`'s own fields, never `document.runs`."""

    def __init__(self, clip_id: str, new_track_id: str):
        self.clip_id = clip_id
        self.new_track_id = new_track_id
        self._previous_track_id: "str | None" = None

    def do(self, document) -> None:
        clip = document.get_clip(self.clip_id)
        if clip is None:
            return
        self._previous_track_id = clip.track_id
        clip.track_id = self.new_track_id

    def undo(self, document) -> None:
        clip = document.get_clip(self.clip_id)
        if clip is None:
            return
        clip.track_id = self._previous_track_id


class ReassignTrackCommand(Command):
    """Item 8's "reassign" half of Q9's prompt: moves a clip to a different
    track's lane AND reassigns its `character_id` to match that track's
    character - unlike `MoveClipCommand`, which only ever touches
    `track_id`. `do()` snapshots both `track_id` and `character_id` before
    overwriting them, so `undo()` restores both verbatim. Untouched by the
    run-list rework - it only ever mutates a `Clip`'s own fields, never
    `document.runs`."""

    def __init__(self, clip_id: str, new_track_id: str, new_character_id):
        self.clip_id = clip_id
        self.new_track_id = new_track_id
        self.new_character_id = new_character_id
        self._previous_track_id: "str | None" = None
        self._previous_character_id = None

    def do(self, document) -> None:
        clip = document.get_clip(self.clip_id)
        if clip is None:
            return
        self._previous_track_id = clip.track_id
        self._previous_character_id = clip.character_id
        clip.track_id = self.new_track_id
        clip.character_id = self.new_character_id

    def undo(self, document) -> None:
        clip = document.get_clip(self.clip_id)
        if clip is None:
            return
        clip.track_id = self._previous_track_id
        clip.character_id = self._previous_character_id


class SetClipFxCommand(Command):
    """Item 5 ("Per-clip FX button"): sets/clears one `Clip`'s
    `fx_override` - a resolved FX-values dict (the `ALLOWED_FX_PRESET_KEYS`
    shape), not a preset name, so an override survives the source preset
    later being renamed or deleted. `fx_values=None` clears the override
    back to "no clip-level FX, defer to the character's fx_preset."

    `preset_name` (UI shell pass) is recorded alongside, in
    `clip.overrides["fx_preset"]`, so the gutter and the transcript header
    can name the preset the values came from; the Settings tab's clip-mode
    FX combo writes the same key. Clearing (`fx_values=None`) drops the
    name too.

    Deep-copies on the way in and out so a caller mutating its own dict
    after construction - or a later edit mutating `clip.fx_override` in
    place - can never alias back into this command's undo history.
    """

    def __init__(self, clip_id: str, fx_values, preset_name=None):
        self.clip_id = clip_id
        self.fx_values = copy.deepcopy(fx_values) if fx_values else fx_values
        self.preset_name = preset_name
        self._previous = None
        self._previous_name = None
        self._had_name = False

    def do(self, document) -> None:
        clip = document.get_clip(self.clip_id)
        if clip is None:
            return
        self._previous = copy.deepcopy(clip.fx_override) if clip.fx_override else clip.fx_override
        self._had_name = "fx_preset" in clip.overrides
        self._previous_name = clip.overrides.get("fx_preset")
        clip.fx_override = copy.deepcopy(self.fx_values) if self.fx_values else self.fx_values
        if self.fx_values is None:
            clip.overrides.pop("fx_preset", None)
        elif self.preset_name:
            clip.overrides["fx_preset"] = self.preset_name

    def undo(self, document) -> None:
        clip = document.get_clip(self.clip_id)
        if clip is None:
            return
        clip.fx_override = copy.deepcopy(self._previous) if self._previous else self._previous
        if self._had_name:
            clip.overrides["fx_preset"] = self._previous_name
        else:
            clip.overrides.pop("fx_preset", None)


class SetClipTimestampCommand(Command):
    """UI9: a horizontal drag on the timeline pins a clip to an explicit
    start time (`Clip.timeline_timestamp`, seconds). `None` unpins it so
    `compute_arrangement` places it after its text-order predecessor
    again."""

    def __init__(self, clip_id: str, timestamp):
        self.clip_id = clip_id
        self.timestamp = timestamp
        self._previous = None

    def do(self, document) -> None:
        clip = document.get_clip(self.clip_id)
        if clip is None:
            return
        self._previous = clip.timeline_timestamp
        clip.timeline_timestamp = self.timestamp

    def undo(self, document) -> None:
        clip = document.get_clip(self.clip_id)
        if clip is None:
            return
        clip.timeline_timestamp = self._previous


class RippleCommand(Command):
    """Ripple on regenerate: moves each clip in `shifts` (`{clip_id:
    seconds}`, from `arrangement.plan_ripple`) along the timeline by adding
    to its `timeline_timestamp`, never below 0. Undo puts back the exact
    previous values."""

    def __init__(self, shifts: dict):
        self.shifts = dict(shifts)
        self._previous: dict = {}

    def do(self, document) -> None:
        self._previous = {}
        for clip_id, shift in self.shifts.items():
            clip = document.get_clip(clip_id)
            if clip is None or clip.timeline_timestamp is None:
                continue
            self._previous[clip_id] = clip.timeline_timestamp
            clip.timeline_timestamp = max(0.0, float(clip.timeline_timestamp) + float(shift))

    def undo(self, document) -> None:
        for clip_id, timestamp in self._previous.items():
            clip = document.get_clip(clip_id)
            if clip is not None:
                clip.timeline_timestamp = timestamp


class MoveClipBeforeCommand(Command):
    """UI9 / grill Q13: dragging a clip to before another clip on the
    timeline also moves its text to just before that clip's text. Moves
    every run tagged `clip_id` (in order) to immediately before the first
    run tagged `before_clip_id`. Same whole-run-list snapshot strategy as
    `AssignCharacterCommand`. Untagged text between the moved clip's runs
    stays where it was; only the tagged runs travel.

    Also pins the moved clip's `timeline_timestamp` to `timestamp` when one
    is given (the drop position), so the drag's visual result and the text
    reorder land in one undoable step."""

    def __init__(self, clip_id: str, before_clip_id: str, timestamp=None):
        self.clip_id = clip_id
        self.before_clip_id = before_clip_id
        self.timestamp = timestamp
        self._pre_runs = None
        self._pre_clips = None
        self._previous_timestamp = None

    def do(self, document) -> None:
        self._pre_runs = copy.deepcopy(document.runs)
        self._pre_clips = copy.deepcopy(document.clips)
        clip = document.get_clip(self.clip_id)
        if clip is None or self.clip_id == self.before_clip_id:
            return
        moving = [r for r in document.runs if r.clip_id == self.clip_id]
        if not moving:
            return
        remaining = [r for r in document.runs if r.clip_id != self.clip_id]
        insert_at = next((i for i, r in enumerate(remaining) if r.clip_id == self.before_clip_id), None)
        if insert_at is None:
            return
        document.runs = remaining[:insert_at] + moving + remaining[insert_at:]
        document._normalize_runs()
        self._previous_timestamp = clip.timeline_timestamp
        if self.timestamp is not None:
            clip.timeline_timestamp = self.timestamp

    def undo(self, document) -> None:
        document.runs = copy.deepcopy(self._pre_runs)
        document.clips = copy.deepcopy(self._pre_clips)


_MISSING = object()


def _field_target(document, target_kind: str, target_id):
    """The object a `SetFieldCommand` edits: a clip, track or character by
    id, or the document itself for `"document"` (whose `settings` dict is
    where project-level values live)."""
    if target_kind == "clip":
        return document.get_clip(target_id)
    if target_kind == "track":
        return document.get_track(target_id)
    if target_kind == "character":
        return document.get_character(target_id)
    if target_kind == "document":
        return document
    raise ValueError(f"unknown SetFieldCommand target kind {target_kind!r}")


class SetFieldCommand(Command):
    """Sets one field on a clip, track, character or the document, undoably.
    With `key`, the field is a dict (`clip.overrides`, `document.settings`)
    and the command sets `field[key]`; `value=None` with a key removes the
    entry. Values are deep-copied both ways, so a caller mutating its list
    afterwards (a marker list, an automation lane) can't reach the history.

    `SetFieldCommand("clip", id, "fade_in_s", 0.2)`,
    `SetFieldCommand("document", None, "settings", 0.5, key="gap_s")`."""

    def __init__(self, target_kind: str, target_id, field: str, value, key=None):
        self.target_kind = target_kind
        self.target_id = target_id
        self.field = field
        self.key = key
        self.value = copy.deepcopy(value)
        self._previous = _MISSING

    def do(self, document) -> None:
        target = _field_target(document, self.target_kind, self.target_id)
        if target is None:
            return
        if self.key is None:
            self._previous = copy.deepcopy(getattr(target, self.field))
            setattr(target, self.field, copy.deepcopy(self.value))
            return
        container = getattr(target, self.field)
        previous = container.get(self.key, _MISSING)
        self._previous = previous if previous is _MISSING else copy.deepcopy(previous)
        if self.value is None:
            container.pop(self.key, None)
        else:
            container[self.key] = copy.deepcopy(self.value)

    def undo(self, document) -> None:
        target = _field_target(document, self.target_kind, self.target_id)
        if target is None:
            return
        if self.key is None:
            if self._previous is not _MISSING:
                setattr(target, self.field, copy.deepcopy(self._previous))
            return
        container = getattr(target, self.field)
        if self._previous is _MISSING:
            container.pop(self.key, None)
        else:
            container[self.key] = copy.deepcopy(self._previous)


class CharacterFieldsCommand(Command):
    """An edit to a character in the Characters window: its name, color, voice
    settings and variants, before and after (`snapshot`). The window changes
    the character as the user types and pushes this once the edit rests, so
    `do` usually sets what is already there.

    An engine change is not undoable (it loads a model), and a voice name
    means nothing to another engine, so when the character has moved to
    another engine since, only its name and color go back."""

    VOICE_FIELDS = ("preset_data", "variants")

    def __init__(self, character_id: str, before: dict, after: dict):
        self.character_id = character_id
        self.before = copy.deepcopy(before)
        self.after = copy.deepcopy(after)

    @classmethod
    def snapshot(cls, character) -> dict:
        return {name: copy.deepcopy(getattr(character, name))
                for name in ("name", "highlight_color", "backend_id", *cls.VOICE_FIELDS)}

    def _apply(self, document, values: dict) -> None:
        character = document.get_character(self.character_id)
        if character is None:
            return
        fields = ["name", "highlight_color"]
        if character.backend_id == values["backend_id"]:
            fields += self.VOICE_FIELDS
        for name in fields:
            setattr(character, name, copy.deepcopy(values[name]))
        for track in document.tracks:
            if track.character_id == character.id:
                track.name = character.name

    def do(self, document) -> None:
        self._apply(document, self.after)

    def undo(self, document) -> None:
        self._apply(document, self.before)


class RemoveCharacterCommand(Command):
    """Takes a character out of the project and gives its clips to
    `new_character_id`, on that character's track. The clips keep their own
    settings, notes and takes; the new voice makes the generated ones stale.
    Undo puts the character, its tracks and its clips back."""

    def __init__(self, character_id: str, new_character_id=None):
        self.character_id = character_id
        self.new_character_id = new_character_id
        self._character = None
        self._index = 0
        self._tracks: list = []
        self._orders: dict = {}
        self._made_track_id = None
        self._clips: list = []

    def do(self, document) -> None:
        character = document.get_character(self.character_id)
        self._character = character
        if character is None:
            return
        self._index = document.characters.index(character)
        self._orders = {t.id: t.order_index for t in document.tracks}
        self._clips = [(c.id, c.track_id) for c in document.clips if c.character_id == character.id]
        track_id = document.track_for_character(self.new_character_id, create=True) if self._clips else None
        self._made_track_id = track_id if track_id not in self._orders else None
        own = {t.id for t in document.tracks if t.character_id == character.id}
        for clip_id, old_track_id in self._clips:
            clip = document.get_clip(clip_id)
            clip.character_id = self.new_character_id
            # A clip dragged to someone else's lane stays there.
            if track_id is not None and old_track_id in own:
                clip.track_id = track_id
        self._tracks = [t for t in document.tracks if t.character_id == character.id]
        document.characters = [c for c in document.characters if c is not character]
        document.tracks = [t for t in document.tracks if t.character_id != character.id]
        for i, track in enumerate(sorted(document.tracks, key=lambda t: t.order_index)):
            track.order_index = i

    def undo(self, document) -> None:
        if self._character is None:
            return
        characters = list(document.characters)
        characters.insert(min(self._index, len(characters)), self._character)
        document.characters = characters
        document.tracks = [t for t in document.tracks if t.id != self._made_track_id] + self._tracks
        for track in document.tracks:
            track.order_index = self._orders.get(track.id, track.order_index)
        for clip_id, track_id in self._clips:
            clip = document.get_clip(clip_id)
            if clip is not None:
                clip.character_id, clip.track_id = self.character_id, track_id


class SetActiveTakeCommand(Command):
    """Makes parked take `index` a clip's active take: its segment list
    swaps with `clip.segments`, the outgoing list is parked under the
    outgoing take index, and `clip.overrides["take"]` follows."""

    def __init__(self, clip_id: str, index: int):
        self.clip_id = clip_id
        self.index = int(index)
        self._previous_index = None

    def _swap(self, clip, to_index: int) -> int:
        from_index = int(clip.overrides.get("take", 0) or 0)
        incoming = clip.takes.pop(to_index, None)
        if incoming is None:
            return from_index
        if clip.segments:
            clip.takes[from_index] = clip.segments
        clip.segments = incoming
        if to_index:
            clip.overrides["take"] = to_index
        else:
            clip.overrides.pop("take", None)
        return from_index

    def do(self, document) -> None:
        clip = document.get_clip(self.clip_id)
        if clip is None or self.index not in clip.takes:
            self._previous_index = None
            return
        self._previous_index = self._swap(clip, self.index)

    def undo(self, document) -> None:
        clip = document.get_clip(self.clip_id)
        if clip is None or self._previous_index is None:
            return
        self._swap(clip, self._previous_index)


class DeleteTakeCommand(Command):
    """Drops parked take `index` from a clip. The files stay until
    close-time GC finds nothing referencing them, so undo can bring the
    take back."""

    def __init__(self, clip_id: str, index: int):
        self.clip_id = clip_id
        self.index = int(index)
        self._segments = None

    def do(self, document) -> None:
        clip = document.get_clip(self.clip_id)
        self._segments = clip.takes.pop(self.index, None) if clip is not None else None

    def undo(self, document) -> None:
        clip = document.get_clip(self.clip_id)
        if clip is not None and self._segments is not None:
            clip.takes[self.index] = self._segments


def next_take_index(clip) -> int:
    """The take index after every one the clip holds (the active one
    counts only when it has segments); 0 for a clip with no audio."""
    used = set(clip.takes)
    if clip.segments:
        used.add(int(clip.overrides.get("take", 0) or 0))
    return max(used) + 1 if used else 0


def keep_recorded_take(clip, landing: int) -> None:
    """Moves a recorded guide take out of take index `landing` before a
    generation lands there: to the next free index, parked. A recorded
    take has no segment key, so the engine's take bump can pick its index,
    and the generated take must not write over or drop it."""
    from kokoro_gui.daw.dirty import is_recorded_take

    active = int(clip.overrides.get("take", 0) or 0)
    # The free index is read before anything moves, so it is past `landing`.
    free = next_take_index(clip)
    if landing == active and is_recorded_take(clip.segments):
        clip.takes[free] = clip.segments
        clip.segments = []
    elif is_recorded_take(clip.takes.get(landing)):
        clip.takes[free] = clip.takes.pop(landing)


class AddTakeCommand(Command):
    """Adds `segments` to a clip as a new take and makes it the active one
    (a recorded guide take, plan 31). The outgoing active take is parked
    under its index. The new take keeps its index across redo; undo drops
    it and puts the previous active take back."""

    def __init__(self, clip_id: str, segments: list):
        self.clip_id = clip_id
        self.segments = list(segments)
        self.index = None
        self._previous_index = None

    def do(self, document) -> None:
        clip = document.get_clip(self.clip_id)
        if clip is None:
            self._previous_index = None
            return
        if self.index is None:
            self.index = next_take_index(clip)
        self._previous_index = int(clip.overrides.get("take", 0) or 0)
        if clip.segments:
            clip.takes[self._previous_index] = clip.segments
        clip.takes.pop(self.index, None)
        clip.segments = list(self.segments)
        if self.index:
            clip.overrides["take"] = self.index
        else:
            clip.overrides.pop("take", None)

    def undo(self, document) -> None:
        clip = document.get_clip(self.clip_id)
        if clip is None or self._previous_index is None:
            return
        clip.segments = clip.takes.pop(self._previous_index, [])
        if self._previous_index:
            clip.overrides["take"] = self._previous_index
        else:
            clip.overrides.pop("take", None)


class ReplaceWithNestedCommand(Command):
    """New Subproject (phase 4): `[start, end)` of the text, with the clips
    inside it, leaves this document (the app has already copied them into
    the child) and one placeholder run for the child takes its place, on
    the "Subprojects" track. The nested clip keeps `clip_id` across redo, so
    the open child stays attached. Same whole-list snapshot as
    `AssignCharacterCommand`; undo brings the text back and leaves the
    child's project dir for close-time eviction."""

    def __init__(self, start: int, end: int, child: dict, title: str, clip_id: str):
        self.start = start
        self.end = end
        self.child = dict(child)
        self.title = title
        self.clip_id = clip_id
        self._pre = None

    def do(self, document) -> None:
        self._pre = (copy.deepcopy(document.runs), copy.deepcopy(document.clips), copy.deepcopy(document.tracks))
        if self.end > self.start:
            text = document.text
            document.replace_text(self.start, self.end - self.start, 0, text[:self.start] + text[self.end:])
        clip = document.insert_nested_clip(self.start, self.child, self.title)
        # The id is the command's, so redo re-creates the same clip.
        for run in document.runs:
            if run.clip_id == clip.id:
                run.clip_id = self.clip_id
        clip.id = self.clip_id
        clip.track_id = document.subprojects_track(create=True)

    def undo(self, document) -> None:
        runs, clips, tracks = self._pre
        document.runs = copy.deepcopy(runs)
        document.clips = copy.deepcopy(clips)
        document.tracks = copy.deepcopy(tracks)


class InsertUntaggedCommand(Command):
    """Adds `text` at `position` as untagged text (`Document.insert_untagged`),
    leaving the clip to its left as it is. The runs are all that changes, so
    undo puts the old list back."""

    def __init__(self, position: int, text: str):
        self.position = position
        self.text = text
        self._pre = None

    def do(self, document) -> None:
        self._pre = copy.deepcopy(document.runs)
        document.insert_untagged(self.position, self.text)

    def undo(self, document) -> None:
        document.runs = copy.deepcopy(self._pre)


class ImportCuesCommand(Command):
    """Subtitle import (phase 5 D2): each cue becomes a paragraph appended
    to the end of the text (a blank line before it) and a clip over it,
    locked in time at the cue's start (`timeline_timestamp`, `pinned`),
    with the cue's text as `source_text`, its length as
    `overrides["target_duration_s"]` and its times as
    `overrides["reference_range"]` (the slice of the source track the
    clip dubs, kokoro_gui/daw/reference.py). The transcript line is the cue's text
    on one line (a subtitle's line breaks are layout); `source_text` keeps
    them.

    `cues` are `kokoro_gui.daw.subtitles.Cue`s, `character_ids` the
    character for each, and `new_characters` the `Character`s the speaker
    mapping made, added to the document in the same step. Clip ids are
    fixed here, so a redo recreates the same clips. Undo restores the runs
    and clips and removes the characters and tracks `do` added."""

    def __init__(self, cues, character_ids, new_characters=()):
        import uuid

        cues = list(cues)
        character_ids = list(character_ids)
        if len(cues) != len(character_ids):
            raise ValueError("ImportCuesCommand needs one character id per cue")
        self.rows = [
            (" ".join(cue.text.split()), cue.text, float(cue.start_s), float(cue.end_s), character_id,
             uuid.uuid4().hex)
            for cue, character_id in zip(cues, character_ids)
        ]
        self.new_characters = [copy.deepcopy(c) for c in new_characters]
        self._pre = None
        self._created_track_ids: list = []
        self._added_character_ids: list = []

    @property
    def clip_ids(self) -> list:
        return [row[-1] for row in self.rows]

    def do(self, document) -> None:
        from kokoro_gui.daw.models import Clip, Run

        self._pre = (copy.deepcopy(document.runs), copy.deepcopy(document.clips))
        track_ids = {t.id for t in document.tracks}
        known = {c.id for c in document.characters}
        self._added_character_ids = []
        for character in self.new_characters:
            if character.id not in known:
                document.characters.append(copy.deepcopy(character))
                self._added_character_ids.append(character.id)

        tail = document.text[-2:]
        for line, source_text, start_s, end_s, character_id, clip_id in self.rows:
            if not tail or tail == "\n\n":
                separator = ""
            elif tail.endswith("\n"):
                separator = "\n"
            else:
                separator = "\n\n"
            if separator:
                document.runs.append(Run(text=separator))
            clip = Clip(
                character_id=character_id, track_id=document.track_for_character(character_id, create=True),
                timeline_timestamp=start_s, pinned=True, source_text=source_text,
                overrides={"target_duration_s": max(0.0, end_s - start_s),
                           "reference_range": [start_s, max(start_s, end_s)]},
                id=clip_id,
            )
            document.clips.append(clip)
            document.runs.append(Run(text=line, clip_id=clip.id, kind=clip.run_kind))
            tail = line[-2:]
        document._normalize_runs()
        self._created_track_ids = [t.id for t in document.tracks if t.id not in track_ids]

    def undo(self, document) -> None:
        runs, clips = self._pre
        document.runs = copy.deepcopy(runs)
        document.clips = copy.deepcopy(clips)
        created = set(self._created_track_ids)
        if created:
            document.tracks = [t for t in document.tracks if t.id not in created]
        added = set(self._added_character_ids)
        if added:
            document.characters = [c for c in document.characters if c.id not in added]


def _sources_snapshot(document):
    """A deep copy of `settings["sources"]`, or `_MISSING` when unset."""
    from kokoro_gui.daw.models import SOURCES_KEY

    value = document.settings.get(SOURCES_KEY, _MISSING)
    return value if value is _MISSING else copy.deepcopy(value)


def _restore_sources(document, snapshot) -> None:
    from kokoro_gui.daw.models import SOURCES_KEY

    if snapshot is _MISSING:
        document.settings.pop(SOURCES_KEY, None)
    else:
        document.settings[SOURCES_KEY] = copy.deepcopy(snapshot)


class ApplyWordsCommand(Command):
    """Wraps `Document.apply_words`: tags an already-inserted span (a paste
    or drop of timed text, phase 5 P3) as imported recording text. The
    plain insert rides the editor's native undo; this is the custom-stack
    step after it. Snapshots runs, clips and `settings["sources"]` like
    `AssignCharacterCommand`, and removes a track the new clip's character
    got for it. `clip_id` is the clip the span joined, or None when no word
    had a known source (nothing changed)."""

    def __init__(self, position: int, length: int, words, sources=None, character_id=None):
        self.position = position
        self.length = length
        self.words = copy.deepcopy(list(words or []))
        self.sources = copy.deepcopy(dict(sources or {}))
        self.character_id = character_id
        self.clip_id = None
        self._pre = None
        self._created_track_ids: list = []

    def do(self, document) -> None:
        self._pre = (copy.deepcopy(document.runs), copy.deepcopy(document.clips), _sources_snapshot(document))
        track_ids = {t.id for t in document.tracks}
        self.clip_id = document.apply_words(self.position, self.length, self.words, self.sources,
                                            character_id=self.character_id)
        self._created_track_ids = [t.id for t in document.tracks if t.id not in track_ids]

    def undo(self, document) -> None:
        runs, clips, sources = self._pre
        document.runs = copy.deepcopy(runs)
        document.clips = copy.deepcopy(clips)
        _restore_sources(document, sources)
        created = set(self._created_track_ids)
        if created:
            document.tracks = [t for t in document.tracks if t.id not in created]


class ImportRecordingCommand(Command):
    """Import Recording's commit (phase 5 P3, grill Q19/Q32): each row
    becomes a paragraph appended to the end of the text (a blank line
    before it) and an imported recording clip over it whose run carries the
    row's words. A row is a dict: `"text"`, `"words"` (`Run.words` for
    that text, from `imported.run_from_asr_words` or
    `imported.words_from_cue`), `"character_id"`, and optionally
    `"gap_before_s"`. Without it, a row whose first word follows the
    previous row's last word in the same source gets the pause between
    them, so the recording keeps its pacing; the first row gets the
    document's gap. `sources` are added to `Document.sources` and
    `new_characters` (an "Unknown speaker" with no voice, or the caption
    speakers the mapping made) to the document, in the same step.

    Clip ids are fixed here, so a redo recreates the same clips. Undo
    restores runs, clips and sources and removes the characters and tracks
    `do` added."""

    def __init__(self, rows, sources, new_characters=()):
        import uuid

        self.rows = []
        previous = None
        for row in rows:
            words = copy.deepcopy(list(row.get("words") or []))
            gap = row.get("gap_before_s")
            if "gap_before_s" not in row and previous and words and previous[2] == words[0][2]:
                gap = round(max(0.0, float(words[0][3]) - float(previous[4])), 6)
            self.rows.append((str(row.get("text") or ""), words, row.get("character_id"), gap, uuid.uuid4().hex))
            if words:
                previous = words[-1]
        self.sources = copy.deepcopy(dict(sources or {}))
        self.new_characters = [copy.deepcopy(c) for c in new_characters]
        self._pre = None
        self._created_track_ids: list = []
        self._added_character_ids: list = []

    @property
    def clip_ids(self) -> list:
        return [row[-1] for row in self.rows]

    def do(self, document) -> None:
        from kokoro_gui.daw.models import IMPORTED, Clip, Run

        self._pre = (copy.deepcopy(document.runs), copy.deepcopy(document.clips), _sources_snapshot(document))
        track_ids = {t.id for t in document.tracks}
        known = {c.id for c in document.characters}
        self._added_character_ids = []
        for character in self.new_characters:
            if character.id not in known:
                document.characters.append(copy.deepcopy(character))
                self._added_character_ids.append(character.id)
        document.add_sources(self.sources)

        tail = document.text[-2:]
        for text, words, character_id, gap, clip_id in self.rows:
            if not text:
                continue
            if not tail or tail == "\n\n":
                separator = ""
            elif tail.endswith("\n"):
                separator = "\n"
            else:
                separator = "\n\n"
            if separator:
                document.runs.append(Run(text=separator))
            clip = Clip(character_id=character_id, track_id=document.track_for_character(character_id, create=True),
                        source=IMPORTED, gap_before_s=gap, id=clip_id)
            document.clips.append(clip)
            document.runs.append(Run(text=text, clip_id=clip.id, kind=IMPORTED, words=copy.deepcopy(words)))
            tail = text[-2:]
        document._normalize_runs()
        document.refresh_imported_segments(set(self.clip_ids))
        self._created_track_ids = [t.id for t in document.tracks if t.id not in track_ids]

    def undo(self, document) -> None:
        runs, clips, sources = self._pre
        document.runs = copy.deepcopy(runs)
        document.clips = copy.deepcopy(clips)
        _restore_sources(document, sources)
        created = set(self._created_track_ids)
        if created:
            document.tracks = [t for t in document.tracks if t.id not in created]
        added = set(self._added_character_ids)
        if added:
            document.characters = [c for c in document.characters if c.id not in added]


class ImportBedCommand(Command):
    """File > Import Audio's music bed (phase 5 P2, grill Q30): a paragraph
    at the end of the transcript holding the file's name as a placeholder
    run, and an imported clip playing `path` on the "Music" track (made
    when there is none), pinned at `at_s`. `undo` restores the runs and
    clips and removes the track if this command made it. The clip's and
    the track's ids are fixed here, so a redo recreates the same ones."""

    def __init__(self, path: str, title: str, at_s: float = 0.0):
        self.path = path
        self.title = title or "Audio"
        self.at_s = max(0.0, float(at_s))
        self.clip_id = uuid.uuid4().hex
        self._new_track_id = uuid.uuid4().hex
        self._pre = None
        self._created_track_id = None

    def do(self, document) -> None:
        from kokoro_gui.daw.models import Clip, Run, Track

        self._pre = (copy.deepcopy(document.runs), copy.deepcopy(document.clips))
        track_id = document.music_track()
        self._created_track_id = None
        if track_id is None:
            order = max((t.order_index for t in document.tracks), default=-1) + 1
            document.tracks.append(Track(name="Music", order_index=order, role="music", id=self._new_track_id))
            track_id = self._created_track_id = self._new_track_id
        tail = document.text[-2:]
        if tail and tail != "\n\n":
            document.runs.append(Run(text="\n" if tail.endswith("\n") else "\n\n"))
        clip = Clip(source="imported", original_audio_path=self.path, track_id=track_id,
                    timeline_timestamp=self.at_s, pinned=True, id=self.clip_id)
        document.clips.append(clip)
        document.runs.append(Run(text=self.title, clip_id=clip.id, kind=clip.run_kind))
        document._normalize_runs()

    def undo(self, document) -> None:
        runs, clips = self._pre
        document.runs = copy.deepcopy(runs)
        document.clips = copy.deepcopy(clips)
        if self._created_track_id is not None:
            document.tracks = [t for t in document.tracks if t.id != self._created_track_id]


class RelaneCommand(Command):
    """Puts every clip on the track the document's track layout says
    (kokoro_gui/daw/lanes.py): the unified layout's lane rule, or each
    clip's own character track. Creates the tracks that needs. The plan is
    made in `do`, so a redo after an undone split (whose new clip gets a
    fresh id) lanes what is there; `undo` restores each clip's previous
    `track_id` and removes the tracks `do` created (grill PR4)."""

    def __init__(self):
        self._previous: dict = {}
        self._created_track_ids: list = []

    def do(self, document) -> None:
        from kokoro_gui.daw.lanes import plan_relane

        plan = plan_relane(document)
        document.tracks.extend(plan.new_tracks)
        self._created_track_ids = [t.id for t in plan.new_tracks]
        self._previous = {}
        for clip_id, track_id in plan.assignments.items():
            clip = document.get_clip(clip_id)
            if clip is None:
                continue
            self._previous[clip_id] = clip.track_id
            clip.track_id = track_id

    def undo(self, document) -> None:
        for clip_id, track_id in self._previous.items():
            clip = document.get_clip(clip_id)
            if clip is not None:
                clip.track_id = track_id
        created = set(self._created_track_ids)
        if created:
            document.tracks = [t for t in document.tracks if t.id not in created]
