"""The transcript panel's text editor: a `QTextEdit` that stays in sync with
a `kokoro_gui.daw.models.Document`, paints per-character highlighting, and
offers a right-click Characters menu for UI-driven voice assignment (Q20 -
the authoring path that coexists with the `[Speaker:FX]:` inline syntax,
lowering into the same clip metadata).

Rebuilt per Claude/PLAN_text_editor_redesign.md's "core inversion": the
tagged run list (`Document.runs`) is primary, plain text is a derived view.
Concretely:

- **`ClipHighlighter` is a single pass over `app.document.runs`** - the
  `[Speaker:FX]:` shorthand converts into a real tagged run the moment it's
  recognized, so there's no separately-overlaid "recognized but un-tagged"
  text any more.
- **Highlighting stays a `QSyntaxHighlighter` overlay, not a real edit to
  the `QTextDocument`'s formatting.** `QTextDocument.setUndoRedoEnabled()`
  clears the undo history on every transition in this PySide6 version, so
  painting through `cursor.setCharFormat()` would wipe typing history each
  time a clip gets tagged. A highlighter's `setFormat()` never touches the
  document's real formatting or its undo stack.
- **Clip identity is never read back off the live `QTextDocument`.** "What
  clip covers this position" always resolves through
  `app.document.clip_covering`/`clip_extent`. A highlighter overlay carries
  nothing into the clipboard, so `CHARACTER_ID_MIME_TYPE` stays as an
  explicit side channel for paste-splitting.
- **Undo is coordinated, not merged**: typing rides the `QTextDocument`'s
  native undo; character assignment goes through `app.document.undo_stack`.
  `undo_coordinator` pops whichever acted most recently.
- **`[Speaker:FX]:` shorthand (TE6)** converts on completing the line
  (Enter, or focus-out for a last line without one).

UI-shell pass (Claude/PLAN_ui_shell_redesign.md section 2):

- The gutter labels once per `(character, fx)` change, as two lines
  (`Narrator` / `FX: Echo`), and draws a play button beside each dirty
  clip's first line (UI3). Clicking it runs `app.generate_clip(clip_id)`.
- Runs belonging to a dirty clip get a dashed underline
  (`ClipHighlighter`'s second pass). A dirty clip with a duration target
  whose text reads longer than the target (`fit.reading_rate_ratio`) gets a
  wavy amber or red one instead, so a dub line is seen to be too long while
  it is typed.
- Split rules (UI2): a thin line at every boundary `plan_auto_split_clips`
  would produce with the current "split by paragraph" setting, plus every
  existing clip boundary, painted over the viewport after `super()`.
  Recomputed 150ms after the last edit.
- The clip being played back (`SelectionModel.playing_clip_id`) is shown as
  a translucent `ExtraSelection` and scrolled into view (UI4). The word
  under the playhead gets a second, stronger one (`set_playing_word`, fed by
  `QtTTSApp.word_at` from the segments' stored word times).
- Ctrl+click seeks the transport to the word under the pointer
  (`QtTTSApp.seek_to_offset`).
- A clip with `source_text` shows it as the gutter label's tooltip.
- Colors come from `kokoro_gui.qt.theme.current()` (UI10).

Options > Transcript details (grill TE7-TE10, off by default; each layer
read through `app.details_flags()`):

- Segment boundaries: `ClipHighlighter` gives every other segment of a clip
  (`segment_view.clip_pieces`, what Generate would cut) the lighter
  `SEGMENT_ALT_ALPHA` tint; `paintEvent` draws a bar where a segment follows
  a cut at a pause (grey) or a forced word break (amber); hovering a segment
  shows `app.segment_tooltip`.
- Clip info: the gutter draws a status dot and the clip's length at each
  clip's first line; the dock's caret strip is `app.clip_info_text`.
- Lexicon rewrites: a dotted accent line along the top of rewritten text,
  "Spoken as" in the tooltip. Painted, not a font overline: the overline
  sits on the line's top edge, where a clip rule covers it.
- Gaps: `app.gap_label` on each rule at the start of a line.

A stale clip that queued or running work will generate (plan 29) shows a
ring (queued) or a dot (generating) where its play button would be, in the
`queue_waiting` and `queue_running` theme colors; the gutter reads
`app.queued_clip_ids()` once per paint.

Note: `self.document()` (Qt's `QTextDocument`) and `self.app.document` (the
DAW `Document`) are two different objects with the same short name. Always
spell `self.app.document` out in full in this class.
"""
from __future__ import annotations

import bisect
import json
import os
import re
from typing import Callable, Optional

from PySide6.QtCore import QEvent, QMimeData, QRect, QSize, Qt, QTimer
from PySide6.QtGui import (
    QAction, QColor, QContextMenuEvent, QDragLeaveEvent, QFont, QFontMetrics, QKeySequence, QPainter, QPen, QPolygon, QSyntaxHighlighter,
    QTextBlockFormat, QTextCharFormat, QTextCursor,
)
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication, QMenu, QTextEdit, QToolTip, QWidget, QWidgetAction

from kokoro_gui.daw import fit as fit_ops
from kokoro_gui.daw import derived, imported, segment_view, spell, textsearch
from kokoro_gui.daw.auto_split import plan_auto_split_clips
from kokoro_gui.daw.undo import ApplyWordsCommand, AssignCharacterCommand, TextEditCommand
from kokoro_gui.daw.wordspan import whole_words
from kokoro_gui.engine.presets import ALLOWED_PRESET_KEYS
from kokoro_gui.engine.segmenting import PAUSE, WORD
from kokoro_gui.engine.text_extraction import parse_tag_content, tag_overrides
from kokoro_gui.i18n import N_, tr
from kokoro_gui.qt import clone_from_recording
from kokoro_gui.qt import project as project_io
from kokoro_gui.qt import theme
from kokoro_gui.qt.fx_presets import list_fx_preset_names
from kokoro_gui.qt.speaker_tools import (
    MENU_CHARACTERS, ClipSettingsPanel, HighlightBar, SpeakerPicker, add_character_actions, exact_letters, heading,
    short_name,
)
from kokoro_gui.qt.undo_coordinator import UndoCoordinator

# Same tag syntax kokoro_gui.engine.text_extraction._SPEAKER_FX_TAG_PATTERN
# matches, anchored to the start of a line rather than searched anywhere in
# it - the "on completing the line" recognition only ever considers whether
# the line, as a whole, OPENS with a tag (see _try_recognize_shorthand_line).
_SHORTHAND_LINE_PATTERN = re.compile(r"^\[([^\]\n]{1,100})\]:\s*")

GUTTER_WIDTH_PX = 160
# The page: the margin and the text together, centered in a wider dock, and
# the space around and between its lines.
PAGE_MAX_PX = 960
PAGE_MARGIN_PX = 18
LINE_HEIGHT_PERCENT = 125
PARAGRAPH_GAP_PX = 7
# The color dot before a name in the margin, and the room it takes.
NAME_DOT_PX = 9
NAME_DOT_INDENT_PX = 15
# How far a second row under a name may reach into the next line's top.
ROW_SLACK_PX = 3
# What follows an `@` is a name being typed up to this many characters.
MENTION_MAX_CHARS = 40
# Character highlights tint the text rather than paint over it, so the
# same hex reads on the light and the dark panel.
HIGHLIGHT_ALPHA = 72
# Transcript details: every other segment of a clip in a lighter tint, and
# the width of the bar at a pause or forced cut.
SEGMENT_ALT_ALPHA = 36
SEGMENT_MARK_WIDTH_PX = 2
# How far below a line's top the lexicon-rewrite dots run.
REWRITE_MARK_INSET_PX = 4
# The status dot at a clip's first line in the gutter, and how far the name
# label moves right to make room for it.
STATUS_DOT_PX = 6
STATUS_DOT_INDENT_PX = 8
GUTTER_BUTTON_PX = 16
SPLIT_RULE_DEBOUNCE_MS = 150
SPLIT_RULE_ALPHA = 120
# Qt's own context menu entries, by object name.
_EDIT_TIPS = {
    "edit-undo": N_("Undo the last edit."), "edit-redo": N_("Redo the edit you undid."),
    "edit-cut": N_("Cut the selected transcript text."), "edit-copy": N_("Copy the selected transcript text."),
    "edit-paste": N_("Paste into the transcript at the caret."), "edit-delete": N_("Delete the selected text."),
    "select-all": N_("Select the whole transcript."),
}
_FX_PLACEHOLDER = "Select FX Preset..."
# Alpha of the underline under imported recording words (phase 5 P3): faint,
# so it reads as "this carries audio" without competing with the dirty one.
IMPORTED_UNDERLINE_ALPHA = 110
# A clipboard's timed-words payload bigger than this is ignored.
MAX_WORDS_PAYLOAD_BYTES = 16 * 1024 * 1024
UNTIMED_TOOLTIP = N_("No character: this text has no audio. Assign a character to generate it.")


def own_settings(clip) -> list:
    """The settings a clip has of its own instead of its character's, by
    `overrides` key ("fx_preset" also for FX values without a name)."""
    overrides = clip.overrides or {}
    keys = [key for key in sorted(ALLOWED_PRESET_KEYS | {"variant"}) if overrides.get(key) is not None]
    if clip.fx_override and "fx_preset" not in keys:
        keys.append("fx_preset")
    return keys


def own_settings_text(clip) -> str:
    """The clip's own speed, pitch and volume for the margin: "1.10x, +2 st"."""
    overrides = clip.overrides or {}
    parts = []
    for key, show in (("speed", lambda v: f"{v:.2f}x"), ("pitch", lambda v: tr("{pitch} st", pitch=f"{v:+g}")),
                      ("volume", lambda v: f"{v:.0%}")):
        value = overrides.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            parts.append(show(value))
    return ", ".join(parts)


def _is_word_entry(word) -> bool:
    """Whether a pasted `words` entry has the `Run.words` shape:
    `[char_start, char_end, source, start_s, end_s]` with a source name
    string and numbers elsewhere. `apply_words` checks the values."""
    if not isinstance(word, (list, tuple)) or len(word) != 5:
        return False
    if not isinstance(word[2], str) or not word[2]:
        return False
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (word[0], word[1], word[3], word[4]))


def clip_fx_name(daw_doc, clip) -> Optional[str]:
    """The FX preset name a clip resolves to for display: its own named
    override (`overrides["fx_preset"]`, set by the FX combo / Settings tab
    / timeline FX menu), else "custom" when it carries resolved
    `fx_override` values with no recorded name, else the character's
    attached `fx_preset`, else None."""
    if clip is None:
        return None
    own = clip.overrides.get("fx_preset")
    if own and own != _FX_PLACEHOLDER:
        return own
    if clip.fx_override:
        return "custom"
    character = daw_doc.get_character(clip.character_id)
    if character is not None:
        name = character.preset_data.get("fx_preset")
        if name and name != _FX_PLACEHOLDER:
            return name
    return None


class ClipHighlighter(QSyntaxHighlighter):
    """Paints each text block by whichever `Clip` a run covers, using the
    matching `Character`'s `highlight_color`, then dash-underlines the runs
    of every dirty clip (wave-underlines one that reads past its duration
    target, `rate_levels()`). `dirty_ids()` is computed once per rehighlight
    cycle and invalidated by the editor on every content change and after
    generation finishes.

    `daw_document_provider` is a zero-arg callable returning the current
    `kokoro_gui.daw.models.Document` (not a captured reference), so a
    "switch project" action that reassigns `app.document` doesn't require
    rebuilding this highlighter.
    """

    def __init__(self, qt_text_document, daw_document_provider: Callable[[], object],
                 details_provider: Optional[Callable[[], dict]] = None,
                 spell_provider: Optional[Callable[[object], object]] = None,
                 colors_provider: Optional[Callable[[], bool]] = None):
        super().__init__(qt_text_document)
        # Options > Character colors in the transcript.
        self._colors_provider = colors_provider or (lambda: True)
        self._daw_document_provider = daw_document_provider
        self._details_provider = details_provider or (lambda: {})
        # `spell_provider(character)` is the `daw.spell.Dictionary` for the
        # words of that character's clips (None for text outside any
        # clip), or None when spellcheck is off or the language has none.
        self._spell_provider = spell_provider
        self._spell: dict = {}
        self._dirty_ids: Optional[set] = None
        self._rate_levels: Optional[dict] = None
        self._word_spans: Optional[list] = None
        self._untimed_gaps: Optional[list] = None
        self._details: Optional[dict] = None
        self._pieces: dict = {}
        self._rewrites: dict = {}

    def invalidate_dirty(self) -> None:
        self._dirty_ids = None
        self._rate_levels = None
        self._word_spans = None
        self._untimed_gaps = None
        self._details = None
        self._pieces = {}
        self._rewrites = {}
        self._spell = {}

    def spell_dictionary(self, character):
        """`spell_provider(character)`, once per cycle and character."""
        if self._spell_provider is None:
            return None
        key = character.id if character is not None else None
        if key not in self._spell:
            try:
                self._spell[key] = self._spell_provider(character)
            except Exception:
                self._spell[key] = None
        return self._spell[key]

    def spell_spans(self, daw_doc, block_start: int, block_end: int) -> tuple:
        """`(lo, hi)` offsets in the block of each word the dictionary of
        its clip's character doesn't know. Tags are not read, and neither
        is a subproject's or a music bed's line."""
        if self._spell_provider is None:
            return ()
        text = None
        spans = []
        for run, run_start, run_end in daw_doc.index().runs_in(block_start, block_end):
            if run.kind == "placeholder":
                continue
            clip = daw_doc.get_clip(run.clip_id) if run.clip_id is not None else None
            dictionary = self.spell_dictionary(daw_doc.get_character(clip.character_id) if clip is not None else None)
            if dictionary is None:
                continue
            lo = max(run_start, block_start) - block_start
            hi = min(run_end, block_end) - block_start
            if hi <= lo:
                continue
            if text is None:
                text = self.document().findBlock(block_start).text()
            spans.extend((lo + a, lo + b) for a, b in spell.unknown_spans(text[lo:hi], dictionary))
        return tuple(spans)

    def details(self) -> dict:
        """The app's `details_flags()`, once per cycle."""
        if self._details is None:
            self._details = dict(self._details_provider() or {})
        return self._details

    def pieces(self, clip) -> list:
        """`segment_view.clip_pieces` of `clip`, once per cycle; `[]` with
        segment boundaries off."""
        if not self.details().get("details_segments"):
            return []
        if clip.id not in self._pieces:
            try:
                self._pieces[clip.id] = segment_view.clip_pieces(self._daw_document_provider(), clip)
            except Exception:
                self._pieces[clip.id] = []
        return self._pieces[clip.id]

    def rewrites(self, clip) -> list:
        """`segment_view.lexicon_rewrites` of `clip`, once per cycle; `[]`
        with lexicon rewrites off."""
        if not self.details().get("details_lexicon"):
            return []
        if clip.id not in self._rewrites:
            try:
                self._rewrites[clip.id] = segment_view.lexicon_rewrites(self._daw_document_provider(), clip)
            except Exception:
                self._rewrites[clip.id] = []
        return self._rewrites[clip.id]

    def word_spans(self) -> list:
        """`imported.word_spans` of the document, once per cycle: the words
        that carry recorded audio, underlined faintly."""
        if self._word_spans is None:
            daw_doc = self._daw_document_provider()
            self._word_spans = derived.cached(daw_doc, "word_spans", imported.word_spans) if daw_doc is not None else []
        return self._word_spans

    def untimed_gaps(self) -> list:
        """`imported.untimed_gaps` of the document, once per cycle: text
        typed into a recording, drawn greyed."""
        if self._untimed_gaps is None:
            daw_doc = self._daw_document_provider()
            self._untimed_gaps = derived.cached(daw_doc, "untimed_gaps", imported.untimed_gaps) if daw_doc is not None else []
        return self._untimed_gaps

    def rate_levels(self) -> dict:
        """`{clip_id: "over" | "far_over"}` for each dirty clip whose text,
        read at its speed and learned pace, runs past its duration target.
        A clean clip's real length is on the timeline instead."""
        if self._rate_levels is None:
            self._rate_levels = {}
            daw_doc = self._daw_document_provider()
            clips = [c for c in getattr(daw_doc, "clips", None) or []
                     if fit_ops.TARGET_KEY in (c.overrides or {}) and c.id in self.dirty_ids()]
            if clips:
                try:
                    rates = fit_ops.speaking_rates(daw_doc)
                    for clip in clips:
                        level = fit_ops.fit_level(fit_ops.reading_rate_ratio(daw_doc, clip, rates))
                        if level in ("over", "far_over"):
                            self._rate_levels[clip.id] = level
                except Exception:
                    self._rate_levels = {}
        return self._rate_levels

    def dirty_ids(self) -> set:
        if self._dirty_ids is None:
            daw_doc = self._daw_document_provider()
            try:
                self._dirty_ids = set(daw_doc.dirty_ids()) if daw_doc is not None else set()
            except Exception:
                self._dirty_ids = set()
        return self._dirty_ids

    def rehighlight(self) -> None:  # noqa: N802 (Qt override)
        self.invalidate_dirty()
        super().rehighlight()

    def block_spec(self, block_start: int, block_end: int) -> Optional[tuple]:
        """Everything the highlight of the block `[block_start, block_end)`
        is made of, as a hashable tuple: per tagged run its extent, tint,
        underline and segment shading; the imported word and untimed spans;
        the palette colors used. `highlightBlock` paints from it and stores
        its hash as the block's state, so `TranscriptEditor.rehighlight`
        can repaint only the blocks whose spec changed."""
        daw_doc = self._daw_document_provider()
        if daw_doc is None:
            return None
        dirty = self.dirty_ids()
        rate_levels = self.rate_levels()
        pal = theme.current()
        colors = self._colors_provider()
        runs = []
        for run, run_start, run_end in daw_doc.index().runs_in(block_start, block_end):
            if run.clip_id is None:
                continue
            clip = daw_doc.get_clip(run.clip_id)
            character = daw_doc.get_character(clip.character_id) if clip is not None else None
            lo = max(run_start, block_start) - block_start
            hi = min(run_end, block_end) - block_start
            if hi <= lo:
                continue
            placeholder = run.kind == "placeholder"
            color = character.highlight_color if colors and character is not None and not placeholder else None
            underline = None
            if clip is not None and clip.id in rate_levels:
                underline = ("wave", rate_levels[clip.id])
            elif clip is not None and clip.id in dirty:
                underline = ("dash",)
            shades = ()
            if color is not None and clip is not None:
                shades = self._shade_spans(clip, block_start, block_start + lo, block_start + hi)
            runs.append((lo, hi, placeholder, color, underline, shades))
        words = tuple(self._spans_in(self.word_spans(), block_start, block_end))
        gaps = tuple(self._spans_in(self.untimed_gaps(), block_start, block_end))
        palette = (pal.dirty_underline, pal.fit_far_over, pal.fit_over, pal.panel_alt, pal.text_muted,
                   pal.spell_underline)
        return (tuple(runs), words, gaps, palette, self.spell_spans(daw_doc, block_start, block_end))

    @staticmethod
    def spec_state(spec) -> int:
        """The block state `highlightBlock` stores for `spec` (never -1, the
        state of a block nothing highlighted yet)."""
        return hash(spec) & 0x7FFFFFFF

    def highlightBlock(self, block_text: str) -> None:  # noqa: N802 (Qt override)
        block_start = self.currentBlock().position()
        spec = self.block_spec(block_start, block_start + len(block_text))
        if spec is None:
            return
        runs, words, gaps, palette, misspelled = spec
        dirty_underline, fit_far_over, fit_over, panel_alt, text_muted, spell_underline = palette
        for lo, hi, placeholder, color, underline, shades in runs:
            fmt = QTextCharFormat()
            if placeholder:
                # A subproject's line (phase 4) or a music bed's (phase 5
                # P2): its title or file name, read-only.
                fmt.setBackground(QColor(panel_alt))
                fmt.setFontItalic(True)
            elif color is not None:
                tint = QColor(color)
                tint.setAlpha(HIGHLIGHT_ALPHA)
                fmt.setBackground(tint)
            if underline is not None and underline[0] == "wave":
                fmt.setUnderlineStyle(QTextCharFormat.UnderlineStyle.WaveUnderline)
                fmt.setUnderlineColor(QColor(fit_far_over if underline[1] == "far_over" else fit_over))
            elif underline is not None:
                fmt.setUnderlineStyle(QTextCharFormat.UnderlineStyle.DashUnderline)
                fmt.setUnderlineColor(QColor(dirty_underline))
            self.setFormat(lo, hi - lo, fmt)
            if shades:
                # Transcript details: the odd-numbered segments get the
                # lighter tint.
                light = QTextCharFormat(fmt)
                tint = QColor(color)
                tint.setAlpha(SEGMENT_ALT_ALPHA)
                light.setBackground(tint)
                for start, length in shades:
                    self.setFormat(start, length, light)

        # Imported recording text (phase 5 P3): a faint underline under
        # every word that carries audio, and text typed into a recording
        # (no character, no audio) greyed. Both go over the run's format.
        faint = QColor(text_muted)
        faint.setAlpha(IMPORTED_UNDERLINE_ALPHA)
        for lo, hi in words:
            fmt = QTextCharFormat(self.format(lo))
            if fmt.underlineStyle() == QTextCharFormat.UnderlineStyle.NoUnderline:
                fmt.setUnderlineStyle(QTextCharFormat.UnderlineStyle.SingleUnderline)
                fmt.setUnderlineColor(faint)
                self.setFormat(lo, hi - lo, fmt)
        for lo, hi in gaps:
            fmt = QTextCharFormat(self.format(lo))
            fmt.setForeground(QColor(text_muted))
            self.setFormat(lo, hi - lo, fmt)
        # Options > Spellcheck: a wave under each word the dictionary lacks.
        for lo, hi in misspelled:
            fmt = QTextCharFormat(self.format(lo))
            fmt.setUnderlineStyle(QTextCharFormat.UnderlineStyle.SpellCheckUnderline)
            fmt.setUnderlineColor(QColor(spell_underline))
            self.setFormat(lo, hi - lo, fmt)
        self.setCurrentBlockState(self.spec_state(spec))

    def _shade_spans(self, clip, block_start: int, lo: int, hi: int) -> tuple:
        """Transcript details: `(start, length)` in the block of each
        odd-numbered segment of `clip` inside document range `[lo, hi)`."""
        spans = []
        for piece in self.pieces(clip):
            if piece.index % 2 == 0 or piece.end <= lo or piece.start >= hi:
                continue
            start, end = max(piece.start, lo), min(piece.end, hi)
            spans.append((start - block_start, end - start))
        return tuple(spans)

    @staticmethod
    def _spans_in(spans: list, block_start: int, block_end: int):
        """`(lo, hi)` offsets inside the block of each sorted
        `(doc_start, doc_end)` span that overlaps it."""
        index = bisect.bisect_left(spans, (block_start, block_start))
        # A span starting before the block may still reach into it.
        index = max(0, index - 1)
        for start, end in spans[index:]:
            if start >= block_end:
                break
            lo, hi = max(start, block_start) - block_start, min(end, block_end) - block_start
            if hi > lo:
                yield lo, hi


def _between(items: list, lo: int, hi: int) -> list:
    """The entries of sorted `items` (offsets, or tuples led by one) whose
    offset is in `[lo, hi]`."""
    first = bisect.bisect_left(items, (lo,)) if items and isinstance(items[0], tuple) else bisect.bisect_left(items, lo)
    out = []
    for item in items[first:]:
        offset = item[0] if isinstance(item, tuple) else item
        if offset > hi:
            break
        out.append(item)
    return out


def placeholder_label(clip) -> str:
    """The gutter label on a placeholder line: "Subproject" for a nested
    clip, "Audio" for a music bed."""
    return tr("Audio") if getattr(clip, "is_bed", False) else tr("Subproject")


class TranscriptGutter(QWidget):
    """The page's left margin (TE3, reshaped by UI3 and the page look, PG37).
    Shows the character's color dot and name and, on a second line, the
    clip's own settings and resolved FX, wherever they change from the
    previous line, and a round arrow beside each dirty clip's first visible
    line. Labels open a character picker for the clicked clip; the arrow runs
    a scoped Generate for that one clip.

    A speaker that takes over partway through a line gets a smaller label
    under the line's first one when there is room. Text nobody speaks says
    "Who?" where it starts and on the caret's line; a click picks a speaker
    for that line. An empty line shows the speaker picked for it before it
    has text (`TranscriptEditor.pending_speaker`).

    Imported recordings (phase 5 P3): a recording clip is never stale, so it
    gets a play-only button instead (outlined, where Generate's is filled)
    that plays the timeline from the clip's start (`app.play_clip`). A line
    holding text typed into a recording (`imported.untimed_gaps`) gets a
    small hollow circle: that text has no character and no audio.

    Built as a child of `TranscriptEditor` itself - `QTextEdit` has no
    public `firstVisibleBlock()`/`contentOffset()`, so lines are positioned
    via `document().documentLayout().blockBoundingRect(block)` translated
    by the editor's vertical scrollbar value.
    """

    def __init__(self, editor: "TranscriptEditor"):
        super().__init__(editor)
        self.editor = editor
        self._label_rects: list = []  # [(QRect, line_start, line_end)]
        self._button_rects: list = []  # [(QRect, clip_id)]
        self._blocked_rects: list = []  # [(QRect, reason)]
        self._play_rects: list = []  # [(QRect, clip_id)]
        self._mark_rects: list = []  # [(QRect, line_start, line_end)]
        self._info_rects: list = []  # [(QRect, clip_id)]
        self._inline_rects: list = []  # [(QRect, start, end)] speakers that start mid-line
        self._who_rects: list = []  # [(QRect, line_start, line_end)] lines without one
        self._hover: Optional[QRect] = None
        self._caret_block = -1
        self.setMouseTracking(True)
        editor.cursorPositionChanged.connect(self._on_caret_moved)
        editor.verticalScrollBar().valueChanged.connect(lambda _value: self.update())
        editor.textChanged.connect(self.update)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt override)
        return QSize(GUTTER_WIDTH_PX, 0)

    def _label_key(self, daw_doc, clip):
        if clip is None:
            return (None, None)
        if clip.is_nested:
            return ("nested", clip.id)
        if clip.is_bed:
            return ("bed", clip.id)
        return (clip.character_id, clip_fx_name(daw_doc, clip), own_settings_text(clip))

    def _on_caret_moved(self) -> None:
        number = self.editor.textCursor().blockNumber()
        if number != self._caret_block:
            self._caret_block = number
            self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt override)
        pos = event.position().toPoint()
        label = next((r for rects in (self._inline_rects, self._label_rects, self._who_rects) for r, *_ in rects
                      if r.contains(pos)), None)
        button = any(r.contains(pos) for rects in (self._button_rects, self._play_rects) for r, _ in rects)
        if label is not None or button:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.unsetCursor()
        if button:
            label = None
        if label != self._hover:
            self._hover = label
            self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().leaveEvent(event)
        if self._hover is not None:
            self._hover = None
            self.update()

    def _draw_name(self, painter: QPainter, pal, rect: QRect, text: str, color: Optional[str], muted: bool = False,
                   hover: Optional[QRect] = None) -> None:
        """A color dot (a ring without a color) and a name in `rect`, on the
        hover color when the mouse is on `hover`."""
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if hover is not None and hover == self._hover:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(pal.hover))
            painter.drawRoundedRect(rect.adjusted(-3, -1, 0, 1), 4, 4)
        dot = QRect(rect.left() + 1, rect.center().y() - NAME_DOT_PX // 2, NAME_DOT_PX, NAME_DOT_PX)
        painter.setPen(QPen(QColor(pal.text_muted), 1) if color is None else Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color) if color is not None else Qt.BrushStyle.NoBrush)
        painter.drawEllipse(dot)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        room = rect.adjusted(NAME_DOT_INDENT_PX, 0, -2, 0)
        painter.setPen(QColor(pal.text_muted if muted else pal.text))
        painter.drawText(room, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                         painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, max(1, room.width())))

    @staticmethod
    def _text_top(block, rect, metrics) -> int:
        """The y at which a name drawn with `metrics` sits on the baseline of
        the block's first line."""
        line = block.layout().lineAt(0) if block.layout().lineCount() else None
        if line is None or not line.isValid():
            return int(rect.top())
        inset = block.blockFormat().topMargin()
        return int(rect.top() + inset + line.y() + line.ascent() - metrics.ascent())

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt override)
        pal = theme.current()
        painter = QPainter(self)
        painter.fillRect(event.rect(), QColor(pal.panel))
        if self.x() > 1:
            # The page's left edge; the editor draws the right one.
            painter.setPen(QColor(pal.border))
            painter.drawLine(0, 0, 0, self.height())
        self._inline_rects = []
        self._who_rects = []
        self._label_rects = []
        self._button_rects = []
        self._play_rects = []
        self._mark_rects = []
        self._blocked_rects = []
        self._info_rects = []

        daw_doc = self.editor.app.document
        qt_doc = self.editor.document()
        layout = qt_doc.documentLayout()
        # The viewport's own top edge is the frame's width below the gutter's.
        scroll = self.editor.verticalScrollBar().value() - self.editor.viewport().y()
        dirty_ids = daw_doc.dirty_ids()
        queued_fn = getattr(self.editor.app, "queued_clip_ids", None)
        queue_states = queued_fn() if callable(queued_fn) else {}
        labelled_dirty: set = set()
        recording: dict = {}

        def is_recording(clip) -> bool:
            if clip.id not in recording:
                recording[clip.id] = imported.is_recording_clip(clip) and any(s.audio_path for s in clip.segments)
            return recording[clip.id]

        gaps = derived.cached(daw_doc, "untimed_gaps", imported.untimed_gaps)
        # Transcript details: a status dot and the clip's length at each
        # clip's first line; the name label moves right for the dot.
        info_on = bool(self.editor._highlighter.details().get("details_clip_info"))
        indent = STATUS_DOT_INDENT_PX if info_on else 0
        info_done: set = set()
        info_cache: dict = {}

        base_font = QFont(self.font())
        small_font = QFont(base_font)
        small_font.setPointSizeF(max(6.0, base_font.pointSizeF() - 1.5))
        base_metrics = QFontMetrics(base_font)
        metrics_h = base_metrics.height()
        caret_block = self.editor.textCursor().blockNumber()
        pending_block, pending_character = self.editor.pending_speaker()

        # Start at the first visible line rather than the top of the
        # document: a clip that already had its label, button or info on
        # a line above the viewport is found from its extent.
        block = self._first_visible_block(qt_doc, layout, scroll)
        first_position = block.position() if block.isValid() else 0
        above = block.previous()
        previous_key = self._label_key(daw_doc, daw_doc.clip_covering(above.position())) if above.isValid() else None
        unspoken = above.isValid() and bool(above.text().strip()) and daw_doc.clip_covering(above.position()) is None
        seen: set = set()
        while block.isValid():
            rect = layout.blockBoundingRect(block).translated(0, -scroll)
            if rect.top() > self.height():
                break
            clip_here = daw_doc.clip_covering(block.position())
            if clip_here is not None and clip_here.id not in seen:
                seen.add(clip_here.id)
                if self._starts_a_line_above(qt_doc, daw_doc, clip_here, first_position):
                    info_done.add(clip_here.id)
                    if clip_here.id in dirty_ids or is_recording(clip_here):
                        labelled_dirty.add(clip_here.id)
            if rect.bottom() < 0:
                # Off the top - still track the key so the first visible
                # line labels only if it differs from the hidden line above.
                previous_key = self._label_key(daw_doc, clip_here)
                if clip_here is not None and (clip_here.id in dirty_ids or is_recording(clip_here)):
                    labelled_dirty.add(clip_here.id)
                if clip_here is not None:
                    info_done.add(clip_here.id)
                block = block.next()
                continue

            line_start = block.position()
            line_end = line_start + len(block.text())
            clip = daw_doc.clip_covering(line_start)
            character = daw_doc.get_character(clip.character_id) if clip is not None else None
            key = self._label_key(daw_doc, clip)

            top = self._text_top(block, rect, base_metrics)
            # Down to the next line: the block's own rect leaves out the
            # space under it, which a second row under a name can use.
            after = block.next()
            bottom = int(layout.blockBoundingRect(after).top() - scroll if after.isValid()
                         else rect.bottom() + PARAGRAPH_GAP_PX)
            line_h = max(bottom - top, 1)
            text_right = self.width() - GUTTER_BUTTON_PX - 10
            has_gap = any(g_start < line_end and g_end > line_start for g_start, g_end in gaps)

            name_right = text_right
            if info_on and clip is not None and clip.id not in info_done and not clip.has_placeholder:
                info_done.add(clip.id)
                name_right = self._draw_clip_info(painter, pal, daw_doc, clip, clip.id in dirty_ids, info_cache,
                                                  top, metrics_h, small_font,
                                                  text_right - (GUTTER_BUTTON_PX + 4 if has_gap else 0))

            if key != previous_key and clip is not None and clip.has_placeholder:
                # A subproject's line (phase 4) or a music bed's (phase 5
                # P2): labelled, no picker, and never a play button (a bed
                # is never stale).
                name_rect = QRect(4 + indent, top, text_right - 4 - indent, metrics_h)
                painter.setFont(base_font)
                painter.setPen(QColor(pal.gutter_text))
                painter.drawText(name_rect, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                                 placeholder_label(clip))
            elif key != previous_key and character is not None:
                name_rect = QRect(4 + indent, top, max(1, name_right - 4 - indent), metrics_h)
                fx_name, own_text = key[1], key[2]
                inline = self._inline_speakers(daw_doc, line_start, line_end)
                # The next line's name starts a little below its top edge.
                two_rows = line_h >= metrics_h + QFontMetrics(small_font).height() - ROW_SLACK_PX
                has_row = bool(fx_name or own_text) and two_rows and not inline
                label_height = 2 * metrics_h if has_row else metrics_h
                label_rect = QRect(4, top, text_right - 4, label_height if inline else max(label_height, line_h))
                painter.setFont(base_font)
                self._draw_name(painter, pal, name_rect, character.name, character.highlight_color, hover=label_rect)
                if fx_name or own_text:
                    fx_text = ", ".join(t for t in (own_text, f"FX: {fx_name}" if fx_name else "") if t)
                    if has_row:
                        fx_rect = QRect(4 + indent + NAME_DOT_INDENT_PX, top + metrics_h,
                                        text_right - 4 - indent - NAME_DOT_INDENT_PX, metrics_h)
                        painter.setFont(small_font)
                        painter.setPen(QColor(pal.gutter_text))
                        painter.drawText(fx_rect, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                                         painter.fontMetrics().elidedText(fx_text, Qt.TextElideMode.ElideRight,
                                                                          fx_rect.width()))
                    else:
                        # No room under the name: the row goes to the tooltip.
                        self.setToolTip(fx_text)
                self._label_rects.append((label_rect, line_start, line_end))
                self._draw_inline_speakers(painter, pal, inline, top + label_height, bottom, text_right,
                                           small_font)
            elif clip is not None and not clip.has_placeholder:
                self._draw_inline_speakers(painter, pal, self._inline_speakers(daw_doc, line_start, line_end), top,
                                           bottom, text_right, small_font)

            if block.blockNumber() == pending_block and pending_character is not None:
                painter.setFont(base_font)
                self._draw_name(painter, pal, QRect(4 + indent, top, text_right - 4 - indent, metrics_h),
                                pending_character.name, pending_character.highlight_color, muted=True)
            elif clip is None and block.text().strip():
                here = block.blockNumber() == caret_block
                if daw_doc.characters and not has_gap and (here or not unspoken):
                    who = QRect(4 + indent, top, NAME_DOT_INDENT_PX + base_metrics.horizontalAdvance(tr("Who?")) + 8,
                                metrics_h)
                    painter.setFont(base_font)
                    self._draw_name(painter, pal, who, tr("Who?"), None, muted=True, hover=who)
                    self._who_rects.append((who, line_start, line_end))
                    self._draw_inline_speakers(painter, pal, self._inline_speakers(daw_doc, line_start, line_end),
                                               top + metrics_h, bottom, text_right, small_font)
                unspoken = True
            if clip is not None:
                unspoken = False

            if clip is not None and clip.id in dirty_ids and clip.id not in labelled_dirty:
                labelled_dirty.add(clip.id)
                btn = QRect(self.width() - GUTTER_BUTTON_PX - 4, top + max(0, (min(line_h, metrics_h) - GUTTER_BUTTON_PX) // 2),
                            GUTTER_BUTTON_PX, GUTTER_BUTTON_PX)
                blocked = self.editor.app.cannot_generate(clip)
                if blocked:
                    # Its engine isn't installed (grill EN6): no button, the
                    # reason as the tooltip over where it would be.
                    self._blocked_rects.append((btn, blocked))
                elif clip.id in queue_states:
                    # Queued or generating: a mark instead of the button. A
                    # click still generates it next.
                    self._draw_queue_mark(painter, btn, pal, queue_states[clip.id])
                    self._button_rects.append((btn, clip.id))
                else:
                    self._draw_play_button(painter, btn, pal)
                    self._button_rects.append((btn, clip.id))
            elif clip is not None and is_recording(clip) and clip.id not in labelled_dirty:
                labelled_dirty.add(clip.id)
                btn = QRect(self.width() - GUTTER_BUTTON_PX - 4, top + max(0, (min(line_h, metrics_h) - GUTTER_BUTTON_PX) // 2),
                            GUTTER_BUTTON_PX, GUTTER_BUTTON_PX)
                self._draw_play_button(painter, btn, pal, outline=True)
                self._play_rects.append((btn, clip.id))

            if has_gap:
                mark = QRect(self.width() - 2 * GUTTER_BUTTON_PX - 8,
                             top + max(0, (min(line_h, metrics_h) - GUTTER_BUTTON_PX) // 2),
                             GUTTER_BUTTON_PX, GUTTER_BUTTON_PX)
                self._draw_untimed_mark(painter, mark, pal)
                self._mark_rects.append((mark, line_start, line_end))

            previous_key = key
            block = block.next()

    @staticmethod
    def _inline_speakers(daw_doc, line_start: int, line_end: int) -> list:
        """`(start, end, character)` of each run after the line's first one
        that has another speaker than the run before it."""
        out, previous = [], None
        for i, (run, start, end) in enumerate(daw_doc.index().runs_in(line_start, line_end)):
            clip = daw_doc.get_clip(run.clip_id) if run.clip_id is not None else None
            character = daw_doc.get_character(clip.character_id) if clip is not None else None
            if i and character is not None and character is not previous:
                out.append((max(start, line_start), min(end, line_end), character))
            previous = character
        return out

    def _draw_inline_speakers(self, painter: QPainter, pal, speakers: list, y: int, bottom: int, right: int,
                              font: QFont) -> None:
        """The speakers that start mid-line, smaller, from `y` down as far as
        the line has room."""
        height = QFontMetrics(font).height()
        for start, end, character in speakers:
            if y + height > bottom + ROW_SLACK_PX:
                break
            rect = QRect(12, y, right - 12, height)
            painter.setFont(font)
            self._draw_name(painter, pal, rect, character.name, character.highlight_color, hover=rect)
            self._inline_rects.append((rect, start, end))
            y += height

    @staticmethod
    def _first_visible_block(qt_doc, layout, scroll: int):
        """The first block whose bottom is below the viewport's top, found
        by bisecting block numbers on `blockBoundingRect`."""
        lo, hi = 0, max(0, qt_doc.blockCount() - 1)
        while lo < hi:
            mid = (lo + hi) // 2
            if layout.blockBoundingRect(qt_doc.findBlockByNumber(mid)).bottom() - scroll < 0:
                lo = mid + 1
            else:
                hi = mid
        return qt_doc.findBlockByNumber(lo)

    @staticmethod
    def _starts_a_line_above(qt_doc, daw_doc, clip, limit: int) -> bool:
        """True when a line starting before offset `limit` starts inside
        `clip`: the clip already got its label, button and info there."""
        extent = daw_doc.clip_extent(clip.id)
        if extent is None:
            return False
        start, end = extent
        block = qt_doc.findBlock(start)
        if block.position() < start:
            block = block.next()
        while block.isValid() and block.position() < min(end, limit):
            if daw_doc.clip_covering(block.position()) is clip:
                return True
            block = block.next()
        return False

    def _draw_clip_info(self, painter: QPainter, pal, daw_doc, clip, stale: bool, cache: dict,
                        top: int, line_h: int, font: QFont, right: int) -> int:
        """Transcript details: the status dot at the left edge and the
        clip's length right-aligned against `right`. Returns the x the
        name label may run to. `cache["rates"]` (the learned speaking
        rates a stale clip's estimate needs) is filled once per paint."""
        dot = QRect(2, top + (line_h - STATUS_DOT_PX) // 2, STATUS_DOT_PX, STATUS_DOT_PX)
        self._draw_status_dot(painter, dot, pal, clip.status)
        self._info_rects.append((dot, clip.id))
        try:
            if stale and "rates" not in cache:
                cache["rates"] = fit_ops.speaking_rates(daw_doc)
            length = self.editor.app.clip_length_text(clip, stale, cache.get("rates")) if hasattr(
                self.editor.app, "clip_length_text") else None
        except Exception:
            length = None
        if not length:
            return right
        painter.setFont(font)
        width = painter.fontMetrics().horizontalAdvance(length)
        box = QRect(right - width, top, width, line_h)
        painter.setPen(QColor(pal.text_muted if stale else pal.gutter_text))
        painter.drawText(box, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight), length)
        self._info_rects.append((box, clip.id))
        return box.left() - 4

    @staticmethod
    def _draw_status_dot(painter: QPainter, rect: QRect, pal, status: str) -> None:
        """To do: a hollow circle. Generated, approved, needs rewrite: a
        filled one in the accent, green and red."""
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if status == "todo":
            painter.setPen(QPen(QColor(pal.text_muted), 1.2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
        else:
            color = QColor({"approved": pal.status_approved, "needs_rewrite": pal.dirty_underline}.get(
                status, pal.accent))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
        painter.drawEllipse(rect)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

    @staticmethod
    def _draw_queue_mark(painter: QPainter, rect: QRect, pal, state: str) -> None:
        """A stale clip in the generation queue: a ring while it waits, a
        filled dot while it generates, the status dot's size."""
        dot = QRect(0, 0, STATUS_DOT_PX + 2, STATUS_DOT_PX + 2)
        dot.moveCenter(rect.center())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if state == "running":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(pal.queue_running))
        else:
            painter.setPen(QPen(QColor(pal.queue_waiting), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(dot)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

    @staticmethod
    def _draw_play_button(painter: QPainter, rect: QRect, pal, outline: bool = False) -> None:
        """Generate's round arrow (new audio is needed), or with `outline` a
        recording's play-only triangle in the gutter's text color."""
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        color = QColor(pal.gutter_text if outline else pal.dirty_underline)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if not outline:
            painter.setPen(QPen(color, 1.6))
            painter.drawArc(rect.adjusted(3, 3, -3, -3), 30 * 16, 290 * 16)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            tip = QPoint(rect.right() - 2, rect.top() + 7)
            painter.drawPolygon(QPolygon([tip, tip + QPoint(0, -6), tip + QPoint(-6, 0)]))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            return
        painter.setPen(QPen(color, 1))
        tri = QPolygon([
            QPoint(rect.left() + 4, rect.top() + 3),
            QPoint(rect.right() - 3, rect.center().y()),
            QPoint(rect.left() + 4, rect.bottom() - 2),
        ])
        painter.drawPolygon(tri)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

    @staticmethod
    def _draw_untimed_mark(painter: QPainter, rect: QRect, pal) -> None:
        """The "no character" mark: a small hollow circle."""
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(QColor(pal.text_muted), 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(rect.center(), 4, 4)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

    def button_rects(self) -> list:
        return list(self._button_rects)

    def play_rects(self) -> list:
        """`(QRect, clip_id)` of each recording clip's play-only button."""
        return list(self._play_rects)

    def blocked_rects(self) -> list:
        """`(QRect, reason)` where a stale clip's button would be, for a
        clip whose engine isn't installed."""
        return list(self._blocked_rects)

    def mark_rects(self) -> list:
        """`(QRect, line_start, line_end)` of each "no character" mark."""
        return list(self._mark_rects)

    def who_rects(self) -> list:
        """`(QRect, line_start, line_end)` of each "Who?"."""
        return list(self._who_rects)

    def inline_rects(self) -> list:
        """`(QRect, start, end)` of each speaker label for a run that starts
        partway through a line."""
        return list(self._inline_rects)

    def info_rects(self) -> list:
        """`(QRect, clip_id)` of each status dot and length label
        (transcript details)."""
        return list(self._info_rects)

    def tooltip_at(self, pos) -> Optional[str]:
        """The source text of the clip whose label is at `pos`, if any, or
        what a "no character" mark means."""
        for rect, _line_start, _line_end in self._mark_rects:
            if rect.contains(pos):
                return tr(UNTIMED_TOOLTIP)
        for rect, _clip_id in self._play_rects:
            if rect.contains(pos):
                return tr("Play this recording")
        for rect, clip_id in self._info_rects:
            if rect.contains(pos):
                clip = self.editor.app.document.get_clip(clip_id)
                if clip is not None and hasattr(self.editor.app, "clip_info_text"):
                    return self.editor.app.clip_info_text(clip)
        for rect, reason in self._blocked_rects:
            if rect.contains(pos):
                return tr("{reason}: this clip can't be generated here.", reason=reason)
        for rect, clip_id in self._button_rects:
            if rect.contains(pos):
                return tr("This clip needs new audio. Click to generate it.")
        for rect, _line_start, _line_end in self._who_rects:
            if rect.contains(pos):
                return tr("Nobody speaks this yet. Click to pick a character.")
        for rect, line_start, _line_end in self._inline_rects + self._label_rects:
            if rect.contains(pos):
                clip = self.editor.app.document.clip_covering(line_start)
                if clip is not None and clip.source_text:
                    return tr("Source: {source_text}", source_text=clip.source_text)
        return None

    def event(self, event) -> bool:  # noqa: N802 (Qt override)
        if event.type() == QEvent.Type.ToolTip:
            text = self.tooltip_at(event.pos())
            if text:
                QToolTip.showText(event.globalPos(), text, self)
                return True
        return super().event(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        pos = event.position().toPoint()
        for rect, clip_id in self._button_rects:
            if rect.contains(pos):
                self.editor.app.generate_clip(clip_id)
                return
        for rect, clip_id in self._play_rects:
            if rect.contains(pos):
                self.editor.app.play_clip(clip_id)
                return
        for rect, line_start, line_end in self._inline_rects + self._label_rects + self._who_rects:
            if rect.contains(pos):
                menu = self._build_picker_menu(line_start, line_end)
                if menu is not None:
                    menu.exec(event.globalPosition().toPoint())
                return

    def _build_picker_menu(self, line_start: int, line_end: int) -> Optional[QMenu]:
        """Split out from `mousePressEvent` so tests can inspect/trigger the
        picker without ever calling the blocking `.exec()`. Widens
        `[line_start, line_end)` out to the clicked clip's full extent first
        (a label represents the whole clip, not just the one line it happens
        to be painted next to)."""
        daw_doc = self.editor.app.document
        clip = daw_doc.clip_covering(line_start)
        if clip is not None:
            extent = daw_doc.clip_extent(clip.id)
            if extent is not None:
                line_start, line_end = extent
        if line_end <= line_start:
            return None

        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        current = clip.character_id if clip is not None else None

        def _pick(character_id):
            self.editor.set_speaker(character_id, (line_start, line_end))

        add_character_actions(menu, daw_doc.characters, current, _pick)
        menu.addSeparator()
        self.editor.add_character_entries(menu, daw_doc.get_character(current), (line_start, line_end))
        return menu


class TranscriptEditor(QTextEdit):
    """The transcript panel's editor (see docks/transcript_dock.py). Keeps
    `app.document` in sync with every keystroke via `Document.replace_text`,
    and adds a Characters-menu/copy-paste/shorthand authoring path on top of
    plain text entry.
    """

    CHARACTER_ID_MIME_TYPE = "application/x-kokorogui-character-id"

    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.app = app
        # Ordinary typing rides Qt's own native undo/redo - see the module
        # docstring.
        self.setUndoRedoEnabled(True)
        self._suppress_contents_change = False
        # None outside of an active insertFromMimeData call; an int
        # accumulator while one is in progress, since a single paste can
        # fire more than one contentsChange signal (e.g. removing a prior
        # selection, then inserting) and the *net* chars added is what
        # assign_character_to_range needs.
        self._paste_chars_accumulator: Optional[int] = None
        # True while a paste of timed text is inserted: every text change
        # then goes through `TextEditCommand`, so the insert and its
        # `ApplyWordsCommand` undo as one step (`push_joined`).
        self._joined_edit = False
        # True while `replace_ranges` makes many edits: the highlighter is
        # detached for the batch, so `_on_contents_change` leaves the blocks
        # alone and the whole document is highlighted once at the end.
        self._batch_edit = False
        # Guards against _on_selection_model_changed's own setTextCursor()
        # call bouncing straight back into _on_cursor_position_changed.
        self._updating_from_model = False
        # The other way round: True while the caret or a drag here sets the
        # app's selection, so `_on_selection_model_changed` doesn't answer
        # its own editor by widening the highlight to the whole clip.
        self._pushing_selection = False
        # Where the left button went down, None between clicks. A release
        # that selected nothing is a click (`_click_seek`).
        self._press_pos: Optional[QPoint] = None

        self._highlighter = ClipHighlighter(self.document(), lambda: self.app.document, self._details_flags,
                                            self._spell_dictionary,
                                            lambda: bool(self.app.settings.get("transcript_colors", True)))
        # Pasted text comes in plain: the page has one look.
        self.setAcceptRichText(False)
        self.undo_coordinator = UndoCoordinator(
            self.document(), self.app.document.undo_stack, self._on_custom_stack_changed, self._run_joined
        )

        # Before the first edit: the margin is part of the document's root
        # frame, so setting it later would land in the undo history.
        self.document().setDocumentMargin(PAGE_MARGIN_PX)
        # The `@` a speaker is being typed after (a cursor, so it moves with
        # the text), None while none is. The speaker picked for a line that
        # has no text yet: `(cursor on the line, character_id)`.
        self._mention: Optional[QTextCursor] = None
        self._pending: Optional[tuple] = None

        # Left gutter - reserves its own width via setViewportMargins so it
        # scrolls/resizes in lockstep with the text (see _layout_page).
        self._gutter = TranscriptGutter(self)
        # The dock on either side of the page.
        self._desk = [QWidget(self), QWidget(self)]
        for side in self._desk:
            side.setObjectName("transcript_desk")
            side.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._page_margins: Optional[tuple] = None
        self._layout_page()

        self.highlight_bar = HighlightBar(self)
        self.highlight_bar.picked.connect(self.set_speaker)
        self.highlight_bar.newRequested.connect(self.new_speaker)
        self.speaker_picker = SpeakerPicker(self)
        self.speaker_picker.picked.connect(self._choose_mention)
        self.selectionChanged.connect(self._sync_bar)
        self.verticalScrollBar().valueChanged.connect(self._place_tools)
        self.textChanged.connect(self._apply_pending_speaker)

        # Split rules (UI2): boundaries as document offsets, recomputed on a
        # debounce after edits.
        self._split_boundaries: list = []
        self._segment_marks: list = []
        self._gap_labels: list = []
        self._rewrite_spans: list = []
        self._split_timer = QTimer(self)
        self._split_timer.setSingleShot(True)
        self._split_timer.setInterval(SPLIT_RULE_DEBOUNCE_MS)
        self._split_timer.timeout.connect(self.refresh_split_rules)

        self._playing_clip_id: Optional[str] = None
        self._playing_clip_selections: list = []
        self._playing_word: Optional[tuple] = None
        # Find and replace: the bar's matches as sorted `(start, end)` and
        # the index of the current one. Only the matches on screen become
        # `ExtraSelection`s (`_find_selections`).
        self._find_spans: list = []
        self._find_current: Optional[int] = None
        # Edit > Attribute Dialogue (plan 26) while its dialog is open: the
        # planned quotes as sorted `(start, end, color)`, color None for the
        # theme's warning color. Drawn like the find matches, only in view.
        self._attribution_marks: list = []
        self._attribution_starts: list = []
        self.verticalScrollBar().valueChanged.connect(self._on_scrolled_for_find)

        self.document().contentsChange.connect(self._on_contents_change)
        self.cursorPositionChanged.connect(self._on_cursor_position_changed)
        self.cursorPositionChanged.connect(self._sync_mention)
        self.app.selection.changed.connect(self._on_selection_model_changed)
        if hasattr(self.app.selection, "playingChanged"):
            self.app.selection.playingChanged.connect(self._on_playing_changed)
        if hasattr(self.app, "themeChanged"):
            self.app.themeChanged.connect(self._on_theme_changed)

        self.load_text(self.app.document.text)
        self._apply_theme_colors()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(event)
        self._layout_page()
        self._place_tools()

    # -- the page (PG37) -------------------------------------------------------

    def _layout_page(self) -> None:
        """Centers the page in a dock wider than it; a narrower dock is all
        page."""
        width = self.width()
        page = min(width, PAGE_MAX_PX)
        left = (width - page) // 2
        margins = (left + GUTTER_WIDTH_PX, 0, width - page - left, 0)
        self._gutter.setGeometry(left, 0, GUTTER_WIDTH_PX, self.height())
        if margins != self._page_margins:
            self._page_margins = margins
            self.setViewportMargins(*margins)
        self._desk[0].setGeometry(0, 0, left, self.height())
        self._desk[1].setGeometry(self.viewport().geometry().right() + 1, 0, margins[2], self.height())

    def _format_page(self) -> None:
        """The line spacing, on every paragraph of a text just loaded. New
        paragraphs take it from the one they are typed in. The undo history
        is empty at this point; turning it off keeps this out of it."""
        document = self.document()
        document.setUndoRedoEnabled(False)
        spacing = QTextBlockFormat()
        spacing.setLineHeight(LINE_HEIGHT_PERCENT, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
        spacing.setBottomMargin(PARAGRAPH_GAP_PX)
        cursor = QTextCursor(document)
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.mergeBlockFormat(spacing)
        document.setUndoRedoEnabled(True)

    # -- theme ---------------------------------------------------------------

    def _apply_theme_colors(self) -> None:
        pal = theme.current()
        self.setStyleSheet(f"QTextEdit, QTextEdit:focus {{ background: {pal.panel}; color: {pal.text}; border: none; }}"
                           f"QWidget#transcript_desk {{ background: {pal.window}; }}")
        font = QFont(self.font())
        font.setPointSize(theme.EDITOR_FONT_POINT_SIZE)
        self.setFont(font)

    def _on_theme_changed(self) -> None:
        self._apply_theme_colors()
        self.rehighlight()
        self.viewport().update()

    # -- Document sync -----------------------------------------------------

    def _on_contents_change(self, position: int, chars_removed: int, chars_added: int) -> None:
        if self._paste_chars_accumulator is not None:
            self._paste_chars_accumulator += chars_added
        if self._suppress_contents_change:
            self.undo_coordinator.edit_seen()
            return
        new_text = self.toPlainText()
        document = self.app.document
        replaying = self.undo_coordinator.replaying
        if not replaying and (self._joined_edit or document.edit_touches_imported(position, chars_removed)):
            # Imported recording text (phase 5 P3): Qt's native undo would
            # give back the characters but not their word timing, so the
            # edit is also a `TextEditCommand`, joined to the native step.
            # An undo or redo replaying a native step never pushes one: that
            # would land on the stack in the middle of the replay.
            self.undo_coordinator.push_joined(TextEditCommand(position, chars_removed, chars_added, new_text))
        else:
            document.replace_text(position, chars_removed, chars_added, new_text)
        self.undo_coordinator.edit_seen()
        # The highlighter's own contentsChange slot ran before this one (it
        # connected first, at construction) against the pre-edit run list -
        # re-paint the touched blocks now that the run list caught up.
        self._highlighter.invalidate_dirty()
        if not self._batch_edit:
            first = self.document().findBlock(position)
            last = self.document().findBlock(position + max(chars_added, 0))
            block = first
            while block.isValid():
                self._highlighter.rehighlightBlock(block)
                if block == last:
                    break
                block = block.next()
        self._split_timer.start()
        self.app.schedule_save()
        # Deferred: a burst of typing costs one timeline refresh.
        request = getattr(self.app, "request_timeline_refresh", None)
        if request is not None:
            request()
        else:
            self.app.refresh_timeline()

    def load_text(self, text: str) -> None:
        """Sets the editor's text without treating it as a user edit -
        `app.document.replace_text` is not called. Used at construction to
        seed from `app.document.text`, and by "load a different project"."""
        # A reload isn't the user moving the caret: it mustn't select the
        # clip that happens to sit at offset 0 (a subproject's line would
        # move the docks into it).
        # Attribution marks are offsets into the old text.
        self._attribution_marks, self._attribution_starts = [], []
        self._mention = self._pending = None
        self._suppress_contents_change = True
        was_updating, self._updating_from_model = self._updating_from_model, True
        try:
            self.setPlainText(text)
            self._format_page()
        finally:
            self._suppress_contents_change = False
            self._updating_from_model = was_updating
        # setPlainText cleared Qt's undo history.
        if getattr(self, "undo_coordinator", None) is not None:
            self.undo_coordinator.native_history_cleared()
        self.rehighlight()

    def rebind_document(self) -> None:
        """After `app.document` was swapped for another `Document` (File >
        New/Open): reload the text, point the undo coordinator at the new
        stack, repaint."""
        self.undo_coordinator = UndoCoordinator(
            self.document(), self.app.document.undo_stack, self._on_custom_stack_changed, self._run_joined
        )
        self.document().clearUndoRedoStacks()
        self.load_text(self.app.document.text)

    def rehighlight(self) -> None:
        """Brings every block's highlight (and the gutter's labels) up to
        date with `app.document` - the one entry point every tagging
        operation calls after mutating the document, and what a
        custom-stack undo/redo calls too. Only a block whose
        `ClipHighlighter.block_spec` differs from the one it was painted
        with is highlighted again, so a change to one clip repaints that
        clip's lines."""
        highlighter = self._highlighter
        highlighter.invalidate_dirty()
        block = self.document().begin()
        while block.isValid():
            start = block.position()
            spec = highlighter.block_spec(start, start + block.length() - 1)
            if spec is not None and block.userState() != highlighter.spec_state(spec):
                highlighter.rehighlightBlock(block)
            block = block.next()
        self._after_rehighlight()

    def update_gutter(self) -> None:
        """Repaints the gutter (the queue's marks changed)."""
        self._gutter.update()

    def rehighlight_all(self) -> None:
        """`rehighlight` of every block, whatever it was painted with
        (Options > Force refresh)."""
        self._highlighter.rehighlight()
        self._after_rehighlight()

    def _after_rehighlight(self) -> None:
        self._gutter.update()
        self.refresh_split_rules()
        # The caret strip shows the caret clip's staleness and length.
        dock = getattr(self.app, "transcript_dock", None)
        if dock is not None and hasattr(dock, "refresh_info_strip"):
            dock.refresh_info_strip()

    def _on_custom_stack_changed(self) -> None:
        """Called by `undo_coordinator` after every custom-stack undo/redo -
        a custom-stack action changed `app.document.runs`/`clips` directly,
        with no signal Qt can observe on its own. A command that changed the
        text (a sub-range replace, a reorder, New Subproject) reloads it."""
        self.app.after_undo_or_redo(self.app.document.undo_stack.take_moved())
        if self.toPlainText() != self.app.document.text:
            self.load_text(self.app.document.text)
        self.rehighlight()
        # A subtitle import adds characters in the same step; its undo
        # takes them away again.
        dock = getattr(self.app, "transcript_dock", None)
        if dock is not None:
            dock.refresh_character_choices()
        self.app.schedule_save()
        self.app.refresh_timeline()
        self.app.reload_selection_docks()

    def _run_joined(self, step) -> None:
        """Undo or redo of a joined step (`UndoCoordinator.push_joined`):
        `step` moves Qt's text and the custom stack together, with the
        document sync off since the custom commands restore the runs. Text
        Qt coalesced into the same native step after the joined edit (a
        few more keystrokes) reaches the document afterwards
        (`_align_document_text`)."""
        self._suppress_contents_change = True
        try:
            step()
        finally:
            self._suppress_contents_change = False
        self._align_document_text()
        self._on_custom_stack_changed()

    def _align_document_text(self) -> None:
        """Brings `app.document`'s text in line with the editor's by one
        `replace_text` over the span where they differ, as if typed."""
        old, new = self.app.document.text, self.toPlainText()
        if old == new:
            return
        prefix = 0
        limit = min(len(old), len(new))
        while prefix < limit and old[prefix] == new[prefix]:
            prefix += 1
        suffix = 0
        while suffix < limit - prefix and old[-1 - suffix] == new[-1 - suffix]:
            suffix += 1
        self.app.document.replace_text(prefix, len(old) - prefix - suffix, len(new) - prefix - suffix, new)

    def _push_assign_character(self, start: int, end: int, character_id, clip_overrides=None,
                               joined: bool = False) -> None:
        """Shared tail end of every character-assignment authoring path
        (Characters menu, gutter picker, header combo, paste-splitting, the
        `[Speaker:FX]:` shorthand, the `@` picker). A range over a
        placeholder line (a subproject's or a music bed's) is refused.
        `joined` makes it one undo step with the text edit just made."""
        if self.app.document.overlaps_nested(start, end):
            self.app.set_status(tr("A subproject's or an audio file's line can't be assigned a character."),
                                "warning")
            return
        command = AssignCharacterCommand(start, end, character_id, clip_overrides=clip_overrides)
        if joined:
            self.undo_coordinator.push_joined(command)
        else:
            self.app.document.undo_stack.push(command)
        self.rehighlight()
        self.app.schedule_save()
        self.app.refresh_timeline()

    # -- split rules (UI2) ---------------------------------------------------

    def split_boundaries(self) -> list:
        return list(self._split_boundaries)

    def segment_marks(self) -> list:
        """`(offset, level)` of each segment boundary drawn as a bar: where
        the next segment starts, after a cut at a pause or a forced word
        break (transcript details)."""
        return list(self._segment_marks)

    def gap_labels(self) -> list:
        """`(offset, text)` of each gap label, at the start of the clip it
        precedes (transcript details)."""
        return list(self._gap_labels)

    def rewrite_spans(self) -> list:
        """`(start, end)` of each stretch the lexicon rewrites, marked with
        a dotted line along the top of its text (transcript details)."""
        return list(self._rewrite_spans)

    def _details_flags(self) -> dict:
        flags = getattr(self.app, "details_flags", None)
        return flags() if flags is not None else {}

    def _spell_dictionary(self, character):
        """The dictionary Options > Spellcheck underlines `character`'s
        words with, None while the option is off."""
        provider = getattr(self.app, "spellcheck_dictionary", None)
        return provider(character) if provider is not None else None

    def _refresh_details_marks(self) -> None:
        """The segment bars and gap labels `paintEvent` draws, from the
        highlighter's per-cycle pieces."""
        daw_doc = self.app.document
        flags = self._highlighter.details()
        marks, labels, rewrites = [], [], []
        gap_texts = {}
        if flags.get("details_gaps") and hasattr(self.app, "gap_labels"):
            try:
                gap_texts = self.app.gap_labels(daw_doc)
            except Exception:
                gap_texts = {}
        for clip in daw_doc.clips:
            pieces = self._highlighter.pieces(clip)
            for piece, following in zip(pieces, pieces[1:]):
                if piece.level in (PAUSE, WORD):
                    marks.append((following.start, piece.level))
            rewrites.extend((start, end) for start, end, _spoken in self._highlighter.rewrites(clip))
            if clip.id in gap_texts:
                extent = daw_doc.clip_extent(clip.id)
                if extent is not None:
                    labels.append((extent[0], gap_texts[clip.id]))
        self._segment_marks = sorted(marks)
        self._gap_labels = sorted(labels)
        self._rewrite_spans = sorted(rewrites)

    def refresh_split_rules(self) -> None:
        daw_doc = self.app.document
        text_len = len(daw_doc.text)
        boundaries = set()
        for clip in daw_doc.clips:
            extent = daw_doc.clip_extent(clip.id)
            if extent is not None:
                boundaries.add(extent[0])
                boundaries.add(extent[1])
        try:
            triples, _unmatched = plan_auto_split_clips(
                daw_doc, split_by_paragraph=bool(self.app.settings.get("auto_split_by_paragraph", False))
            )
        except Exception:
            triples = []
        for start, end, _cid in triples:
            boundaries.add(start)
            boundaries.add(end)
        boundaries.discard(0)
        boundaries.discard(text_len)
        self._split_boundaries = sorted(b for b in boundaries if 0 < b < text_len)
        self._refresh_details_marks()
        self.viewport().update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().paintEvent(event)
        self._paint_page()
        if not (self._split_boundaries or self._segment_marks or self._gap_labels or self._rewrite_spans):
            return
        pal = theme.current()
        painter = QPainter(self.viewport())
        rule = QColor(pal.split_rule)
        rule.setAlpha(SPLIT_RULE_ALPHA)
        pen = QPen(rule, 1, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        width = self.viewport().width()
        # Only the marks whose offsets fall on screen: each list is sorted,
        # so a bisect finds them without a caret rect per offset in the
        # document.
        lo, hi = self._visible_range()
        for offset in _between(self._split_boundaries, lo, hi):
            rect = self._visible_caret_rect(offset)
            if rect is None:
                continue
            if self._at_line_start(offset):
                y = rect.top()
                painter.drawLine(0, y, width, y)
            else:
                # Mid-line boundary: a short vertical tick at the caret x.
                painter.drawLine(rect.left(), rect.top(), rect.left(), rect.bottom())
        self._paint_segment_marks(painter, pal, lo, hi)
        self._paint_rewrites(painter, pal, lo, hi)
        self._paint_gap_labels(painter, pal, width, lo, hi)

    def _paint_page(self) -> None:
        """The page's right edge, and a hint on the caret's empty line."""
        pal = theme.current()
        painter = QPainter(self.viewport())
        width, height = self.viewport().width(), self.viewport().height()
        if self._gutter.x() > 1:
            painter.setPen(QColor(pal.border))
            painter.drawLine(width - 1, 0, width - 1, height)
        cursor = self.textCursor()
        if (self.hasFocus() and not cursor.block().text() and self.app.document.characters
                and self.pending_speaker()[1] is None and not self.isReadOnly()):
            rect = self.cursorRect(cursor)
            painter.setFont(self.font())
            painter.setPen(QColor(pal.text_muted))
            painter.drawText(QRect(rect.left() + 6, rect.top(), max(0, width - rect.left() - 12), rect.height()),
                             int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                             tr("Type, or @ to pick who speaks"))
        painter.end()

    def _visible_range(self) -> tuple:
        """Document offsets of the viewport's top-left and bottom-right,
        widened by one character each way."""
        viewport = self.viewport()
        top = self.cursorForPosition(QPoint(0, 0)).position()
        bottom = self.cursorForPosition(QPoint(viewport.width(), viewport.height())).position()
        return max(0, top - 1), bottom + 1

    def _text_length(self) -> int:
        return max(0, self.document().characterCount() - 1)

    def _at_line_start(self, offset: int) -> bool:
        # QTextDocument stores a line break as U+2029.
        return offset == 0 or self.document().characterAt(offset - 1) in ("\n", "\u2029")

    def _visible_caret_rect(self, offset: int):
        """The caret rect at document `offset`, or None when it's scrolled
        out of the viewport."""
        cursor = QTextCursor(self.document())
        cursor.setPosition(max(0, min(offset, self._text_length())))
        rect = self.cursorRect(cursor)
        if rect.bottom() < 0 or rect.top() > self.viewport().height():
            return None
        return rect

    def _paint_segment_marks(self, painter: QPainter, pal, lo: int, hi: int) -> None:
        """A bar in the space before a segment that follows a pause cut
        (neutral) or a forced word break (amber)."""
        for offset, level in _between(self._segment_marks, lo, hi):
            rect = self._visible_caret_rect(offset)
            if rect is None:
                continue
            color = QColor(pal.fit_over if level == WORD else pal.segment_mark)
            x = max(0, rect.left() - SEGMENT_MARK_WIDTH_PX - 1)
            painter.fillRect(QRect(x, rect.top(), SEGMENT_MARK_WIDTH_PX, rect.height()), color)

    def _paint_rewrites(self, painter: QPainter, pal, lo: int, hi: int) -> None:
        """A dotted accent line just inside the top of each rewritten
        stretch, one segment per visual line it wraps across. Painted
        rather than a font overline, which sits on the line's top edge
        where a clip rule would cover it."""
        painter.setPen(QPen(QColor(pal.accent), 1.5, Qt.PenStyle.DotLine))
        text_length = self._text_length()
        for start, end in self._rewrite_spans:
            if end < lo:
                continue
            if start > hi:
                break
            if self._visible_caret_rect(start) is None and self._visible_caret_rect(end) is None:
                continue
            line_top, line_left, right = None, None, None
            for offset in range(start, end + 1):
                cursor = QTextCursor(self.document())
                cursor.setPosition(max(0, min(offset, text_length)))
                rect = self.cursorRect(cursor)
                if line_top is not None and rect.top() != line_top:
                    painter.drawLine(line_left, line_top + REWRITE_MARK_INSET_PX, right, line_top + REWRITE_MARK_INSET_PX)
                    line_top = None
                if line_top is None:
                    line_top, line_left = rect.top(), rect.left()
                right = rect.left()
            if line_top is not None and right > line_left:
                painter.drawLine(line_left, line_top + REWRITE_MARK_INSET_PX, right, line_top + REWRITE_MARK_INSET_PX)

    def _paint_gap_labels(self, painter: QPainter, pal, width: int, lo: int, hi: int) -> None:
        """The gap before a clip that starts a line, small and right-aligned
        on that clip's rule."""
        font = QFont(self.font())
        font.setPointSizeF(max(6.0, font.pointSizeF() - 2))
        painter.setFont(font)
        metrics = painter.fontMetrics()
        for offset, label in _between(self._gap_labels, lo, hi):
            if not self._at_line_start(offset):
                continue
            rect = self._visible_caret_rect(offset)
            if rect is None:
                continue
            box = QRect(0, 0, metrics.horizontalAdvance(label) + 8, metrics.height())
            box.moveTopRight(QPoint(width - 4, rect.top() - metrics.height() // 2))
            painter.fillRect(box, QColor(pal.panel))
            painter.setPen(QColor(pal.text_muted))
            painter.drawText(box, int(Qt.AlignmentFlag.AlignCenter), label)

    # -- details tooltips ----------------------------------------------------

    def details_tooltip_at(self, offset: int) -> Optional[str]:
        """Transcript details: what the lexicon speaks the text at `offset`
        as, and which segment it's in."""
        clip = self.app.document.clip_covering(offset)
        if clip is None:
            return None
        lines = []
        for start, end, spoken in self._highlighter.rewrites(clip):
            if start <= offset < end:
                lines.append(tr("Spoken as: {spoken}", spoken=spoken))
                break
        piece = segment_view.piece_at(self._highlighter.pieces(clip), offset)
        if piece is not None and hasattr(self.app, "segment_tooltip"):
            lines.append(self.app.segment_tooltip(clip, piece, clip.id in self._highlighter.dirty_ids()))
        return "\n".join(lines) or None

    def viewportEvent(self, event) -> bool:  # noqa: N802 (Qt override)
        if event.type() == QEvent.Type.ToolTip:
            flags = self._highlighter.details()
            if flags.get("details_segments") or flags.get("details_lexicon"):
                text = self.details_tooltip_at(self.cursorForPosition(event.pos()).position())
                if text:
                    QToolTip.showText(event.globalPos(), text, self.viewport())
                else:
                    QToolTip.hideText()
                return True
        return super().viewportEvent(event)

    # -- playing clip (UI4) --------------------------------------------------

    def _on_playing_changed(self) -> None:
        clip_id = self.app.selection.playing_clip_id
        if clip_id == self._playing_clip_id:
            return
        self._playing_clip_id = clip_id
        selections = []
        if clip_id is not None:
            extent = self.app.document.clip_extent(clip_id)
            clip = self.app.document.get_clip(clip_id)
            if extent is not None and clip is not None:
                character = self.app.document.get_character(clip.character_id)
                color = QColor(character.highlight_color) if character else QColor(theme.current().playing_highlight)
                color.setAlpha(110)
                sel = QTextEdit.ExtraSelection()
                sel.cursor = QTextCursor(self.document())
                sel.cursor.setPosition(extent[0])
                sel.cursor.setPosition(extent[1], QTextCursor.MoveMode.KeepAnchor)
                sel.format.setBackground(color)
                selections.append(sel)
                self._scroll_offset_into_view(extent[0])
        self._playing_clip_selections = selections
        self._playing_word = None
        self._apply_extra_selections()

    def set_playing_word(self, span: Optional[tuple]) -> None:
        """Highlights document offsets `[start, end)` as the word being
        played, or clears it with None."""
        span = tuple(span) if span else None
        if span == self._playing_word:
            return
        self._playing_word = span
        self._apply_extra_selections()

    def playing_word(self) -> Optional[tuple]:
        return self._playing_word

    # -- Find and replace highlights ----------------------------------------

    def set_find_matches(self, spans, current: Optional[int] = None) -> None:
        """Highlights `spans` (sorted `(start, end)` offsets) with the
        `find_match` color and `spans[current]` with `find_current`."""
        self._find_spans = list(spans)
        self._find_current = current if current is not None and 0 <= current < len(self._find_spans) else None
        self._apply_extra_selections()

    def select_span(self, start: int, end: int) -> None:
        """Selects `[start, end)` and scrolls to it. The app follows the clip
        under the selection as it does for a click, but the editor keeps the
        span: `_on_selection_model_changed` would widen it to the whole clip
        when the span is in a clip other than the selected one."""
        text_len = self._text_length()
        start, end = max(0, min(start, text_len)), max(0, min(end, text_len))
        cursor = QTextCursor(self.document())
        cursor.setPosition(start)
        cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        self.setTextCursor(cursor)
        was, self._updating_from_model = self._updating_from_model, True
        try:
            self.setTextCursor(cursor)
        finally:
            self._updating_from_model = was
        self.ensureCursorVisible()

    def clear_find_matches(self) -> None:
        if self._find_spans:
            self.set_find_matches([])

    def find_matches(self) -> list:
        return list(self._find_spans)

    def _on_scrolled_for_find(self, _value: int) -> None:
        if self._find_spans or self._attribution_marks:
            self._apply_extra_selections()

    # -- Attribute Dialogue highlights (plan 26) ------------------------------

    def set_attribution_marks(self, marks) -> None:
        """Tints each `(start, end, color)` with `color`, a hex string, or
        with the theme's warning color when it is None. The attribution
        dialog sets these while it is open and clears them when it closes."""
        self._attribution_marks = sorted(marks, key=lambda mark: (mark[0], mark[1]))
        self._attribution_starts = [mark[0] for mark in self._attribution_marks]
        self._apply_extra_selections()

    def clear_attribution_marks(self) -> None:
        if self._attribution_marks:
            self.set_attribution_marks([])

    def attribution_marks(self) -> list:
        return list(self._attribution_marks)

    def _attribution_selections(self) -> list:
        marks = self._attribution_marks
        if not marks:
            return []
        text_len = self._text_length()
        lo, hi = self._visible_range()
        first = max(0, bisect.bisect_left(self._attribution_starts, lo) - 1)
        warn = QColor(theme.current().meter_warn)
        warn.setAlpha(140)
        selections = []
        for start, end, color in marks[first:]:
            if start > hi:
                break
            if end < lo:
                continue
            start, end = max(0, min(start, text_len)), max(0, min(end, text_len))
            if end <= start:
                continue
            tint = warn
            if color is not None:
                tint = QColor(color)
                tint.setAlpha(90)
            sel = QTextEdit.ExtraSelection()
            sel.cursor = QTextCursor(self.document())
            sel.cursor.setPosition(start)
            sel.cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            sel.format.setBackground(tint)
            selections.append(sel)
        return selections

    def _find_selections(self) -> list:
        """`ExtraSelection`s for the matches in view, and for the current
        one wherever it is, so a long list of matches costs what is on
        screen."""
        spans = self._find_spans
        if not spans:
            return []
        text_len = self._text_length()
        lo, hi = self._visible_range()
        first = bisect.bisect_left(spans, (lo, lo)) - 1
        pal = theme.current()
        shown: list = []
        for i in range(max(0, first), len(spans)):
            start, end = spans[i]
            if start > hi:
                break
            if end >= lo:
                shown.append(i)
        if self._find_current is not None and self._find_current not in shown:
            shown.append(self._find_current)
        selections = []
        for i in shown:
            start, end = (max(0, min(v, text_len)) for v in spans[i])
            if end <= start:
                continue
            sel = QTextEdit.ExtraSelection()
            sel.cursor = QTextCursor(self.document())
            sel.cursor.setPosition(start)
            sel.cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            sel.format.setBackground(QColor(pal.find_current if i == self._find_current else pal.find_match))
            selections.append(sel)
        return selections

    def _apply_extra_selections(self) -> None:
        selections = (self._attribution_selections() + list(self._playing_clip_selections)
                      + self._find_selections())
        if self._playing_word is not None:
            text_len = len(self.toPlainText())
            start, end = (max(0, min(v, text_len)) for v in self._playing_word)
            if end > start:
                color = QColor(theme.current().playing_highlight)
                color.setAlpha(220)
                sel = QTextEdit.ExtraSelection()
                sel.cursor = QTextCursor(self.document())
                sel.cursor.setPosition(start)
                sel.cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
                sel.format.setBackground(color)
                sel.format.setFontUnderline(True)
                selections.append(sel)
        self.setExtraSelections(selections)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 (Qt override)
        # A placeholder line's first click put its subproject in the docks;
        # the double-click enters it (NP6).
        if hasattr(self.app, "enter_recently_selected_subproject") and self.app.enter_recently_selected_subproject():
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        left = event.button() == Qt.MouseButton.LeftButton
        self._press_pos = event.position().toPoint() if left else None
        super().mousePressEvent(event)
        if left and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._press_pos = None  # the press seeks; the release must not again
            self.app.seek_to_offset(self.word_offset_at(event.position().toPoint()))

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().mouseReleaseEvent(event)
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pressed, self._press_pos = self._press_pos, None
        self._sync_bar()
        pos = event.position().toPoint()
        if (pressed is not None and event.modifiers() == Qt.KeyboardModifier.NoModifier
                and not self.textCursor().hasSelection()
                and (pos - pressed).manhattanLength() < QApplication.startDragDistance()):
            self._click_seek(pos)

    def _click_seek(self, pos: QPoint) -> None:
        """Options > Click moves timeline: a plain click puts the playhead on
        the word under the pointer, as Ctrl+click does with the option off.
        A drag, a double click and the keyboard never get here."""
        if self.app.settings.get("transcript_click_seeks", False):
            self.app.seek_to_offset(self.word_offset_at(pos))

    def word_offset_at(self, pos: QPoint) -> int:
        """The offset of the character under viewport `pos`. The caret goes
        to the nearer side of a character, so a click on the right half of a
        word's last letter lands past the word; that counts as the word."""
        cursor = self.cursorForPosition(pos)
        offset = cursor.position()
        if offset > cursor.block().position() and pos.x() < self.cursorRect(cursor).left():
            offset -= 1
        return offset

    def _scroll_offset_into_view(self, offset: int) -> None:
        cursor = QTextCursor(self.document())
        cursor.setPosition(max(0, min(offset, len(self.toPlainText()))))
        rect = self.cursorRect(cursor)
        bar = self.verticalScrollBar()
        viewport_h = self.viewport().height()
        if rect.top() < 0:
            bar.setValue(bar.value() + rect.top() - 8)
        elif rect.bottom() > viewport_h:
            bar.setValue(bar.value() + rect.bottom() - viewport_h + 8)

    # -- Selection sync -------------------------------------------------------

    def _on_cursor_position_changed(self) -> None:
        if self._updating_from_model:
            return
        was, self._pushing_selection = self._pushing_selection, True
        try:
            self._push_selection()
        finally:
            self._pushing_selection = was

    def _push_selection(self) -> None:
        """Points the app's selection at what the caret or the highlight is
        in. The text cursor stays as the user put it."""
        cursor = self.textCursor()
        clip = self.current_clip()
        if clip is not None and cursor.hasSelection():
            # A text range selects every clip it spans (plan 35), the first
            # one primary, as a click there would make it.
            ids = [run.clip_id for run, _s, _e in
                   self.app.document.index().runs_in(cursor.selectionStart(), cursor.selectionEnd())
                   if run.clip_id is not None]
            self.app.selection.select_clips(ids, primary=clip.id)
        elif clip is not None:
            self.app.selection.select_clip(clip.id)
        elif cursor.hasSelection():
            self.app.selection.select_range(cursor.selectionStart(), cursor.selectionEnd())
        else:
            self.app.selection.clear()

    def select_at_caret(self) -> None:
        """Selects what the caret (or the selected text) is in, as moving it
        there would."""
        self._on_cursor_position_changed()

    def _on_selection_model_changed(self) -> None:
        if self._pushing_selection:
            return
        clip_id = self.app.selection.selected_clip_id
        if clip_id is None:
            return
        clip = self.app.document.get_clip(clip_id)
        if clip is None:
            return
        extent = self.app.document.clip_extent(clip_id)
        if extent is None:
            return
        start, end = extent

        cursor = self.textCursor()
        if cursor.selectionStart() == start and cursor.selectionEnd() == end:
            return
        if len(self.app.selection.selected_clip_ids) > 1 and cursor.hasSelection()                 and cursor.selectionStart() < end and start < cursor.selectionEnd():
            return  # a text range that made a several-clip selection: keep it
        if start <= cursor.position() < end and not cursor.hasSelection():
            return  # the caret already sits inside this clip - leave it alone

        self._updating_from_model = True
        try:
            text_len = len(self.toPlainText())
            start = max(0, min(start, text_len))
            end = max(0, min(end, text_len))
            new_cursor = QTextCursor(self.document())
            new_cursor.setPosition(start)
            new_cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            self.setTextCursor(new_cursor)
            self.ensureCursorVisible()
        finally:
            self._updating_from_model = False

    # -- current target for the header combos ---------------------------------

    def current_target_range(self) -> Optional[tuple]:
        """The `[start, end)` a header-combo change applies to: the text
        selection if there is one, else the caret's whole clip, else the
        caret's line. None for an empty document."""
        cursor = self.textCursor()
        if cursor.hasSelection():
            return (cursor.selectionStart(), cursor.selectionEnd())
        clip = self.current_clip()
        if clip is not None:
            return self.app.document.clip_extent(clip.id)
        block = cursor.block()
        start = block.position()
        end = start + len(block.text())
        return (start, end) if end > start else None

    # -- who speaks (PG37): the highlight bar, the menus and `@` ---------------

    def selected_words(self, exact: Optional[bool] = None) -> Optional[tuple]:
        """The highlighted range widened to whole words (`daw/wordspan.py`),
        or as highlighted with `exact` (by default, while Alt is held). None
        without a highlight."""
        cursor = self.textCursor()
        if not cursor.hasSelection():
            return None
        start, end = cursor.selectionStart(), cursor.selectionEnd()
        if exact_letters() if exact is None else exact:
            return start, end
        return whole_words(self.app.document.text, start, end)

    def set_speaker(self, character_id: str, span: Optional[tuple] = None) -> None:
        """Gives `span` to the character: by default the highlighted words,
        else the caret's clip, else its line. On an empty line the character
        waits for the first text typed there. A highlight closes afterwards,
        so the page shows the result."""
        highlighted = self.textCursor().hasSelection()
        if span is None:
            span = self.selected_words() or self.current_target_range()
        if span is None or span[1] <= span[0]:
            if not self.textCursor().block().text():
                self._wait_for_text(character_id)
            return
        self._push_assign_character(span[0], span[1], character_id)
        if highlighted:
            clip = self.app.document.clip_covering(span[0])
            cursor = self.textCursor()
            cursor.setPosition(span[1])
            self.setTextCursor(cursor)
            if clip is not None:
                was, self._pushing_selection = self._pushing_selection, True
                try:
                    self.app.selection.select_clip(clip.id)
                finally:
                    self._pushing_selection = was
        dock = getattr(self.app, "transcript_dock", None)
        if dock is not None:
            dock.sync_header()

    def new_speaker(self, span: Optional[tuple] = None) -> None:
        """Asks for a name and gives the text to the new character."""
        character = self.app.ask_new_character()
        if character is not None:
            self.set_speaker(character.id, span if isinstance(span, tuple) else None)

    def add_character_entries(self, menu: QMenu, character, span: Optional[tuple] = None) -> None:
        """"New character..." and "Edit <name>..." at the end of a picker."""
        new = menu.addAction(tr("New character..."))
        new.setToolTip(tr("Make a character and give it this text."))
        new.triggered.connect(lambda _checked=False: self.new_speaker(span))
        if character is not None:
            edit = menu.addAction(tr("Edit {name}...", name=short_name(character.name).replace("&", "&&")))
            edit.setToolTip(tr("Open this character in the Characters window."))
            edit.triggered.connect(lambda _checked=False: self.app.open_characters_dialog(character.id))

    def _wait_for_text(self, character_id: str) -> None:
        cursor = self.textCursor()
        cursor.clearSelection()
        self._pending = (cursor, character_id)
        self._gutter.update()
        self.viewport().update()

    def pending_speaker(self) -> tuple:
        """`(block number, character)` of a speaker picked for a line with no
        text yet, else `(-1, None)`. Moving to another line drops it."""
        if self._pending is None:
            return -1, None
        cursor, character_id = self._pending
        character = self.app.document.get_character(character_id)
        if character is None or cursor.blockNumber() != self.textCursor().blockNumber():
            self._pending = None
            return -1, None
        return cursor.blockNumber(), character

    def _apply_pending_speaker(self) -> None:
        """The first text on a line whose speaker was picked beforehand."""
        if self._pending is None or self._suppress_contents_change or self.undo_coordinator.replaying:
            return
        number, character = self.pending_speaker()
        if character is None:
            return
        block = self._pending[0].block()
        if not block.text().strip():
            return
        self._pending = None
        self._push_assign_character(block.position(), block.position() + len(block.text()), character.id)

    # The bar over a highlight.

    def _sync_bar(self) -> None:
        """Shows the bar for a finished highlight made here: not during a
        drag, not over a subproject's or a music bed's line, and not for a
        clip picked on the timeline (the editor has no focus then)."""
        cursor = self.textCursor()
        document = self.app.document
        show = (cursor.hasSelection() and self._press_pos is None and self.hasFocus() and not self.isReadOnly()
                and self._mention is None and bool(cursor.selectedText().strip())
                and not document.overlaps_nested(cursor.selectionStart(), cursor.selectionEnd()))
        if not show:
            self.highlight_bar.hide()
            return
        clip = document.clip_covering(cursor.selectionStart())
        self.highlight_bar.show_characters(document.characters, clip.character_id if clip is not None else None)
        self.highlight_bar.show()
        self.highlight_bar.raise_()
        self._place_tools()

    def _place_tools(self, _value: int = 0) -> None:
        """Keeps the bar over the highlight's first line (under its last one
        where there's no room above) and the picker under its `@`."""
        view = self.viewport().geometry()
        if self.highlight_bar.isVisibleTo(self):
            bar = self.highlight_bar
            cursor = self.textCursor()
            first, last = QTextCursor(self.document()), QTextCursor(self.document())
            first.setPosition(cursor.selectionStart())
            last.setPosition(cursor.selectionEnd())
            top, bottom = self.cursorRect(first), self.cursorRect(last)
            y = view.top() + top.top() - bar.height() - 4
            if y < view.top():
                y = view.top() + bottom.bottom() + 6
            y = max(view.top() + 2, min(y, view.bottom() - bar.height() - 2))
            x = view.left() + top.left()
            bar.move(max(2, min(x, self.width() - bar.width() - 16)), y)
        if self._mention is not None and self.speaker_picker.isVisibleTo(self):
            picker, rect = self.speaker_picker, self.cursorRect(self._mention)
            y = view.top() + rect.bottom() + 4
            if y + picker.height() > view.bottom():
                y = view.top() + rect.top() - picker.height() - 4
            picker.move(max(2, min(view.left() + rect.left(), self.width() - picker.width() - 16)), y)

    # `@` and a name.

    def _mention_query(self) -> Optional[str]:
        """What was typed after the `@`, None when it isn't a name any more:
        the caret left it, or the text reads as a sentence."""
        if self._mention is None:
            return None
        at, cursor = self._mention.position(), self.textCursor()
        block = cursor.block()
        inside = cursor.position() - block.position()
        first = at - block.position()
        text = block.text()
        if cursor.hasSelection() or not 0 <= first < inside or text[first:first + 1] != "@":
            return None
        query = text[first + 1:inside]
        if len(query) > MENTION_MAX_CHARS or query[:1].isspace() or "  " in query or any(c in ",;:!?" for c in query):
            return None
        return query

    def _start_mention(self) -> None:
        """An `@` was typed: at the start of a word it asks who speaks. Not
        in a recording's text, whose words keep their own timing."""
        cursor = self.textCursor()
        at = cursor.position() - 1
        block = cursor.block()
        before = block.text()[:max(0, at - block.position())]
        if at < block.position() or (before and not before[-1].isspace()):
            return
        document = self.app.document
        if document.overlaps_nested(at, at + 1) or document.edit_touches_imported(at, 1):
            return
        self._mention = QTextCursor(self.document())
        self._mention.setPosition(at)
        self._mention.setKeepPositionOnInsert(True)
        self._sync_mention()

    def _sync_mention(self) -> None:
        if self._mention is None:
            return
        query = self._mention_query()
        if query is None or not self.speaker_picker.show_matches(self.app.document.characters, query):
            self._end_mention()
            return
        self.highlight_bar.hide()
        self.speaker_picker.show()
        self.speaker_picker.raise_()
        self._place_tools()

    def _end_mention(self) -> None:
        self._mention = None
        self.speaker_picker.hide()

    def _choose_mention(self, choice) -> None:
        """Takes the `@` and the name out of the text and gives the line to
        the character, as one undo step."""
        if self._mention is None or choice is None or self._mention_query() is None:
            self._end_mention()
            return
        start, end = self._mention.position(), self.textCursor().position()
        self._end_mention()
        kind, value = choice
        character_id = value if kind == "character" else self.app.add_character(value).id
        was, self._joined_edit = self._joined_edit, True
        edit = QTextCursor(self.document())
        edit.beginEditBlock()
        try:
            edit.setPosition(start)
            edit.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            edit.removeSelectedText()
        finally:
            edit.endEditBlock()
            self._joined_edit = was
        block = self.document().findBlock(start)
        line = (block.position(), block.position() + len(block.text()))
        if block.text().strip():
            self._push_assign_character(*line, character_id, joined=True)
        else:
            self._wait_for_text(character_id)
        dock = getattr(self.app, "transcript_dock", None)
        if dock is not None:
            dock.sync_header()

    def _mention_key(self, event) -> bool:
        """The picker's keys while it's open."""
        if self._mention is None:
            return False
        key = event.key()
        if key in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            self.speaker_picker.step(1 if key == Qt.Key.Key_Down else -1)
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Tab):
            self._choose_mention(self.speaker_picker.choice())
        elif key == Qt.Key.Key_Escape:
            self._end_mention()
        else:
            return False
        event.accept()
        return True

    def current_clip(self):
        """The clip the highlight starts in, else the caret's. A caret at
        the end of a line is still in its last clip: what is typed there
        joins it."""
        cursor = self.textCursor()
        clip = self.app.document.clip_covering(cursor.selectionStart())
        if clip is None and not cursor.hasSelection() and cursor.positionInBlock() > 0:
            clip = self.app.document.clip_covering(cursor.position() - 1)
        return clip

    # -- Undo/redo coordination + [Speaker:FX]: shorthand recognition -------

    def edit_touches_placeholder(self, start: int, end: int, inserting: bool = False) -> bool:
        """True when an edit over `[start, end)` would change part of a
        placeholder line (a subproject's, phase 4, or a music bed's, phase
        5 P2): cutting into it, or typing strictly inside it. Removing a
        whole placeholder is allowed (the subproject or the bed leaves the
        project)."""
        return self._placeholder_touched(start, end, inserting) is not None

    def _placeholder_touched(self, start: int, end: int, inserting: bool = False):
        """The clip whose placeholder line `edit_touches_placeholder` found,
        or None."""
        document = self.app.document
        for run, r_start, r_end in document._iter_runs_with_offsets():
            if run.kind != "placeholder":
                continue
            if inserting and end == start and r_start < start < r_end:
                return document.get_clip(run.clip_id) or run
            if end > start and r_start < end and r_end > start and not (start <= r_start and r_end <= end):
                return document.get_clip(run.clip_id) or run
        return None

    def _placeholder_status(self, start: int, end: int, inserting: bool = False) -> None:
        clip = self._placeholder_touched(start, end, inserting)
        if getattr(clip, "is_bed", False):
            self.app.set_status(tr("An imported audio file's line is read-only; it shows the file's name."), "warning")
        else:
            self.app.set_status(tr("A subproject's line is read-only; select it to edit the subproject."), "warning")

    def _key_edit_range(self, event):
        """`(start, end, inserting)` the key would edit, or None for a key
        that edits nothing."""
        cursor = self.textCursor()
        if event.matches(QKeySequence.StandardKey.Copy) or event.matches(QKeySequence.StandardKey.SelectAll):
            return None
        start, end = cursor.selectionStart(), cursor.selectionEnd()
        if event.key() == Qt.Key.Key_Backspace:
            return (start, end, False) if end > start else (max(0, start - 1), start, False)
        if event.key() == Qt.Key.Key_Delete:
            return (start, end, False) if end > start else (start, start + 1, False)
        if event.matches(QKeySequence.StandardKey.Cut):
            return (start, end, False)
        if event.text() or event.matches(QKeySequence.StandardKey.Paste):
            return (start, end, end == start)
        return None

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self._mention_key(event):
            return
        if event.key() == Qt.Key.Key_Escape and self.highlight_bar.isVisibleTo(self):
            self.highlight_bar.hide()
            event.accept()
            return
        if event.matches(QKeySequence.StandardKey.Undo):
            self.app.undo()
            event.accept()
            return
        if event.matches(QKeySequence.StandardKey.Redo):
            self.app.redo()
            event.accept()
            return
        edit_range = self._key_edit_range(event)
        if edit_range is not None and self.edit_touches_placeholder(*edit_range):
            self._placeholder_status(*edit_range)
            event.accept()
            return

        pending_line = None
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not self.textCursor().hasSelection():
            block = self.textCursor().block()
            pending_line = (block.position(), block.text())

        # A key that may edit imported recording text runs in an edit block
        # of its own, so Qt gives it a fresh native undo command rather than
        # merging it into the previous keystrokes', and the command it is
        # joined to (`_on_contents_change`) undoes exactly this edit. A
        # paste wraps itself (`insertFromMimeData`).
        wrap = (edit_range is not None and not event.matches(QKeySequence.StandardKey.Paste)
                and self._key_may_edit_imported(event, *edit_range))
        edit_block = QTextCursor(self.document()) if wrap else None
        if edit_block is not None:
            edit_block.beginEditBlock()
        try:
            super().keyPressEvent(event)
        finally:
            if edit_block is not None:
                edit_block.endEditBlock()

        if pending_line is not None:
            self._try_recognize_shorthand_line(*pending_line)
        if event.text() == "@":
            self._start_mention()

    def delete_ranges(self, ranges) -> int:
        """Deletes every `(start, end)` of `ranges` as one edit and returns
        how many it removed (the filler dialog's Remove). Each range goes
        through `_on_contents_change` like a Delete keypress, so recording
        text takes its words and audio with it; the ranges are removed from
        the last to the first so no offset moves under the next. The first
        removal is an edit block of its own and the rest join it
        (`joinPreviousEditBlock`), so Qt keeps one native undo command, and
        `UndoCoordinator.one_step` folds the per-range `TextEditCommand`s
        into the one undo step. A range that touches a subproject's line or a bed's is
        skipped, as typing there is."""
        text_length = len(self.app.document.text)
        spans: list = []
        for start, end in sorted((max(0, int(s)), min(text_length, int(e))) for s, e in ranges):
            if end <= start or self.edit_touches_placeholder(start, end):
                continue
            if spans and start <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(spans[-1][1], end))
            else:
                spans.append((start, end))
        cursor = QTextCursor(self.document())
        with self.undo_coordinator.one_step():
            for number, (start, end) in enumerate(reversed(spans)):
                if number == 0:
                    cursor.beginEditBlock()
                else:
                    cursor.joinPreviousEditBlock()
                try:
                    cursor.setPosition(start)
                    cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
                    cursor.removeSelectedText()
                finally:
                    cursor.endEditBlock()
        return len(spans)

    def replace_ranges(self, edits) -> int:
        """Replaces every `(start, end, new_text)` of `edits` as one edit and
        returns how many it applied (Find and replace's Replace and Replace
        all). It generalises `delete_ranges`: the ranges are handled from the
        last to the first so no offset moves, each text change is its own
        edit block (the first opens one, the rest `joinPreviousEditBlock`) so
        Qt keeps one native undo command while every change reaches
        `_on_contents_change` alone, and `UndoCoordinator.one_step` folds
        the log entries into one undo step.

        A replacement is two changes, the new text inserted at the end of
        the match and the match then deleted. One change over the match
        would consume a clip whose whole text is the match and leave the new
        text untagged; inserted first, the new text takes the clip of the
        text on its left. Every change goes through `TextEditCommand`
        (`_joined_edit`), whose snapshot gives the clips back on undo; the
        native undo alone would bring the deleted text back untagged.
        Inside an imported recording the new text is untagged and the
        recording splits around it, as typing does (grill PG10).

        A range that touches a subproject's line or a bed's is skipped, as
        typing there is, and so is one that already reads as its
        replacement."""
        document = self.app.document
        text = document.text
        blocked = textsearch.placeholder_spans(document)
        blocked_starts = [a for a, _b in blocked]
        spans: list = []
        for start, end, new in sorted((max(0, int(s)), min(len(text), int(e)), str(n)) for s, e, n in edits):
            if end <= start or text[start:end] == new:
                continue
            # The last placeholder starting before `end` is the only one that can reach into the range.
            i = bisect.bisect_left(blocked_starts, end) - 1
            if i >= 0 and blocked[i][1] > start:
                continue
            if spans and start < spans[-1][1]:
                continue
            spans.append((start, end, new))
        if not spans:
            return 0
        steps: list = []
        for start, end, new in reversed(spans):
            if new:
                steps.append((end, end, new))
            steps.append((start, end, ""))
        cursor = QTextCursor(self.document())
        was_joined, self._joined_edit = self._joined_edit, True
        # Every change re-highlights the blocks after it while the document
        # is half way through the batch; one highlight at the end is enough.
        self._batch_edit = True
        self._attach_highlighter(None)
        try:
            with self.undo_coordinator.one_step():
                for number, (start, end, new) in enumerate(steps):
                    if number == 0:
                        cursor.beginEditBlock()
                    else:
                        cursor.joinPreviousEditBlock()
                    try:
                        cursor.setPosition(start)
                        if end > start:
                            cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
                            cursor.removeSelectedText()
                        else:
                            cursor.insertText(new)
                    finally:
                        cursor.endEditBlock()
        finally:
            self._joined_edit = was_joined
            self._batch_edit = False
            self._attach_highlighter(self.document())
            self.rehighlight_all()
        return len(spans)

    def _attach_highlighter(self, document) -> None:
        """Points the highlighter at `document` (None detaches it). Qt clears
        the highlight formats of a document the highlighter leaves and
        reports it as a content change over the whole text, which
        `_on_contents_change` must not take for an edit."""
        was, self._suppress_contents_change = self._suppress_contents_change, True
        try:
            self._highlighter.setDocument(document)
        finally:
            self._suppress_contents_change = was

    def _key_may_edit_imported(self, event, start: int, end: int, inserting: bool) -> bool:
        """True when the key's edit (`_key_edit_range`) may change imported
        recording text. A Backspace or Delete with no selection can take a
        whole word (with Ctrl), so it counts when its line or a neighbour
        holds recording text."""
        document = self.app.document
        if inserting:
            return document.edit_touches_imported(start, 0)
        if event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete) and not self.textCursor().hasSelection():
            qt_doc = self.document()
            first, last = qt_doc.findBlock(start), qt_doc.findBlock(end)
            start = max(0, first.position() - 1)
            end = min(len(document.text), last.position() + last.length())
        return end > start and document.edit_touches_imported(start, end - start)

    def focusOutEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().focusOutEvent(event)
        if event.reason() != Qt.FocusReason.PopupFocusReason:
            self.highlight_bar.hide()
            self._end_mention()
        cursor = self.textCursor()
        if not cursor.hasSelection():
            block = cursor.block()
            self._try_recognize_shorthand_line(block.position(), block.text())

    def focusInEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().focusInEvent(event)
        if event.reason() in (Qt.FocusReason.PopupFocusReason, Qt.FocusReason.OtherFocusReason,
                              Qt.FocusReason.ActiveWindowFocusReason):
            self._sync_bar()

    def _try_recognize_shorthand_line(self, line_start: int, line_text: str) -> None:
        match = _SHORTHAND_LINE_PATTERN.match(line_text)
        if match is None:
            return
        speaker_name, fx_name, options = parse_tag_content(match.group(1))
        character = self.app.document.get_character_by_name(speaker_name)
        if character is None:
            return
        line_end = line_start + len(line_text)
        if line_end <= line_start:
            return
        if self.app.document.clip_covering(line_start) is not None:
            return  # already tagged - don't reassign on every revisit
        # The tag's FX name becomes the clip's FX (grill TE12).
        overrides = {}
        if fx_name:
            if fx_name in list_fx_preset_names(self.app.project_dir):
                overrides["fx_preset"] = fx_name
            else:
                self.app.set_status(tr("No FX named '{fx_name}': the clip uses its character's FX.", fx_name=fx_name),
                                    "warning")
        # `[Name, overlap:0.3]:` puts the clip over the end of the one before it.
        option_overrides, problems = tag_overrides(options)
        overrides.update(option_overrides)
        if problems:
            self.app.set_status(" ".join(problems), "warning")
        overrides = overrides or None
        self._push_assign_character(line_start, line_end, character.id, clip_overrides=overrides)

    # -- Characters menu -----------------------------------------------------

    def contextMenuEvent(self, event) -> None:  # noqa: N802 (Qt override)
        offset = None
        if event.reason() == QContextMenuEvent.Reason.Mouse:
            # The menu is about what was clicked: inside the highlight that
            # is the highlight, anywhere else the caret goes there first.
            offset = self.word_offset_at(event.pos())
            cursor = self.textCursor()
            if not (cursor.hasSelection() and cursor.selectionStart() <= offset < cursor.selectionEnd()):
                self.setTextCursor(self.cursorForPosition(event.pos()))
        self.highlight_bar.hide()
        self._end_mention()
        menu = self._build_context_menu(offset)
        menu.exec(event.globalPos())
        if menu.settings_panel is not None:
            menu.settings_panel.commit()
        menu.deleteLater()
        self._sync_bar()

    def target_clips(self) -> list:
        """The clips under the highlight, else the caret's, without the
        placeholder lines of subprojects and music beds."""
        document, cursor = self.app.document, self.textCursor()
        if cursor.hasSelection():
            ids = dict.fromkeys(run.clip_id for run, _s, _e in document.index().runs_in(
                cursor.selectionStart(), cursor.selectionEnd()) if run.clip_id is not None)
            clips = [document.get_clip(clip_id) for clip_id in ids]
        else:
            clips = [self.current_clip()]
        return [clip for clip in clips if clip is not None and not clip.has_placeholder]

    def _speaker_span(self) -> Optional[tuple]:
        """What the context menu gives to a character: the highlighted words,
        else the caret's line, as far as it is one clip."""
        words = self.selected_words()
        if words is not None:
            return words
        block = self.textCursor().block()
        start, end = block.position(), block.position() + len(block.text())
        clips = self.target_clips()
        extent = self.app.document.clip_extent(clips[0].id) if clips else None
        if extent is not None:
            start, end = max(start, extent[0]), min(end, extent[1])
        return start, end

    def _build_context_menu(self, offset: Optional[int] = None) -> QMenu:
        """Who speaks, the clip's own settings and what to do with it, then
        Qt's edit entries. Split out from `contextMenuEvent` so tests can
        inspect it without ever calling the blocking `.exec()`. `offset` is
        the character right-clicked, the caret's by default."""
        menu = QMenu(self)
        menu.settings_panel = None
        menu.setToolTipsVisible(True)
        self._add_speaker_entries(menu, offset)
        # Qt's menu owns the edit entries, so it lives as long as this one.
        menu.edit_menu = self.createStandardContextMenu()
        menu.destroyed.connect(menu.edit_menu.deleteLater)
        self._own_undo_entries(menu.edit_menu)
        for action in menu.edit_menu.actions():
            if action.objectName() in _EDIT_TIPS:
                action.setToolTip(tr(_EDIT_TIPS[action.objectName()]))
            menu.addAction(action)
        return menu

    def _own_undo_entries(self, menu: QMenu) -> None:
        """Qt's Undo and Redo know only about typing. These go through
        `undo_coordinator`, like Ctrl+Z."""
        coordinator, app = self.undo_coordinator, self.app
        for action in menu.actions():
            run, enabled = {"edit-undo": (app.undo, coordinator.can_undo),
                            "edit-redo": (app.redo, coordinator.can_redo)}.get(action.objectName(), (None, None))
            if run is None:
                continue
            own = QAction(action.icon(), action.text(), menu)
            own.setObjectName(action.objectName())
            own.setEnabled(enabled())
            own.triggered.connect(lambda _checked=False, r=run: r())
            menu.insertAction(action, own)
            menu.removeAction(action)

    def _add_speaker_entries(self, menu: QMenu, offset: Optional[int]) -> None:
        document, cursor = self.app.document, self.textCursor()
        clips = self.target_clips()
        characters = document.characters
        span = self._speaker_span()
        placeholder = span is not None and document.overlaps_nested(*span)
        line = cursor.block().text().strip()

        def add_heading(text):
            entry = QWidgetAction(menu)
            entry.setDefaultWidget(heading(text))
            entry.setToolTip(text)
            entry.setEnabled(False)
            menu.addAction(entry)

        if not placeholder and (line or cursor.hasSelection()):
            add_heading(tr("Who says the highlighted text") if cursor.hasSelection() else tr("Who says this line"))
            current = clips[0].character_id if clips and len({c.character_id for c in clips}) == 1 else None
            add_character_actions(menu, characters, current, lambda cid: self.set_speaker(cid, span), MENU_CHARACTERS)
            self.add_character_entries(menu, document.get_character(current), span)
            menu.addSeparator()
        if clips:
            add_heading(tr("Settings for this clip") if len(clips) == 1
                        else tr("Settings for {count} clips", count=len(clips)))
            menu.settings_panel = ClipSettingsPanel(self.app.transcript_dock, clips, menu)
            entry = QWidgetAction(menu)
            entry.setDefaultWidget(menu.settings_panel)
            entry.setToolTip(tr("The clip's own speed, pitch, volume and FX."))
            menu.addAction(entry)
            menu.addSeparator()
            self._add_clip_actions(menu, clips, cursor.selectionStart() if offset is None else offset)
            menu.addSeparator()

        explain = menu.addAction(tr("How will this be read?"))
        explain.setToolTip(tr("Show the selected text in the Lexicon tab, as your rules and the engine read it."))
        explain.setEnabled(cursor.hasSelection() and getattr(self.app, "lexicon_dock", None) is not None)
        explain.triggered.connect(self._explain_selection)

        # Plan 33: a selection inside a recording can become its speaker's clone.
        clone = menu.addAction(tr(clone_from_recording.MENU_TEXT))
        clone.setToolTip(tr("Make a Reference from the selected part of a recording, so an engine can speak in that "
                            "voice."))
        clone.setEnabled(cursor.hasSelection() and clone_from_recording.clone_span(
            document, cursor.selectionStart(), cursor.selectionEnd()) is not None)
        clone.triggered.connect(self._clone_from_selection)
        menu.addSeparator()

    def _add_clip_actions(self, menu: QMenu, clips: list, offset: int) -> None:
        seek = menu.addAction(tr("Move timeline here"))
        seek.setToolTip(tr("Put the playhead on this word."))
        seek.triggered.connect(lambda _checked=False: self.app.seek_to_offset(offset))
        play = menu.addAction(tr("Play from here"))
        play.setToolTip(tr("Play the timeline from this word."))
        play.triggered.connect(lambda _checked=False: self._play_from(offset))
        spoken = [clip for clip in clips if not imported.is_recording_clip(clip)]
        if not spoken:
            return
        stale = self.app.document.dirty_ids()
        generate = menu.addAction(tr("Generate") if len(spoken) > 1 or spoken[0].id in stale else tr("Regenerate"))
        generate.setToolTip(tr("Generate the highlighted clips that need new audio.") if len(spoken) > 1
                            else tr("Generate this clip's audio."))
        reason = self.app.cannot_generate(spoken[0]) if len(spoken) == 1 else None
        if reason:
            generate.setEnabled(False)
            generate.setToolTip(tr("{reason}: this clip can't be generated here.", reason=reason))
        elif len(spoken) == 1:
            generate.triggered.connect(lambda _checked=False: self.app.generate_clip(spoken[0].id))
        else:
            generate.triggered.connect(lambda _checked=False: self.app.generate_selection())

    def _play_from(self, offset: int) -> None:
        if self.app.seek_to_offset(offset):
            self.app.transport.play()

    def _clone_from_selection(self) -> None:
        cursor = self.textCursor()
        if cursor.hasSelection():
            clone_from_recording.clone_from_selection(self.app, cursor.selectionStart(), cursor.selectionEnd())

    def _explain_selection(self) -> None:
        """Puts the selected text in the Lexicon tab's Test field."""
        text = self.textCursor().selectedText()
        if text.strip() and self.app.lexicon_dock is not None:
            self.app.lexicon_dock.show_text(text)

    # -- Copy/paste split-vs-inherit semantics ------------------------------

    def createMimeDataFromSelection(self) -> QMimeData:  # noqa: N802 (Qt override)
        # A plain QMimeData, not the QTextEditMimeData super() returns: that
        # private subclass reports a fixed formats() list while it still
        # holds its fragment, so a custom setData() is invisible to
        # hasFormat() for an in-process paste or drag. Copying the text and
        # HTML over keeps ordinary paste targets working.
        source = super().createMimeDataFromSelection()
        mime = QMimeData()
        mime.setText(source.text())
        if source.hasHtml():
            mime.setHtml(source.html())
        cursor = self.textCursor()
        if cursor.hasSelection():
            # Imported recording words carry their timing (phase 5 P3).
            payload = imported.words_payload(self.app.document, cursor.selectionStart(), cursor.selectionEnd())
            if payload["words"]:
                mime.setData(imported.WORDS_MIME_TYPE, json.dumps(payload).encode("utf-8"))
        if not self.app.settings.get("character_fx_copy", True):
            return mime
        if cursor.hasSelection():
            source_clip = self.app.document.clip_covering(cursor.selectionStart())
            if source_clip is not None and source_clip.character_id:
                mime.setData(self.CHARACTER_ID_MIME_TYPE, source_clip.character_id.encode("utf-8"))
        return mime

    def _extract_source_character_id(self, source: QMimeData) -> Optional[str]:
        if not source.hasFormat(self.CHARACTER_ID_MIME_TYPE):
            return None
        raw = bytes(source.data(self.CHARACTER_ID_MIME_TYPE)).decode("utf-8")
        return raw or None

    @staticmethod
    def words_from_mime(source: QMimeData) -> Optional[dict]:
        """The `imported.WORDS_MIME_TYPE` payload of a paste or drop as
        `{"words": list, "sources": dict}`, or None when there is none, it
        doesn't parse or no word has the right shape. Clipboard data is
        untrusted: malformed words and source entries that aren't dicts
        are left out here, and `apply_words` checks each word's values."""
        if not source.hasFormat(imported.WORDS_MIME_TYPE):
            return None
        raw = bytes(source.data(imported.WORDS_MIME_TYPE))
        if not raw or len(raw) > MAX_WORDS_PAYLOAD_BYTES:
            return None
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None
        if not isinstance(data, dict) or not isinstance(data.get("words"), list):
            return None
        words = [list(w) for w in data["words"] if _is_word_entry(w)]
        if not words:
            return None
        sources = data.get("sources")
        sources = {str(k): v for k, v in sources.items() if isinstance(v, dict)} if isinstance(sources, dict) else {}
        return {"words": words, "sources": sources}

    def insertFromMimeData(self, source: QMimeData) -> None:  # noqa: N802 (Qt override)
        source_character_id = self._extract_source_character_id(source)
        cursor = self.textCursor()
        insert_position = cursor.selectionStart() if cursor.hasSelection() else cursor.position()
        if self.edit_touches_placeholder(cursor.selectionStart(), cursor.selectionEnd(),
                                         inserting=not cursor.hasSelection()):
            self._placeholder_status(cursor.selectionStart(), cursor.selectionEnd(),
                                     inserting=not cursor.hasSelection())
            return
        payload = self.words_from_mime(source)

        # One edit block: one native undo command and one contents change
        # for the whole paste, never merged into what was typed before.
        self._paste_chars_accumulator = 0
        joined_before, self._joined_edit = self._joined_edit, self._joined_edit or payload is not None
        edit_block = QTextCursor(self.document())
        edit_block.beginEditBlock()
        try:
            super().insertFromMimeData(source)
        finally:
            edit_block.endEditBlock()
            chars_added = self._paste_chars_accumulator
            self._paste_chars_accumulator = None
            self._joined_edit = joined_before

        if payload is not None and chars_added:
            if chars_added == len(source.text()):
                self._apply_pasted_words(insert_position, chars_added, payload, source_character_id)
            else:
                self.app.set_status(tr("Pasted without timing: the text changed on the way in."), "warning")
            return

        splits_enabled = self.app.settings.get("character_fx_paste_splits", True)
        if source_character_id and splits_enabled and chars_added:
            self._push_assign_character(insert_position, insert_position + chars_added, source_character_id)

    def _apply_pasted_words(self, position: int, length: int, payload: dict, character_id) -> None:
        """Tags a paste of timed text as imported recording text
        (`ApplyWordsCommand`, joined to the paste's undo step). A source this
        project lacks is imported from the path the payload names when that
        file is still there (`_import_pasted_source`); words whose source
        can't be found lose their timing, which the status bar says. The
        new clip takes the copied text's character when this project has
        it."""
        document = self.app.document
        known = {name for name in document.sources if document.source_path(name)}
        added = {}
        for name, entry in payload["sources"].items():
            if name not in known:
                local = self._import_pasted_source(str(name), entry)
                if local is not None:
                    added[str(name)] = local
        words = payload["words"]
        usable = [w for w in words if _is_word_entry(w) and (w[2] in known or w[2] in added)]
        if not usable:
            self.app.set_status(tr("Pasted without timing: the recording it came from isn't in this project."),
                                "warning")
            return
        if document.get_character(character_id) is None:
            character_id = None
        self.undo_coordinator.push_joined(ApplyWordsCommand(position, length, usable, added, character_id))
        if len(usable) < len(words):
            self.app.set_status(tr("Some pasted words lost their timing: their recording isn't in this project."),
                                "warning")
        self.rehighlight()
        self.app.schedule_save()
        self.app.refresh_timeline()

    def _import_pasted_source(self, name: str, entry) -> Optional[dict]:
        """A pasted word's source (another project's recording) copied into
        this project (`project.import_audio_file`): its `Document.sources`
        entry, or None when the path is gone, isn't a file under the
        projects root, or its content isn't `name`."""
        path = entry.get("path") if isinstance(entry, dict) else None
        project_dir = self.app.project_dir
        if not isinstance(path, str) or not path or not project_dir:
            return None
        real = os.path.realpath(os.path.abspath(path))
        root = os.path.realpath(project_io.projects_root())
        if not real.startswith(root + os.sep) or not os.path.isfile(real):
            return None
        if os.path.splitext(os.path.basename(real))[0] != name:
            return None
        try:
            stored = project_io.import_audio_file(real, project_dir)
        except (OSError, project_io.ProjectError):
            return None
        source, local = imported.source_entry(stored)
        return local if source == name else None

    # -- Drag and drop -------------------------------------------------------

    def _is_own_drag(self, event) -> bool:
        return event.source() in (self, self.viewport())

    def dropEvent(self, event) -> None:  # noqa: N802 (Qt override)
        """A drag inside the editor, or a drop of timed text, goes through
        the same path as cut and paste: the dragged text is removed first
        (its own undo step), then inserted with `insertFromMimeData`, so
        imported words keep their timing. Qt's own drop does both in one
        edit, which reads to the document as the whole stretch between
        the two places being retyped. Other drops are Qt's."""
        self._press_pos = None  # a drag of text ends here, without a mouse release
        mime = event.mimeData()
        own = self._is_own_drag(event)
        if mime is None or not mime.hasText() or not (own or mime.hasFormat(imported.WORDS_MIME_TYPE)):
            super().dropEvent(event)
            return
        position = self.cursorForPosition(event.position().toPoint()).position()
        cursor = self.textCursor()
        start, end = cursor.selectionStart(), cursor.selectionEnd()
        moving = own and event.dropAction() == Qt.DropAction.MoveAction and end > start
        # Clears Qt's drop caret.
        super().dragLeaveEvent(QDragLeaveEvent())
        if moving and start <= position <= end:
            event.setDropAction(Qt.DropAction.IgnoreAction)
            event.accept()
            return
        if moving:
            if self.edit_touches_placeholder(start, end):
                self._placeholder_status(start, end)
                event.ignore()
                return
            removal = QTextCursor(self.document())
            removal.setPosition(start)
            removal.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            removal.removeSelectedText()
            if position >= end:
                position -= end - start
        target = QTextCursor(self.document())
        target.setPosition(max(0, min(position, len(self.toPlainText()))))
        self.setTextCursor(target)
        self.insertFromMimeData(mime)
        # The source must not delete the dragged text again.
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
