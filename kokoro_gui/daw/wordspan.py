"""Whole words for a hand-made text selection. A drag that stops partway
through a word would leave the rest of the word with its old character, as a
clip of a letter or two. `whole_words` widens such a selection to the words it
touches, with the punctuation that closes them.

Qt-free. Text without spaces between words (Chinese, Japanese, Thai and the
like) has no word to widen to here, so a selection inside it stays as made.
"""
from __future__ import annotations

import unicodedata

# Marks that belong to the word before them: "there?" is taken whole.
CLOSING = ".,;:!?…"
_INSIDE_WORD = "'\u2019"
# First and last code point of the scripts written without spaces.
_UNSPACED = ((0x0E00, 0x0EFF), (0x1000, 0x109F), (0x1780, 0x17FF), (0x3040, 0x30FF), (0x3400, 0x4DBF),
             (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x3FFFF))


def _is_word_char(char: str) -> bool:
    if char in _INSIDE_WORD:
        return True
    if unicodedata.category(char)[0] not in "LMN":
        return False
    code = ord(char)
    return not any(first <= code <= last for first, last in _UNSPACED)


def _inside_word(text: str, at: int) -> bool:
    """Whether offset `at` splits a word."""
    return 0 < at < len(text) and _is_word_char(text[at - 1]) and _is_word_char(text[at])


def whole_words(text: str, start: int, end: int) -> tuple:
    """`[start, end)` of `text` without the white space at either end, widened
    to whole words. `(start, start)` when it holds only white space."""
    start, end = max(0, start), min(len(text), end)
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end <= start:
        return start, start
    while _inside_word(text, start):
        start -= 1
    while _inside_word(text, end):
        end += 1
    if _is_word_char(text[end - 1]):
        while end < len(text) and text[end] in CLOSING:
            end += 1
    return start, end
