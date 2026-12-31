"""Widening a hand-made selection to whole words (`daw/wordspan.py`)."""
import pytest

from kokoro_gui.daw.wordspan import whole_words


def _taken(text, picked):
    start = text.index(picked)
    a, b = whole_words(text, start, start + len(picked))
    return text[a:b]


@pytest.mark.parametrize("text, picked, taken", [
    ("Too late, said Marta, and left.", "id Mar", "said Marta,"),
    ("Marta, are you there?", "ther", "there?"),
    ("Don't touch it.", "n't tou", "Don't touch"),
    ("one two three", " two ", "two"),          # white space at the ends is left out
    ("Wait... what", "Wai", "Wait..."),
    ("a line\nand another", "ine\nan", "line\nand"),
    ("\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e", "\u092e\u0938", "\u0928\u092e\u0938\u094d\u0924\u0947"),  # Hindi vowel signs
])
def test_a_selection_grows_to_the_words_it_touches(text, picked, taken):
    assert _taken(text, picked) == taken


def test_text_without_spaces_stays_as_selected():
    assert _taken("これはプレビューです。", "はプレ") == "はプレ"


def test_whole_words_stay_as_they_are_and_blank_is_empty():
    assert whole_words("hello world", 0, 5) == (0, 5)
    assert whole_words("a   b", 1, 4) == (4, 4)
    assert whole_words("abc", 0, 99) == (0, 3)
