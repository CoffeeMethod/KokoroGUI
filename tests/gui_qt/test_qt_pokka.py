"""Pokka in the window: the one engine with built-in voices and References, and no GUI code of its own."""
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from kokoro_gui.engines import pokka


@pytest.fixture
def pokka_app(qt_app, monkeypatch):
    monkeypatch.setattr(pokka, "_load_pokka", lambda device: SimpleNamespace())
    assert qt_app.set_character_engine(qt_app.document.characters[0], "pokka")
    return qt_app


def test_a_character_gets_a_built_in_voice_and_jit(pokka_app):
    assert pokka_app.document.characters[0].preset_data["voice"] == "en-us-f"
    assert pokka_app.jit_action.isEnabled()


def test_a_saved_reference_can_be_picked_beside_the_built_in_voices(pokka_app, tmp_path):
    wav = tmp_path / "reference.wav"
    sf.write(str(wav), np.full(3 * 16000, 0.1), 16000)
    dock = pokka_app.voice_clone_dock
    assert pokka_app.voices_engine_id == "pokka" and dock is not None
    dock.wav_path_edit.setText(str(wav))
    dock.name_edit.setText("Narrator")
    dock._on_save_clicked()

    pokka_app.selection.select_character(pokka_app.document.characters[0].id)
    pokka_app.settings_dock.refresh_voice_choices()
    combo = pokka_app.settings_dock.schema_form.widget_for("voice")
    listed = [combo.itemText(i) for i in range(combo.count())]
    assert "en-gb-m" in listed and "Narrator" in listed and "fr" not in listed
