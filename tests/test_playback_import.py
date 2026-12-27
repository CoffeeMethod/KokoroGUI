"""playback.py imports on a machine where sounddevice can't: the PortAudio
library is missing (OSError), or it is there and can't start (PortAudioError,
which is not an OSError). Ubuntu 26.04's PortAudio does the second when no
PulseAudio server runs, and that stopped the whole app and test suite."""
import importlib.util
import os
import sys

import pytest

PLAYBACK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "playback.py")


class PortAudioError(Exception):
    pass


class Broken:
    """An import finder whose `sounddevice` fails with `error`."""

    def __init__(self, error):
        self.error = error

    def find_spec(self, name, path=None, target=None):
        if name == "sounddevice":
            raise self.error
        return None


@pytest.mark.parametrize("error", [OSError("PortAudio library not found"),
                                   PortAudioError("Error initializing PortAudio: Can't connect to server")])
def test_playback_imports_without_audio(monkeypatch, error):
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Broken(error), *sys.meta_path])
    spec = importlib.util.spec_from_file_location("playback_without_audio", PLAYBACK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.AVAILABLE is False and module.sd is None
    module.play("no such file.wav")
    module.stop()
