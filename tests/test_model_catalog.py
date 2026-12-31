"""`engines/catalog.py`: the one place a shipped model is added."""
import importlib

import pytest

from kokoro_gui.engines import BUILTIN_ENGINES, catalog, registry

MODELS = pytest.mark.parametrize("info", catalog.BUILTIN_MODELS, ids=lambda info: info.id)


def test_ids_are_unique_and_every_entry_is_loaded():
    ids = [info.id for info in catalog.BUILTIN_MODELS]
    assert len(set(ids)) == len(ids)
    assert [engine_id for engine_id, _name, _module in BUILTIN_ENGINES] == ids
    assert set(ids) <= set(registry.list_all_engines())


@MODELS
def test_an_entry_says_what_the_window_shows(info):
    assert info.name and info.label and info.summary
    assert info.homepage == "" or info.homepage.startswith("https://")
    assert importlib.util.find_spec(info.module) is not None
    assert registry.get_model_info(info.id) is info


@MODELS
def test_an_entry_agrees_with_its_adapter(info):
    if not registry.is_registered(info.id):
        pytest.skip(f"{info.id} isn't installed here")
    factory = registry.get_factory(info.id)
    assert factory.display_name == info.name
    assert info.clones == factory.capabilities.supports_voice_cloning
    if info.builtin_voices:
        assert factory.voice_kind != "reference"


def test_a_plugin_gets_an_entry_made_from_its_adapter(toneclone_plugin):
    info = registry.get_model_info("toneclone")
    assert (info.name, info.clones, info.builtin_voices) == ("ToneClone (test)", True, False)


def test_a_plugin_may_bring_its_own(toneclone_plugin, monkeypatch):
    mine = catalog.ModelInfo(id="toneclone", name="ToneClone (test)", summary="Beeps.", clones=True)
    monkeypatch.setattr(registry.get_factory("toneclone"), "model_info", mine, raising=False)
    assert registry.get_model_info("toneclone") is mine


def test_an_unknown_id_still_has_a_name():
    info = registry.get_model_info("ghost")
    assert (info.label, info.clones, info.builtin_voices) == ("ghost", False, False)
