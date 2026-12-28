"""The requirements files and the locks scripts/update_deps.py writes agree, so an
install never picks a version by itself."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("update_deps", ROOT / "scripts" / "update_deps.py")
update_deps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(update_deps)

FILES = [*((name, update_deps.LOCK) for name in update_deps.MAIN),
         *((name, update_deps.LUXTTS_LOCK) for name in update_deps.LUXTTS)]


@pytest.mark.parametrize("name, lock", FILES)
def test_every_package_is_pinned_to_the_locks_version(name, lock):
    lines = update_deps.read(name)
    assert f"-c {lock}" in lines
    locked = update_deps.pins(update_deps.read(lock))
    named = update_deps.packages([name])
    wanted = update_deps.pins(lines)
    assert named
    for package in named:
        assert wanted.get(package), f"{package} has no version in {name}"
        if package not in update_deps.UNDATED:
            assert wanted[package] == locked[package], package


@pytest.mark.parametrize("lock", [update_deps.LOCK, update_deps.LUXTTS_LOCK])
def test_a_lock_holds_nothing_but_exact_versions(lock):
    lines = [line for line in update_deps.read(lock) if line and not line.startswith("#")]
    if lock == update_deps.LOCK:  # the one range, checked below
        lines = [line for line in lines if not line.startswith("setuptools>=")]
    assert sum(len(found) for found in update_deps.pins(lines).values()) == len(lines)


def test_the_lock_keeps_av_below_19():
    """av 19 dropped `av.open`'s `metadata_errors`, and faster-whisper 1.2.1 still passes it."""
    assert update_deps.LIMITS["av"] == "<19"
    versions = update_deps.pins(update_deps.read(update_deps.LOCK))["av"]
    assert versions and all(int(version[2:].split(".")[0]) < 19 for version in versions)


def test_whisper_can_open_a_file_with_the_installed_av(tmp_path):
    """The call that broke, on whatever versions this environment has."""
    import numpy as np
    import soundfile as sf

    audio = pytest.importorskip("faster_whisper.audio")
    sf.write(tmp_path / "a.wav", np.zeros(1600), 16000)
    assert len(audio.decode_audio(str(tmp_path / "a.wav"))) == 1600


def test_the_two_locks_agree_except_where_luxtts_cannot():
    # Versions only: the markers depend on what else each lock holds.
    main, luxtts = ({name: {version.split(";")[0].strip() for version in found}
                     for name, found in update_deps.pins(update_deps.read(lock)).items()}
                    for lock in (update_deps.LOCK, update_deps.LUXTTS_LOCK))
    different = {name for name in main.keys() & luxtts.keys() if main[name] != luxtts[name]}
    assert different <= set(update_deps.LUXTTS_LIMITS)


def test_the_apps_lock_accepts_the_setuptools_luxtts_needs():
    """run.bat installs requirements.txt at every launch, and must not undo LuxTTS's."""
    line, = (line for line in update_deps.read(update_deps.LOCK) if line.startswith("setuptools"))
    luxtts, = update_deps.pins(update_deps.read(update_deps.LUXTTS_LOCK))["setuptools"]
    assert line.startswith(f"setuptools>={luxtts[2:]},<=")


def test_rewrite_replaces_a_version_and_keeps_the_comments(tmp_path, monkeypatch):
    monkeypatch.setattr(update_deps, "ROOT", str(tmp_path))
    (tmp_path / "r.txt").write_text(
        "# Why.\n-c lock.txt\nNum_Py==1.0\nextra[a]==1 ; python_version < '3'\nx @ git+https://example.com/x@abc\n")
    update_deps.rewrite(["r.txt"], {"num-py": ["==2.0 ; a", "==3.0 ; b"], "extra": ["==2"]})
    assert (tmp_path / "r.txt").read_text().splitlines() == [
        "# Why.", "-c lock.txt", "Num_Py==2.0 ; a", "Num_Py==3.0 ; b", "extra[a]==2", "x @ git+https://example.com/x@abc"]
