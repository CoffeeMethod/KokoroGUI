"""Moves every dependency to its newest version that is at least 30 days old.

    python scripts/update_deps.py [--days 30]

A hijacked release is usually found and pulled within days, so waiting keeps it out. The wait covers what the
packages install in turn: `requirements-lock.txt` pins all of it, the requirements files name it with `-c`, and so
a plain `pip install -r requirements.txt` never picks a version by itself. Needs `uv` on PATH. LuxTTS has a lock of
its own, because it needs an older setuptools.

It rewrites the versions in the requirements files and both locks and nothing else. Packages from a git commit or
from `--find-links` have no upload date, so they stay as they are: check those by hand. Then run the tests, and the
real engines (`pytest -m integration tests/integration -s`).
"""
from __future__ import annotations

import argparse
import datetime
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = ("requirements.txt", "requirements-test.txt", "requirements-mcp.txt")
LUXTTS = ("requirements-luxtts.txt",)
LOCK, LUXTTS_LOCK = "requirements-lock.txt", "requirements-luxtts-lock.txt"

# Versions that don't work, each with the reason beside the package in its requirements file. av has none of its
# own: faster-whisper installs it, so the reason is there.
LIMITS = {"torch": "<2.16", "mcp": "<3", "vosk": "<0.3.45", "av": "<19"}
LUXTTS_LIMITS = {"setuptools": "<81"}
# From --find-links, which has no dates.
UNDATED = ("piper-phonemize",)

_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)(\[[^\]]+\])?\s*(==[^;\s]+)?\s*(;.*)?$")


def normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def read(name: str) -> list:
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return f.read().splitlines()


def write(name: str, lines: list) -> None:
    with open(os.path.join(ROOT, name), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def packages(files) -> dict:
    """`{normalized name: name[extras]}` of the lines that name a package, git ones left out."""
    found = {}
    for file in files:
        for line in read(file):
            match = _PIN.match(line)
            if match:
                found[normal(match[1])] = match[1] + (match[2] or "")
    return found


def pins(lines) -> dict:
    """`{normalized name: ["==1.2", '==1.3 ; python_full_version >= "3.12"']}` from a lock or a requirements file."""
    found: dict = {}
    for line in lines:
        match = re.match(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)(?:\[[^\]]+\])?(==[^#]+)", line)
        if match:
            found.setdefault(normal(match[1]), []).append(match[2].strip())
    return found


def resolve(names: dict, limits: dict, cutoff: str, lock: str, constraints=()) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        source, limit_file, output = (os.path.join(folder, n) for n in ("in.txt", "limits.txt", "out.txt"))
        with open(source, "w", encoding="utf-8") as f:
            f.write("\n".join(name for key, name in names.items() if key not in UNDATED) + "\n")
        with open(limit_file, "w", encoding="utf-8") as f:
            f.write("\n".join([*(name + limit for name, limit in limits.items()), *constraints]) + "\n")
        subprocess.run(
            ["uv", "pip", "compile", source, "-c", limit_file, "-o", output, "--universal", "--python-version", "3.11",
             "--exclude-newer", f"{cutoff}T00:00:00Z", "--no-header", "--annotation-style", "line", "--quiet"],
            check=True)
        with open(output, encoding="utf-8") as f:
            lines = f.read().splitlines()
    lines = [line.replace(folder, "").rstrip() for line in lines]
    lines = [re.sub(r"\s*# via.*$", "", line) for line in lines]
    write(lock, [f"# Written by scripts/update_deps.py: the newest versions published before {cutoff}.",
                 "# Don't edit it by hand.", *lines])
    return pins(lines)


def rewrite(files, versions: dict) -> None:
    for file in files:
        out, done = [], set()
        for line in read(file):
            match = _PIN.match(line)
            key = normal(match[1]) if match else None
            if key is None or key not in versions:
                out.append(line)
            elif key not in done:  # one line per Python version, in place of whatever was there
                done.add(key)
                out += [match[1] + (match[2] or "") + version for version in versions[key]]
        write(file, out)


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=30, help="how old a version has to be (default 30)")
    args = parser.parse_args(argv)
    today = datetime.datetime.now(datetime.timezone.utc).date()
    cutoff = (today - datetime.timedelta(days=args.days)).isoformat()

    versions = resolve(packages(MAIN), LIMITS, cutoff, LOCK)
    rewrite(MAIN, versions)
    shared = [f"{name}{version}" for name, found in versions.items() if name not in LUXTTS_LIMITS for version in found]
    luxtts = resolve(packages(LUXTTS), LUXTTS_LIMITS, cutoff, LUXTTS_LOCK, shared)
    rewrite(LUXTTS, luxtts)
    # run.bat installs requirements.txt at every launch. The app's lock lets LuxTTS's older version stay, and
    # still picks the newer one where there is none.
    write(LOCK, [f"{name}>={luxtts[name][0][2:]},<={versions[name][0][2:]}" if name in LUXTTS_LIMITS else line
                 for line in read(LOCK) for name in [normal(line.partition("==")[0])]])
    print(f"Newest versions from before {cutoff}. Review the diff, reinstall and run the tests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
