"""One small file per detached player, so `stop` reaches it from the moment
`--detach` returns.

`--detach` makes `audio_output/headless/player-<id>.ticket` before it starts
the child and passes the path in `TICKET_ENV`. The child locks the file first
thing (`__main__.py`, before the slow imports) and holds it until it ends, so
the OS says whether a ticket's player is alive and no process id is stored.

A stop is one player's own file, `player-<id>.stop`, so it can't reach a later
one. A ticket no child has locked yet is deleted instead, and a child whose
ticket is gone ends before it does anything.

The ticket's first byte is what its player does: nothing yet (empty), alive
(`WAITING`) or making sound (`SOUNDING`). The player writes `SOUNDING` and then
looks for the stop file. Whoever stops it writes the stop file and then reads
the byte. So either the player sees the stop and stays silent, or the stop sees
the sound and waits for it to end.

This module is imported before anything else, so it imports the standard
library only.
"""
from __future__ import annotations

import os
import re
import secrets
import sys
import time
from typing import Optional

TICKET_ENV = "KOKOROGUI_PLAYER_TICKET"
WAITING, SOUNDING = b"w", b"p"
POLL_S = 0.02
# A child that hasn't locked its ticket by now never started.
UNCLAIMED_S = 60.0
# How long to try again when Windows refuses a file someone is just closing.
BUSY_S = 1.0
# The locked byte. Windows doesn't let others read a locked one, and the state is at 0.
_LOCK_AT = 1 << 30
_NAME = re.compile(r"player-[0-9a-f]{16}\.(ticket|stop)")

# The ticket `claim_from_env` locked for this process.
mine: Optional["Ticket"] = None


def _lock(handle) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(_LOCK_AT)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _remove(path: str) -> bool:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:
        return False
    return True


def _stop_path(path: str) -> str:
    return path.removesuffix(".ticket") + ".stop"


class Ticket:
    """One player's file. `claim` and `release` are for the process that plays."""

    def __init__(self, path: str):
        self.path = path
        self._handle = None

    @classmethod
    def create(cls, root: str) -> "Ticket":
        os.makedirs(root, exist_ok=True)
        path = os.path.join(root, f"player-{secrets.token_hex(8)}.ticket")
        with open(path, "xb"):
            pass
        return cls(path)

    def claim(self) -> bool:
        """Locks the file. False when it is gone: stopped before it started."""
        deadline = time.monotonic() + BUSY_S
        while True:
            try:
                handle = open(self.path, "r+b", buffering=0)
            except FileNotFoundError:
                return False
            except OSError:  # Windows, while someone deletes it
                handle = None
            if handle is not None:
                if _lock(handle):
                    if not os.path.exists(self.path):  # deleted between the open and the lock
                        handle.close()
                        return False
                    self._handle = handle
                    self._write(WAITING)
                    return True
                handle.close()
            if time.monotonic() > deadline:
                return False
            time.sleep(POLL_S)  # someone looks at it

    def _write(self, state: bytes) -> None:
        self._handle.seek(0)
        self._handle.write(state)

    def stop_requested(self) -> bool:
        return os.path.exists(_stop_path(self.path))

    def begin_sound(self) -> bool:
        """Right before each sound. False when it was asked to stop."""
        if self._handle is not None:
            self._write(SOUNDING)
        if self.stop_requested():
            self.end_sound()
            return False
        return True

    def end_sound(self) -> None:
        if self._handle is not None:
            self._write(WAITING)

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            if sys.platform != "win32":  # Windows deletes no open file
                _remove(self.path)
            handle.close()
        _remove(self.path)
        _remove(_stop_path(self.path))


def claim_from_env() -> Optional[bool]:
    """Locks the ticket a parent passed on, as `mine`. None without one, False
    when it is gone."""
    global mine
    path = os.environ.pop(TICKET_ENV, None)
    if not path:
        return None
    ticket = Ticket(path)
    if not ticket.claim():
        return False
    mine = ticket
    return True


# -- from outside ------------------------------------------------------------------


def _files(root: str, kind: str) -> list:
    try:
        names = os.listdir(root)
    except OSError:
        return []
    return [os.path.join(root, n) for n in names if n.endswith(kind) and _NAME.fullmatch(n)]


def _look(path: str, delete_unclaimed: bool) -> str:
    """"alive", "unclaimed" (its child is starting) or "gone". A dead player's
    file is deleted, and so is an unclaimed one with `delete_unclaimed`."""
    deadline = time.monotonic() + BUSY_S
    while True:
        try:
            with open(path, "r+b", buffering=0) as handle:
                if not _lock(handle):
                    return "alive"
                handle.seek(0)
                age = time.time() - os.fstat(handle.fileno()).st_mtime
                state = "gone" if handle.read(1) or age > UNCLAIMED_S else "unclaimed"
                if state == "unclaimed" and not delete_unclaimed:
                    return state
                if sys.platform != "win32" and _remove(path):  # while no child can lock it
                    return state
            # Windows refuses when a child has opened it meanwhile. Then look again.
            if _remove(path):
                return state
        except FileNotFoundError:
            return "gone"
        except OSError:
            pass
        if time.monotonic() > deadline:
            return "gone"
        time.sleep(POLL_S)


def sweep(root: str) -> None:
    """Deletes what players that were killed left behind."""
    for path in _files(root, ".ticket"):
        _look(path, delete_unclaimed=False)
    for path in _files(root, ".stop"):
        if not os.path.exists(path.removesuffix(".stop") + ".ticket"):
            _remove(path)


def _sounding(path: str) -> bool:
    try:
        with open(path, "rb") as handle:
            if handle.read(1) != SOUNDING:
                return False
    except OSError:
        return False
    return _look(path, delete_unclaimed=False) == "alive"


def ask_all_to_stop(root: str, but: Optional[Ticket] = None) -> list:
    """Asks every player there is, starting, waiting or playing, to stop. The
    tickets of those it reached."""
    asked = []
    for path in _files(root, ".ticket"):
        if but is not None and path == but.path:
            continue
        state = _look(path, delete_unclaimed=True)
        if state == "alive":
            with open(_stop_path(path), "wb"):
                pass
        if state != "gone":
            asked.append(path)
    return asked


def stop_all(root: str, timeout_s: float) -> bool:
    """Asks every player to stop and returns once none makes sound. False when
    there is none, or when one goes on past `timeout_s`. One that still loads
    a model needs longer to end, but it plays nothing."""
    asked = ask_all_to_stop(root)
    deadline = time.monotonic() + timeout_s
    while any(_sounding(path) for path in asked):
        if time.monotonic() > deadline:
            return False
        time.sleep(POLL_S)
    sweep(root)
    return bool(asked)
