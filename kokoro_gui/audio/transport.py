"""Position-tracking arrangement player (UI4 of
Claude/PLAN_ui_shell_redesign.md, section 5).

`playback.py` stays the fire-and-forget player for previews and JIT. This
`Transport` plays a whole arrangement: `load(schedule)` takes the
`ScheduledClip`s `kokoro_gui.daw.arrangement.compute_arrangement` produced
(estimated clips are skipped - they're silence), opens one
`sounddevice.OutputStream` at the project sample rate and fills each block
in the PortAudio callback by summing every clip overlapping it
(`kokoro_gui.audio.mixer.mix_block`), in stereo: each `ScheduledClip`
carries its track's gain, pan and automation and its own fades.

`loop_range` (frames, runtime only) wraps playback inside a region once the
playhead crosses its end; without one, `loop` wraps the whole arrangement.

`load` also takes an `alt_schedule`: the original dialogue, the source
track sliced per clip (phase 5 D5, kokoro_gui/daw/reference.py). The
monitor mode (`set_monitor`, runtime only) picks what the callback mixes:
"dub" the schedule, "original" the alt schedule, "both" the two summed at
-6 dB each. All three clip lists are built at load, so a switch mid-play
takes effect on the next block and keeps the position.

When a loaded clip is on a ducked track (`ScheduledClip.duck`), the
transport keeps a `mixer.DuckState` across callbacks so the sidechain's
envelope carries from block to block; a seek or a stop resets it, and a
reload keeps it (a timeline edit mid-play doesn't restart the envelope).
The original dialogue neither ducks nor is ducked: its clips load with
`duck` and `sidechain` off, so "both" ducks the dub's beds under the dub's
speech only.

`rate` (`set_rate`, 0.5 to 2.0, runtime only, playback only: export and the
mixdown never see it) plays faster or slower with the pitch unchanged. At
1.0 the callback is the plain path below, sample for sample what it was
before. Anywhere else it mixes source frames in order through a streaming
`stretch.Stretcher` (WSOLA, grill PG7) that pulls them with `_pull_source`,
which wraps at a loop region's end or the arrangement's end the way the
plain path does. `_frame` still holds the source frame the output has
reached (`base + stretcher.played * rate`, wrapped), so the timeline, the
playhead readout and the transcript highlight need no change. A seek, a
rate change, `play()`, a loop change or a new sample rate makes the
callback restart the stretcher at `_frame`.

Position is the callback's frame counter, sample accurate, published to
the GUI thread by a 30Hz `QTimer` as `positionChanged(float)`. The same
tick publishes `levelsChanged(peak_l, peak_r, rms_l, rms_r)`, linear: the
callback keeps the loudest peak since the last tick and the latest block's
RMS (four floats under the lock; the reductions allocate no per-frame
arrays), and a pause, stop or end sends zeros. `play()`,
`pause()`, `stop()`, `seek()`, `toggle()` are GUI-thread API.

`default_stream_factory` opens the stream with `playback.stream_blocksize`:
a fixed block on macOS, PortAudio's choice elsewhere (see `playback.py`).
The callback counts output underflows from its status flags (an int, no
logging there), and the 30Hz tick logs a warning when the count moves, at
most once every `UNDERFLOW_LOG_INTERVAL_S`.

`stream_factory` is injectable: tests pass a fake whose `pull(frames)`
drives the callback synchronously, so the mixing math and state machine
are testable without a device (same rule as `conftest.py`'s `playback`
mock). Without PortAudio (`playback.AVAILABLE` False) the transport still
loads and changes state, it just never advances.
"""
from __future__ import annotations

import math
import logging
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

import playback
from kokoro_gui.audio import mixer, stretch

logger = logging.getLogger(__name__)

POSITION_TIMER_MS = 33
UNDERFLOW_LOG_INTERVAL_S = 10.0
DEFAULT_SAMPLE_RATE = 24000
MONITOR_MODES = ("dub", "original", "both")
# Each side's gain in the "both" monitor mode: -6 dB.
BOTH_GAIN = 0.5012
_SILENT_LEVELS = (0.0, 0.0, 0.0, 0.0)
RATE_MIN = stretch.RATE_MIN
RATE_MAX = stretch.RATE_MAX
# What `[` and `]` step through, and what the Transport dock's combo lists.
RATE_STEPS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)


def clamp_rate(rate) -> float:
    """`rate` kept to `RATE_MIN`..`RATE_MAX`; anything that isn't a number is 1.0."""
    try:
        value = float(rate)
    except (TypeError, ValueError):
        return 1.0
    if math.isnan(value):
        return 1.0
    return min(RATE_MAX, max(RATE_MIN, round(value, 3)))


@dataclass(frozen=True)
class ScheduledClip:
    clip_id: str
    start_s: float
    path: Optional[str]
    gain: float = 1.0
    # Read-time post-processing (kokoro_gui/audio/post.py) applied to
    # `path` on load; None plays the file as is.
    post_config: Optional[dict] = None
    pan: float = 0.0
    fade_in_s: float = 0.0
    fade_out_s: float = 0.0
    # The track's `[seconds, gain]` breakpoints, absolute on the timeline.
    automation: tuple = ()
    # `(start_s, end_s)` into `path`: only that range plays (a
    # `Segment.range`, a source track sliced per clip). None plays the file.
    slice: Optional[tuple] = None
    # Ducked under speech, and whether this clip is speech the sidechain
    # listens to (`mixer.LoadedClip`).
    duck: bool = False
    sidechain: bool = True


def loaded_clip_for(item, samples: np.ndarray, sample_rate: int) -> "mixer.LoadedClip":
    """A `ScheduledClip`'s mixer entry at `sample_rate`: frames for the
    start and the fades, left/right gains from the pan, the automation as
    frame arrays. Shared with the exporter."""
    gain_l, gain_r = mixer.pan_gains(item.pan)
    return mixer.LoadedClip(
        clip_id=item.clip_id,
        start_frame=int(round(item.start_s * sample_rate)),
        samples=samples,
        gain=item.gain,
        gain_l=gain_l,
        gain_r=gain_r,
        fade_in_frames=int(round(max(0.0, item.fade_in_s) * sample_rate)),
        fade_out_frames=int(round(max(0.0, item.fade_out_s) * sample_rate)),
        automation=mixer.automation_arrays(item.automation, sample_rate),
        duck=bool(getattr(item, "duck", False)),
        sidechain=bool(getattr(item, "sidechain", True)),
    )


class _NullStream:
    """Stands in for `sounddevice.OutputStream` when PortAudio is missing."""

    def __init__(self, *_args, **_kwargs):
        self.active = False

    def start(self):
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        self.active = False


def default_stream_factory(sample_rate: int, callback: Callable):
    if not playback.AVAILABLE or playback.sd is None:
        return _NullStream()
    return playback.sd.OutputStream(samplerate=sample_rate, channels=mixer.CHANNELS, dtype="float32",
                                    blocksize=playback.stream_blocksize(sample_rate), callback=callback)


class Transport(QObject):
    positionChanged = Signal(float)
    stateChanged = Signal(str)  # "playing" | "paused" | "stopped"
    finished = Signal()
    loaded = Signal()
    levelsChanged = Signal(float, float, float, float)  # peak L/R, RMS L/R, linear
    rateChanged = Signal(float)

    def __init__(self, parent=None, stream_factory: Optional[Callable] = None):
        super().__init__(parent)
        self._stream_factory = stream_factory or default_stream_factory
        self._lock = threading.Lock()
        self._clips: list = []
        self._alt_clips: list = []
        # What the callback mixes, per monitor mode; rebuilt by `load`.
        self._mixes: dict = {mode: [] for mode in MONITOR_MODES}
        self._monitor = "dub"
        self._sample_rate = DEFAULT_SAMPLE_RATE
        self._frame = 0
        self._total_frames = 0
        self._ended = False
        self._stream = None
        self._state = "stopped"
        self.loop = False
        # `(start_frame, end_frame)` or None; see the module docstring.
        self.loop_range: Optional[tuple] = None
        # Playback rate (see the module docstring) and the stretcher state
        # the callback keeps while it is not 1.0.
        self._rate = 1.0
        self._stretcher: Optional[stretch.Stretcher] = None
        self._stretch_epoch = 0
        self._stretch_key = None
        self._stretch_base = 0
        self._stretch_source = 0
        # The sidechain's state while any loaded clip ducks, else None.
        self._duck: Optional[mixer.DuckState] = None
        # (peak_l, peak_r, rms_l, rms_r), written by the callback and read
        # (and the peaks reset) by `_on_tick`.
        self._levels = _SILENT_LEVELS
        # Output underflows the callback has seen, and how many of them the
        # GUI thread has logged (`_report_underflows`).
        self._underflows = 0
        self._underflows_logged = 0
        self._underflow_logged_at: Optional[float] = None
        self._timer = QTimer(self)
        self._timer.setInterval(POSITION_TIMER_MS)
        self._timer.timeout.connect(self._on_tick)

    # -- introspection -----------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state

    @property
    def is_playing(self) -> bool:
        return self._state == "playing"

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def position(self) -> float:
        with self._lock:
            frame = self._frame
        return frame / float(self._sample_rate)

    def duration(self) -> float:
        return self._total_frames / float(self._sample_rate)

    @property
    def underflow_count(self) -> int:
        """Output underflows PortAudio has reported since this transport was made."""
        return self._underflows

    def loaded_clips(self) -> list:
        with self._lock:
            return list(self._clips)

    def loaded_alt_clips(self) -> list:
        with self._lock:
            return list(self._alt_clips)

    @property
    def rate(self) -> float:
        return self._rate

    def set_rate(self, rate) -> float:
        """Plays at `rate` times normal speed, pitch unchanged. Clamped to
        0.5..2.0; takes effect on the next block and keeps the position.
        Returns the rate set."""
        rate = clamp_rate(rate)
        with self._lock:
            changed = rate != self._rate
            self._rate = rate
            self._stretch_epoch += 1
        if rate != 1.0 and (self._stretcher is None or self._stretcher.sample_rate != self._sample_rate):
            # Built here, on the GUI thread, so the callback doesn't.
            self._stretcher = stretch.Stretcher(self._sample_rate, mixer.CHANNELS)
        if changed:
            self.rateChanged.emit(rate)
        return rate

    @property
    def monitor(self) -> str:
        return self._monitor

    def set_monitor(self, mode: str) -> None:
        """"dub", "original" or "both"; anything else is ignored. The
        position and the playing state stay as they are."""
        if mode not in MONITOR_MODES:
            return
        with self._lock:
            self._monitor = mode

    # -- loading -----------------------------------------------------------------

    def load(self, schedule: list, sample_rate: Optional[int] = None,
             total_duration_s: Optional[float] = None, alt_schedule: Optional[list] = None,
             duck_db: float = mixer.DEFAULT_DUCK_DB) -> None:
        """Replace the arrangement, and the original dialogue with it (None
        clears it). Keeps the current position and playing state so a
        freshly generated clip becomes audible mid-playback (this is also
        what `reload()` is for). `duck_db` is how far a ducked clip goes
        down under speech (`Document.settings["duck_db"]`)."""
        if sample_rate:
            new_rate = int(sample_rate)
        else:
            new_rate = self._sample_rate
        clips = self._load_schedule(schedule, new_rate)
        alt_clips = [replace(c, duck=False, sidechain=False)
                     for c in self._load_schedule(alt_schedule or [], new_rate)]
        mixes = {
            "dub": clips,
            "original": alt_clips,
            "both": [replace(c, gain=c.gain * BOTH_GAIN) for c in (*clips, *alt_clips)],
        }
        total = max(mixer.total_frames(clips), mixer.total_frames(alt_clips))
        if total_duration_s is not None:
            total = max(total, int(round(total_duration_s * new_rate)))

        rate_changed = new_rate != self._sample_rate
        duck = None
        if any(c.duck for c in clips):
            duck = self._duck if self._duck is not None and self._duck.sample_rate == new_rate \
                else mixer.DuckState(new_rate, duck_db)
            duck.set_duck_db(duck_db)
        with self._lock:
            if rate_changed:
                self._frame = int(round(self._frame * new_rate / float(self._sample_rate)))
                if self.loop_range is not None:
                    ratio = new_rate / float(self._sample_rate)
                    self.loop_range = tuple(int(round(f * ratio)) for f in self.loop_range)
            self._sample_rate = new_rate
            self._clips = clips
            self._alt_clips = alt_clips
            self._mixes = mixes
            self._duck = duck
            self._total_frames = total
            self._frame = min(self._frame, total)
            self._ended = False
        if rate_changed and self._stream is not None:
            was_playing = self.is_playing
            self._close_stream()
            if was_playing:
                self._open_stream()
        self.loaded.emit()
        self.positionChanged.emit(self.position())

    @staticmethod
    def _load_schedule(schedule: list, rate: int) -> list:
        """`LoadedClip`s for the entries that have a readable file."""
        clips = []
        for item in schedule:
            if not item.path:
                continue
            try:
                samples = mixer.load_clip_samples(item.path, rate, item.post_config, item.slice)
            except Exception:
                continue
            clips.append(loaded_clip_for(item, samples, rate))
        return clips

    def reload(self, schedule: list, sample_rate: Optional[int] = None,
               total_duration_s: Optional[float] = None, alt_schedule: Optional[list] = None,
               duck_db: float = mixer.DEFAULT_DUCK_DB) -> None:
        self.load(schedule, sample_rate=sample_rate, total_duration_s=total_duration_s, alt_schedule=alt_schedule,
                  duck_db=duck_db)

    # -- control -------------------------------------------------------------------

    def play(self) -> None:
        if self._total_frames == 0:
            return
        with self._lock:
            if self._frame >= self._total_frames:
                self._frame = 0
            self._ended = False
            self._stretch_epoch += 1
        self._open_stream()
        self._set_state("playing")
        self._timer.start()
        self.positionChanged.emit(self.position())

    def pause(self) -> None:
        if self._state != "playing":
            return
        self._close_stream()
        self._timer.stop()
        self._clear_levels()
        self._set_state("paused")
        self.positionChanged.emit(self.position())

    def stop(self) -> None:
        self._close_stream()
        self._timer.stop()
        with self._lock:
            self._frame = 0
            self._ended = False
            self._stretch_epoch += 1
            if self._duck is not None:
                self._duck.reset()
        self._clear_levels()
        self._set_state("stopped")
        self.positionChanged.emit(0.0)

    def toggle(self) -> None:
        if self.is_playing:
            self.pause()
        else:
            self.play()

    def set_loop_range_s(self, start_s: Optional[float], end_s: Optional[float] = None) -> None:
        """Loop between two times in seconds; `None` clears the region."""
        if start_s is None or end_s is None:
            self.loop_range = None
            return
        lo, hi = sorted((max(0.0, float(start_s)), max(0.0, float(end_s))))
        start, end = int(round(lo * self._sample_rate)), int(round(hi * self._sample_rate))
        self.loop_range = (start, end) if end > start else None

    def seek(self, seconds: float) -> None:
        frame = int(round(max(0.0, seconds) * self._sample_rate))
        with self._lock:
            self._frame = min(frame, self._total_frames)
            self._ended = False
            self._stretch_epoch += 1
            if self._duck is not None:
                self._duck.reset()
        self.positionChanged.emit(self.position())

    # -- internals -------------------------------------------------------------

    def _clear_levels(self) -> None:
        with self._lock:
            self._levels = _SILENT_LEVELS
        self.levelsChanged.emit(*_SILENT_LEVELS)

    def _set_state(self, state: str) -> None:
        if state == self._state:
            return
        self._state = state
        self.stateChanged.emit(state)

    def _open_stream(self) -> None:
        if self._stream is not None:
            return
        self._stream = self._stream_factory(self._sample_rate, self._callback)
        try:
            self._stream.start()
        except Exception:
            self._stream = None

    def _close_stream(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is None:
            return
        for method in ("stop", "close"):
            try:
                getattr(stream, method)()
            except Exception:
                pass
        # The tick stops with the stream; underflows from its last blocks
        # still get their line.
        self._report_underflows()

    def _callback(self, outdata, frames, _time_info=None, _status=None) -> None:
        """PortAudio callback thread. Never touches Qt."""
        if _status is not None and getattr(_status, "output_underflow", False):
            self._underflows += 1
        with self._lock:
            frame = self._frame
            clips = self._mixes[self._monitor]
            total = self._total_frames
            loop = self.loop
            loop_range = self.loop_range
            duck = self._duck
            rate = self._rate
            epoch = self._stretch_epoch
        new_frame = frame + frames
        if rate != 1.0:
            block, new_frame = self._stretched_block(frames, frame, clips, total, loop, loop_range, duck, rate, epoch)
        elif loop_range is not None and frame < loop_range[1] <= new_frame:
            # The block crosses the region's end: play up to it, then carry
            # on from the region's start.
            start, end = loop_range
            head = end - frame
            block = np.zeros((frames, mixer.CHANNELS), dtype=np.float32)
            block[:head] = mixer.mix_block(clips, frame, head, duck=duck)
            if frames > head:
                block[head:] = mixer.mix_block(clips, start, frames - head, duck=duck)
            new_frame = start + (frames - head)
        else:
            block = mixer.mix_block(clips, frame, frames, duck=duck)
        self._write_block(outdata, block)
        # Per-channel peak and RMS without a temporary: min/max and a dot
        # product reduce to two-element arrays.
        has_audio = frames > 0
        if has_audio:
            top, bottom = block.max(axis=0), block.min(axis=0)
            energy = np.einsum("ij,ij->j", block, block) / frames
        ended = False
        # Short of a loop region's end, playback runs on through silence.
        looping_region = loop_range is not None and new_frame < loop_range[1]
        if new_frame >= total and not looping_region:
            if loop and total > 0:
                new_frame = new_frame % total
            else:
                new_frame = total
                ended = True
        with self._lock:
            self._frame = new_frame
            if ended:
                self._ended = True
            if has_audio:
                held_l, held_r = self._levels[0], self._levels[1]
                self._levels = (max(held_l, float(top[0]), -float(bottom[0])),
                                max(held_r, float(top[1]), -float(bottom[1])),
                                float(np.sqrt(energy[0])), float(np.sqrt(energy[1])))

    def _stretched_block(self, frames: int, frame: int, clips: list, total: int, loop: bool,
                         loop_range: Optional[tuple], duck, rate: float, epoch: int) -> tuple:
        """`(block, new_frame)` for a callback at a rate other than 1.0."""
        key = (epoch, rate, loop, loop_range, self._sample_rate)
        stretcher = self._stretcher
        if stretcher is None or stretcher.sample_rate != self._sample_rate:
            stretcher = self._stretcher = stretch.Stretcher(self._sample_rate, mixer.CHANNELS)
            self._stretch_key = None
        if self._stretch_key != key:
            stretcher.reset(rate)
            self._stretch_base = self._stretch_source = frame
            self._stretch_key = key

        def pull(count: int) -> np.ndarray:
            chunk, self._stretch_source = self._pull_source(clips, self._stretch_source, count, total, loop,
                                                            loop_range, duck)
            return chunk

        block = stretcher.process(frames, pull)
        position = self._stretch_base + int(round(stretcher.source_frames))
        return block, self._wrap_frame(position, self._stretch_base, total, loop, loop_range)

    @staticmethod
    def _pull_source(clips: list, position: int, count: int, total: int, loop: bool,
                     loop_range: Optional[tuple], duck) -> tuple:
        """`(block, position)`: the next `count` source frames from
        `position`, wrapping where the plain path wraps (a loop region's end
        while the position is before it, else the arrangement's end when
        `loop` is set), and the position after them."""
        block = np.zeros((count, mixer.CHANNELS), dtype=np.float32)
        done = 0
        region = loop_range is not None and loop_range[1] > loop_range[0]
        while done < count:
            if region and position < loop_range[1]:
                bound, back = loop_range[1], loop_range[0]
            elif loop and total > 0:
                position %= total
                bound, back = total, 0
            else:
                bound, back = None, 0
            take = count - done if bound is None else min(count - done, bound - position)
            block[done:done + take] = mixer.mix_block(clips, position, take, duck=duck)
            done += take
            position += take
            if bound is not None and position >= bound:
                position = back
        return block, position

    @staticmethod
    def _wrap_frame(position: int, base: int, total: int, loop: bool, loop_range: Optional[tuple]) -> int:
        """A source frame counted straight on from `base`, wrapped the way
        the plain path wraps it."""
        if loop_range is not None and loop_range[1] > loop_range[0] and base < loop_range[1]:
            start, end = loop_range
            if position >= end:
                return start + (position - start) % (end - start)
            return position
        if loop and total > 0:
            return position % total
        return position

    @staticmethod
    def _write_block(outdata, block: np.ndarray) -> None:
        """A stereo block into whatever the device opened: both columns of a
        stereo buffer, the average on a mono one, silence on any extra."""
        if outdata.ndim == 2 and outdata.shape[1] >= 2:
            outdata[:, :2] = block
            if outdata.shape[1] > 2:
                outdata[:, 2:] = 0.0
        elif outdata.ndim == 2:
            outdata[:, 0] = block.mean(axis=1)
        else:
            outdata[:] = block.mean(axis=1)

    def _report_underflows(self) -> None:
        """GUI thread: a warning when the underflow count has moved, at most
        once every `UNDERFLOW_LOG_INTERVAL_S`."""
        count = self._underflows
        if count == self._underflows_logged:
            return
        now = time.monotonic()
        if self._underflow_logged_at is not None and now - self._underflow_logged_at < UNDERFLOW_LOG_INTERVAL_S:
            return
        logger.warning("Playback output underflow: %d new, %d in all (rate %d Hz, blocksize %d)",
                       count - self._underflows_logged, count, self._sample_rate,
                       playback.stream_blocksize(self._sample_rate))
        self._underflows_logged = count
        self._underflow_logged_at = now

    def _on_tick(self) -> None:
        self._report_underflows()
        with self._lock:
            ended = self._ended
            levels = self._levels
            self._levels = (0.0, 0.0, levels[2], levels[3])
        self.positionChanged.emit(self.position())
        self.levelsChanged.emit(*levels)
        if ended:
            self._close_stream()
            self._timer.stop()
            with self._lock:
                self._ended = False
            self._clear_levels()
            self._set_state("stopped")
            self.finished.emit()

    def process_pending(self) -> None:
        """Test hook: what the timer tick does, callable synchronously."""
        self._on_tick()


def render_block_for_test(transport: Transport, frames: int) -> np.ndarray:
    """Drives one callback synchronously and returns the mixed `(frames, 2)`
    block."""
    out = np.zeros((frames, mixer.CHANNELS), dtype=np.float32)
    transport._callback(out, frames)
    return out
