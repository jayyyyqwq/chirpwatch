"""Find loud events above the background and measure their pitch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRAME = 1024
HOP = 512
EPS = 1e-12


@dataclass(frozen=True)
class Event:
    start_s: float
    end_s: float
    peak_hz: float  # strongest frequency over the event
    start_hz: float  # strongest frequency in the first third
    end_hz: float  # strongest frequency in the last third
    snr_db: float  # how far the event rises above the background

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def sweep_hz(self) -> float:
        """Positive for a rising call, negative for a falling one."""
        return self.end_hz - self.start_hz


CHUNK_FRAMES = 2048  # frames transformed at once, which bounds memory on long recordings


def spectrogram(samples: np.ndarray, frame: int = FRAME, hop: int = HOP) -> np.ndarray:
    """Power spectrogram, shape (frames, frame // 2 + 1)."""
    if len(samples) < frame:
        raise ValueError(f"need at least {frame} samples, got {len(samples)}")
    window = np.hanning(frame)
    starts = range(0, len(samples) - frame + 1, hop)
    frames = np.stack([samples[s : s + frame] * window for s in starts])
    return np.abs(np.fft.rfft(frames, axis=1)) ** 2


def frame_energy_db(samples: np.ndarray) -> np.ndarray:
    """Energy of every frame in dB, computed a chunk at a time.

    Only one number per frame is kept, so a long recording costs memory in
    proportion to its length divided by the hop, not by the frame size.
    """
    if len(samples) < FRAME:
        raise ValueError(f"need at least {FRAME} samples, got {len(samples)}")
    n_frames = (len(samples) - FRAME) // HOP + 1
    out = np.empty(n_frames)
    for first in range(0, n_frames, CHUNK_FRAMES):
        last = min(first + CHUNK_FRAMES, n_frames)
        block = samples[first * HOP : (last - 1) * HOP + FRAME]
        out[first:last] = 10 * np.log10(spectrogram(block).sum(axis=1) + EPS)
    return out


def _runs(active: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """Inclusive (first, last) index of each run of True, bridging short gaps."""
    runs: list[list[int]] = []
    for i in np.flatnonzero(active):
        if runs and i - runs[-1][1] <= max_gap + 1:
            runs[-1][1] = int(i)
        else:
            runs.append([int(i), int(i)])
    return [(a, b) for a, b in runs]


def detect_events(
    samples: np.ndarray,
    rate: int,
    threshold_db: float = 8.0,
    min_frames: int = 3,
    max_gap: int = 2,
) -> list[Event]:
    """Events are stretches where frame energy sits ``threshold_db`` above the
    median frame (the background). Short gaps are bridged, tiny blips dropped."""
    energy_db = frame_energy_db(samples)
    floor_db = float(np.median(energy_db))
    active = energy_db > floor_db + threshold_db

    freqs = np.fft.rfftfreq(FRAME, 1.0 / rate)
    events: list[Event] = []
    for first, last in _runs(active, max_gap):
        if last - first + 1 < min_frames:
            continue
        span = spectrogram(samples[first * HOP : last * HOP + FRAME])
        third = max(1, len(span) // 3)
        peak = lambda block: float(freqs[block.mean(axis=0).argmax()])  # noqa: E731
        events.append(
            Event(
                start_s=first * HOP / rate,
                end_s=(last * HOP + FRAME) / rate,
                peak_hz=peak(span),
                start_hz=peak(span[:third]),
                end_hz=peak(span[-third:]),
                snr_db=float(energy_db[first : last + 1].max() - floor_db),
            )
        )
    return events
