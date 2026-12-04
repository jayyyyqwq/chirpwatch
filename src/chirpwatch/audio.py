"""WAV input and output, plus a synthetic field recording for demos and tests."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

PCM16_SCALE = 32768.0
MAX_PCM_BYTES = 256 * 1024 * 1024  # about 45 minutes of 48 kHz mono


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Mono float samples in [-1, 1] and the sample rate. 16-bit PCM only."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM WAV is supported")
        channels, rate, frames = w.getnchannels(), w.getframerate(), w.getnframes()
        if channels < 1 or rate < 1:
            raise ValueError(f"{path}: invalid WAV header")
        if frames * channels * 2 > MAX_PCM_BYTES:
            raise ValueError(
                f"{path}: {frames * channels * 2 / 2**20:.0f} MiB of audio is over the "
                f"{MAX_PCM_BYTES // 2**20} MiB limit; split the recording first"
            )
        raw = np.frombuffer(w.readframes(frames), dtype="<i2")
    samples = raw.reshape(-1, channels).mean(axis=1) / PCM16_SCALE
    return samples.astype(np.float32), rate


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.rint(np.nan_to_num(clipped) * (PCM16_SCALE - 1)).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def sweep(f_start: float, f_end: float, seconds: float, rate: int, amp: float) -> np.ndarray:
    """A linear frequency sweep with a smooth fade in and out."""
    t = np.arange(int(seconds * rate)) / rate
    phase = 2 * np.pi * (f_start * t + 0.5 * (f_end - f_start) / seconds * t**2)
    return (amp * np.sin(phase) * np.hanning(len(t))).astype(np.float32)


# (start second, kind, f_start Hz, f_end Hz, duration s)
DEMO_EVENTS = (
    (1.5, "bird", 3000.0, 5000.0, 0.30),
    (4.0, "bat", 19000.0, 14000.0, 0.05),
    (6.5, "bird", 2500.0, 2600.0, 0.40),
    (8.2, "bat", 18000.0, 15000.0, 0.04),
)


def demo_recording(
    seconds: float = 10.0, rate: int = 48_000, seed: int = 0
) -> tuple[np.ndarray, int]:
    """Background noise with a handful of bird-like and bat-like calls."""
    rng = np.random.default_rng(seed)
    audio = rng.normal(0.0, 0.01, int(seconds * rate)).astype(np.float32)
    for start, _kind, f0, f1, dur in DEMO_EVENTS:
        call = sweep(f0, f1, dur, rate, amp=0.2)
        i = int(start * rate)
        if i + len(call) > len(audio):
            continue  # a short recording simply holds fewer calls
        audio[i : i + len(call)] += call
    return audio, rate
