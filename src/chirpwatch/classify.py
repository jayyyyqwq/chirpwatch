"""Turn an event into a label. Swap in a real model by implementing ``Classifier``."""

from __future__ import annotations

from typing import Protocol

from chirpwatch.detect import Event

BAT_MIN_HZ = 12_000.0
BIRD_MIN_HZ = 1_500.0
BIRD_MAX_HZ = 8_000.0


class Classifier(Protocol):
    def classify(self, event: Event) -> tuple[str, float]:
        """Return a label and a confidence in [0, 1]."""
        ...


class BandClassifier:
    """A rule of thumb, not a trained model.

    High pitched calls are called bat-like and mid-range ones bird-like, and
    confidence grows with signal-to-noise. It exists so the pipeline works end
    to end; replace it with a trained network (for example an ONNX model fed
    the event's spectrogram) for real species identification.
    """

    def classify(self, event: Event) -> tuple[str, float]:
        confidence = min(1.0, max(0.0, event.snr_db / 30.0))
        if event.peak_hz >= BAT_MIN_HZ:
            return "bat-like", confidence
        if BIRD_MIN_HZ <= event.peak_hz <= BIRD_MAX_HZ:
            return "bird-like", confidence
        return "unknown", confidence * 0.5
