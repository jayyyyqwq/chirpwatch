"""Command line: ``chirpwatch demo``, ``scan`` and ``report``."""

from __future__ import annotations

import argparse
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

from chirpwatch.audio import demo_recording, read_wav, write_wav
from chirpwatch.classify import BandClassifier, Classifier
from chirpwatch.detect import detect_events
from chirpwatch.store import Store


def scan_samples(
    samples: np.ndarray,
    rate: int,
    source: str,
    store: Store,
    classifier: Classifier | None = None,
    threshold_db: float = 8.0,
) -> int:
    """Detect, label and log every event. Returns how many were found."""
    classifier = classifier or BandClassifier()
    events = detect_events(samples, rate, threshold_db=threshold_db)
    for event in events:
        label, confidence = classifier.classify(event)
        store.add(source, event, label, confidence)
        print(
            f"  {event.start_s:6.2f}s  {event.duration_s * 1000:5.0f} ms  "
            f"{event.peak_hz:7.0f} Hz  sweep {event.sweep_hz:+7.0f} Hz  "
            f"SNR {event.snr_db:4.1f} dB  {label} ({confidence:.0%})"
        )
    return len(events)


def print_summary(store: Store) -> None:
    counts = store.counts_by_label()
    print("\nlog summary: " + (", ".join(f"{n} {label}" for label, n in counts.items()) or "empty"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="chirpwatch", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="analyse a synthetic recording")
    scan = sub.add_parser("scan", help="analyse a 16-bit WAV file")
    scan.add_argument("wav", type=Path)
    scan.add_argument("--db", type=Path, default=Path("detections.sqlite"))
    scan.add_argument("--threshold-db", type=float, default=8.0)
    report = sub.add_parser("report", help="summarise a detections database")
    report.add_argument("--db", type=Path, default=Path("detections.sqlite"))
    report.add_argument("--csv", type=Path, help="also export every detection to CSV")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (wave.Error, EOFError, OSError, ValueError) as e:
        print(f"chirpwatch: {e}", file=sys.stderr)
        return 1


def run(args: argparse.Namespace) -> int:
    if args.command == "demo":
        samples, rate = demo_recording()
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "demo.wav"
            write_wav(wav, samples, rate)  # also exercises the WAV path
            samples, rate = read_wav(wav)
        store = Store(":memory:")
        print(f"demo recording: {len(samples) / rate:.0f} s at {rate} Hz")
        scan_samples(samples, rate, "demo.wav", store)
        print_summary(store)
        return 0

    if args.command == "scan":
        samples, rate = read_wav(args.wav)
        store = Store(args.db)
        try:
            print(f"{args.wav}: {len(samples) / rate:.1f} s at {rate} Hz")
            n = scan_samples(samples, rate, args.wav.name, store, threshold_db=args.threshold_db)
            print(f"{n} events logged to {args.db}")
        finally:
            store.close()
        return 0

    if not args.db.exists():
        raise ValueError(f"{args.db} does not exist; run `chirpwatch scan` first")
    store = Store(args.db)
    try:
        print_summary(store)
        if args.csv:
            print(f"exported {store.export_csv(args.csv)} rows to {args.csv}")
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
