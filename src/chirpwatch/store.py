"""A SQLite log of detections."""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import astuple, dataclass
from datetime import UTC, datetime
from pathlib import Path

from chirpwatch.detect import Event

SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id          INTEGER PRIMARY KEY,
    recorded_at TEXT NOT NULL,
    source      TEXT NOT NULL,
    start_s     REAL NOT NULL,
    end_s       REAL NOT NULL,
    peak_hz     REAL NOT NULL,
    sweep_hz    REAL NOT NULL,
    snr_db      REAL NOT NULL,
    label       TEXT NOT NULL,
    confidence  REAL NOT NULL
)
"""


@dataclass(frozen=True)
class Detection:
    source: str
    start_s: float
    end_s: float
    peak_hz: float
    sweep_hz: float
    snr_db: float
    label: str
    confidence: float


class Store:
    def __init__(self, path: Path | str) -> None:
        self._db = sqlite3.connect(str(path))
        self._db.execute(SCHEMA)

    def add(self, source: str, event: Event, label: str, confidence: float) -> None:
        self._db.execute(
            "INSERT INTO detections (recorded_at, source, start_s, end_s, peak_hz, sweep_hz,"
            " snr_db, label, confidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                datetime.now(UTC).isoformat(timespec="seconds"),
                source,
                event.start_s,
                event.end_s,
                event.peak_hz,
                event.sweep_hz,
                event.snr_db,
                label,
                confidence,
            ),
        )
        self._db.commit()

    def all(self) -> list[Detection]:
        rows = self._db.execute(
            "SELECT source, start_s, end_s, peak_hz, sweep_hz, snr_db, label, confidence"
            " FROM detections ORDER BY id"
        ).fetchall()
        return [Detection(*row) for row in rows]

    def counts_by_label(self) -> dict[str, int]:
        rows = self._db.execute(
            "SELECT label, COUNT(*) FROM detections GROUP BY label ORDER BY COUNT(*) DESC, label"
        ).fetchall()
        return {label: n for label, n in rows}

    def export_csv(self, path: Path) -> int:
        rows = self.all()
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(Detection.__dataclass_fields__)
            w.writerows(astuple(d) for d in rows)
        return len(rows)

    def close(self) -> None:
        self._db.close()
