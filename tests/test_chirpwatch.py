import numpy as np
import pytest

from chirpwatch.audio import DEMO_EVENTS, demo_recording, read_wav, sweep, write_wav
from chirpwatch.classify import BandClassifier
from chirpwatch.cli import main, scan_samples
from chirpwatch.detect import FRAME, HOP, Event, detect_events, spectrogram
from chirpwatch.store import Store

RATE = 48_000


def event(peak: float, snr: float = 30.0) -> Event:
    return Event(0.0, 0.1, peak, peak, peak, snr)


def test_wav_round_trip(tmp_path) -> None:
    samples, rate = demo_recording(seconds=1.0)
    path = tmp_path / "a.wav"
    write_wav(path, samples, rate)
    back, back_rate = read_wav(path)
    assert back_rate == rate and len(back) == len(samples)
    assert np.abs(back - samples).max() < 1e-3


def test_read_wav_rejects_non_16_bit(tmp_path) -> None:
    import wave

    path = tmp_path / "eight.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(bytes(100))
    with pytest.raises(ValueError):
        read_wav(path)


def test_sweep_has_requested_length_and_fades() -> None:
    s = sweep(1000, 2000, 0.1, RATE, 0.5)
    assert len(s) == int(0.1 * RATE)
    assert abs(s[0]) < 0.01 and np.abs(s).max() <= 0.5


def test_spectrogram_shape_and_pure_tone_peak() -> None:
    t = np.arange(RATE) / RATE
    power = spectrogram(np.sin(2 * np.pi * 4000 * t).astype(np.float32))
    assert power.shape[1] == FRAME // 2 + 1
    peak_hz = power.mean(axis=0).argmax() * RATE / FRAME
    assert abs(peak_hz - 4000) < RATE / FRAME
    with pytest.raises(ValueError):
        spectrogram(np.zeros(10))


def test_detects_every_demo_call_at_the_right_time() -> None:
    samples, rate = demo_recording()
    events = detect_events(samples, rate)
    assert len(events) == len(DEMO_EVENTS)
    for found, (start, _kind, _f0, _f1, dur) in zip(events, DEMO_EVENTS, strict=True):
        assert abs(found.start_s - start) < 0.08, (found, start)
        assert found.duration_s >= dur * 0.5


def test_sweep_direction_is_measured() -> None:
    events = detect_events(*demo_recording())
    kinds = [kind for _s, kind, *_ in DEMO_EVENTS]
    bat_sweeps = [e.sweep_hz for e, k in zip(events, kinds, strict=True) if k == "bat"]
    assert all(s < 0 for s in bat_sweeps), "bat calls fall in pitch"


def test_pure_noise_gives_no_events_at_a_sensible_threshold() -> None:
    noise = np.random.default_rng(5).normal(0, 0.01, 5 * RATE).astype(np.float32)
    assert detect_events(noise, RATE, threshold_db=12.0) == []


def test_short_blips_are_ignored() -> None:
    audio = np.random.default_rng(1).normal(0, 0.01, 3 * RATE).astype(np.float32)
    audio[RATE : RATE + HOP] += 0.5  # about one frame long
    assert detect_events(audio, RATE, min_frames=4) == []


def test_band_classifier_rules() -> None:
    c = BandClassifier()
    assert c.classify(event(18_000))[0] == "bat-like"
    assert c.classify(event(3_000))[0] == "bird-like"
    assert c.classify(event(200))[0] == "unknown"
    assert c.classify(event(3_000, snr=60))[1] == 1.0
    assert c.classify(event(3_000, snr=-5))[1] == 0.0


def test_store_logs_summarises_and_exports(tmp_path) -> None:
    store = Store(tmp_path / "d.sqlite")
    store.add("a.wav", event(18_000), "bat-like", 0.9)
    store.add("a.wav", event(3_000), "bird-like", 0.8)
    store.add("a.wav", event(3_100), "bird-like", 0.7)
    assert store.counts_by_label() == {"bird-like": 2, "bat-like": 1}
    assert len(store.all()) == 3
    out = tmp_path / "d.csv"
    assert store.export_csv(out) == 3
    assert out.read_text(encoding="utf-8").startswith("source,start_s")
    store.close()


def test_custom_classifier_can_be_plugged_in(capsys) -> None:
    class AlwaysOwl:
        def classify(self, e: Event) -> tuple[str, float]:
            return "owl", 1.0

    store = Store(":memory:")
    n = scan_samples(*demo_recording(), "x.wav", store, classifier=AlwaysOwl())
    assert n == len(DEMO_EVENTS) and set(store.counts_by_label()) == {"owl"}
    capsys.readouterr()


def test_cli_demo_scan_and_report(tmp_path, capsys) -> None:
    assert main(["demo"]) == 0
    assert "2 bat-like" in capsys.readouterr().out

    samples, rate = demo_recording()
    wav, db, csv_path = tmp_path / "f.wav", tmp_path / "log.sqlite", tmp_path / "log.csv"
    write_wav(wav, samples, rate)
    assert main(["scan", str(wav), "--db", str(db)]) == 0
    assert main(["report", "--db", str(db), "--csv", str(csv_path)]) == 0
    assert csv_path.exists()
    assert "bird-like" in capsys.readouterr().out


def test_chunked_energy_matches_the_full_spectrogram() -> None:
    from chirpwatch.detect import CHUNK_FRAMES, frame_energy_db

    samples, _ = demo_recording(seconds=3.0)
    full = 10 * np.log10(spectrogram(samples).sum(axis=1) + 1e-12)
    assert np.allclose(frame_energy_db(samples), full)
    # enough audio to cross a chunk boundary
    long = np.tile(samples, 8)
    assert (len(long) - 1024) // 512 + 1 > CHUNK_FRAMES
    assert np.allclose(frame_energy_db(long), 10 * np.log10(spectrogram(long).sum(axis=1) + 1e-12))


def test_oversized_wav_is_refused_before_it_is_read(tmp_path, monkeypatch) -> None:
    import chirpwatch.audio as audio

    path = tmp_path / "a.wav"
    write_wav(path, np.zeros(10_000, dtype=np.float32), RATE)
    monkeypatch.setattr(audio, "MAX_PCM_BYTES", 1000)
    with pytest.raises(ValueError, match="limit"):
        read_wav(path)


def test_cli_reports_bad_files_without_a_traceback(tmp_path, capsys) -> None:
    junk = tmp_path / "junk.wav"
    junk.write_bytes(b"not a wav file at all")
    assert main(["scan", str(junk), "--db", str(tmp_path / "d.sqlite")]) == 1
    assert main(["scan", str(tmp_path / "missing.wav")]) == 1
    assert main(["report", "--db", str(tmp_path / "nope.sqlite")]) == 1
    assert capsys.readouterr().err.count("chirpwatch:") == 3
    assert not (tmp_path / "nope.sqlite").exists(), "report must not create an empty database"


def test_wav_samples_are_rounded_to_the_nearest_step(tmp_path) -> None:
    path = tmp_path / "r.wav"
    value = 0.5 + 0.6 / 32767  # 0.6 of a step above half scale
    write_wav(path, np.full(100, value, dtype=np.float32), RATE)
    back, _ = read_wav(path)
    assert back[0] == pytest.approx(round(value * 32767) / 32768, abs=1e-9)
