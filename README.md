# ChirpWatch

Offline acoustic-event detection and logging for WAV recordings.

The detector finds all four calls in its generated ten-second demo. On a 17-second field recording, it matched one of ten annotated onsets within 250 ms. [Field results and reproduction steps](docs/field-check.md)

## Quickstart

Scan a generated recording and inspect the detected events, pitch-based labels, and timestamps.

```sh
uv sync --locked
uv run --locked chirpwatch demo
```

Run `bash run.sh` for checks followed by the demo.

[Acoustic event detection](src/chirpwatch/detect.py) · [Signal and storage tests](tests/test_chirpwatch.py)

## Demo output

![Detected calls in the synthetic recording with timestamps and pitch estimates](docs/images/demo.png)

## What it does

Wildlife monitors on small boards record audio all night and need to decide,
locally, what was a call. `chirpwatch` is that loop in plain Python:

1. read a WAV file
2. find stretches that rise above the background noise
3. measure each one: duration, strongest pitch, and whether it sweeps up or down
4. label it with a classifier you can swap
5. write it to a SQLite log you can query or export

```mermaid
flowchart LR
    A[WAV file<br/>or synthetic demo] --> B[Short-time FFT<br/>1024 samples, hop 512]
    B --> C[Frame energy in dB]
    C --> D[Background = median frame]
    D --> E[Active when 8 dB above it]
    E --> F[Bridge short gaps,<br/>drop blips under 3 frames]
    F --> G[Event: time, peak Hz,<br/>sweep direction, SNR]
    G --> H{Classifier}
    H --> I[bat-like / bird-like / unknown]
    I --> J[(SQLite log)]
    J --> K[report and CSV export]
```

## Try it

The demo builds ten seconds of noise with four calls hidden in it, then finds
them:

```
demo recording: 10 s at 48000 Hz
    1.54s    235 ms     4031 Hz  sweep    +562 Hz  SNR 23.0 dB  bird-like (77%)
    4.00s     53 ms    16828 Hz  sweep   -2578 Hz  SNR 22.3 dB  bat-like (74%)
    6.55s    299 ms     2531 Hz  sweep     +47 Hz  SNR 23.0 dB  bird-like (77%)
    8.20s     43 ms    16312 Hz  sweep   -1219 Hz  SNR 21.8 dB  bat-like (73%)

log summary: 2 bat-like, 2 bird-like
```

All four calls are found within 80 ms of where they were placed, and the
bat-like ones are correctly seen to fall in pitch.

## Your recordings

```bash
uv run chirpwatch scan night.wav --db detections.sqlite
uv run chirpwatch report --db detections.sqlite --csv detections.csv
```

16-bit PCM WAV only. Raise `--threshold-db` in noisy places.

## Plug in a real classifier

The built-in classifier is a pitch rule, and says so. To use a trained model,
implement one method:

```python
from chirpwatch.classify import Classifier
from chirpwatch.detect import Event


class MyModel:
    def classify(
        self, event: Event
    ) -> tuple[str, float]: ...  # run your network, return (species, confidence)
```

and pass it to `scan_samples(..., classifier=MyModel())`.

## Limits, stated plainly

- **The classifier is a simple pitch rule.** It separates high-pitched from mid-pitched
  calls. It cannot tell species apart.
- Field evaluation covers one short clip. Wind, rain and overlapping calls need tuning.
- Energy detection finds loud things, not only animals.
- A bat-like label at 48 kHz sampling covers up to 24 kHz. Real bat work
  needs ultrasonic microphones and sample rates of 192 kHz or more.
- Offline file scanning. Live capture from a microphone is not included.
- Not run on a Raspberry Pi yet.

## Layout

```
src/chirpwatch/audio.py      WAV in and out, synthetic recording
src/chirpwatch/detect.py     spectrogram and event detection
src/chirpwatch/classify.py   Classifier protocol and the pitch rule
src/chirpwatch/store.py      SQLite log, summary, CSV export
src/chirpwatch/cli.py        demo, scan, report
tests/                       16 tests
```

## Credit

Inspired by open-source acoustic monitoring projects such as acoupi
(GPL-3.0), which run bat and bird classifiers on a Raspberry Pi. `chirpwatch`
is an independent, much smaller design and shares no code with it.

[MIT licence](LICENSE)
