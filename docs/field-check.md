# Field recording check

The default detector found one of ten annotated onsets in the first 17 seconds of OpenSoundscape's MSD-0003 recording. Three detections gave 10% recall and 7.06 unmatched detections per minute. Two separate one-second background clips at 0 and 5 seconds produced zero detections. Both clips came from gaps in the same reference table.

The Raven table contains nine species-labeled selections and one unlabeled selection. All ten count as acoustic events. Match onsets in time order, one detection per reference, within 250 ms. An unmatched detection counts as a false positive against this table. The small sample measures timing on one recording. It cannot estimate general field performance.

## Reproduce

Run from the repository root in Bash. The inputs come from the [OpenSoundscape test collection](https://github.com/kitzeslab/opensoundscape/tree/0aa40d995b0f73a606f2f34ace89d9a598dc0514/tests) ([upstream license](https://github.com/kitzeslab/opensoundscape/blob/0aa40d995b0f73a606f2f34ace89d9a598dc0514/LICENSE)).

```bash
folder=$(mktemp -d)
base=https://raw.githubusercontent.com/kitzeslab/opensoundscape/0aa40d995b0f73a606f2f34ace89d9a598dc0514/tests
name=MSD-0003_20180427_2minstart00
curl -fsSL "$base/audio/$name.wav" -o "$folder/field.wav"
curl -fsSL "$base/raven_annots/$name.Table.1.selections.txt" -o "$folder/table.tsv"
uv run --locked python - "$folder" <<'PY'
import csv
import sys
import wave
from pathlib import Path

import numpy as np

from chirpwatch.detect import detect_events

folder = Path(sys.argv[1])
with wave.open(str(folder / "field.wav")) as wav:
    rate = wav.getframerate()
    samples = np.frombuffer(wav.readframes(17 * rate), dtype="<i2") / 32768
assert len(samples) == 17 * rate
with (folder / "table.tsv").open() as labels:
    rows = list(csv.DictReader(labels, delimiter="\t"))
spans = sorted((float(r["Begin Time (s)"]), float(r["End Time (s)"])) for r in rows)
events = detect_events(samples, rate)
# Ordered one-to-one onset matching within 250 ms.
remaining = list(events)
hits = 0
for start, end in spans:
    while remaining and remaining[0].start_s < start - 0.25:
        remaining.pop(0)
    if remaining and remaining[0].start_s <= start + 0.25:
        hits += 1
        remaining.pop(0)
print(f"{hits}/{len(spans)} matched, {len(events)} detections, "
      f"{(len(events)-hits)*60/17:.2f} unmatched per minute")
for start in (0, 5):
    assert all(end <= start or begin >= start + 1 for begin, end in spans)
    count = len(detect_events(samples[start*rate:(start+1)*rate], rate))
    print(f"{start}-{start+1}s background: {count} detections")
PY
```
