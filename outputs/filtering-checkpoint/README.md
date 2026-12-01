# Filtering checkpoint and validation

The C106a inventory contains **1,051 recordings in 3,139 MCAP chunks** totaling **180.15 GB (167.78 GiB)**. The saved run covers 18 recordings from all five UMI devices. The remaining 1,033 recordings account for **178.38 GB (166.13 GiB)** of source MCAPs. The run is stopped at this checkpoint. Speech identified 10 possible bottle tasks and left eight task names unclear. All 18 received the same full-duration wrist-position filter.

| Completed hand-position samples | Count |
| --- | ---: |
| Kept their recorded XYZ | 167,296 |
| Interpolated | 26 |
| Withheld for review | 11,622 |

Three recordings had all positions kept. Fourteen contained withheld positions and one contained both an interpolation and withheld positions. The 26 estimates belong to one left-wrist event in the original bottle demo. Two recordings have a sensor-alignment warning and only a pose export. [Per-recording results](per-recording.csv) · [Export integrity checks](verified-exports.csv)

## Review the pilot

1. Download [the seven blinded five-second clips](Blinded%20wrist%20clips.zip). The ZIP includes both wrist views, microphone audio and a blank review sheet. Before opening the key, record the task, affected hand, time, and whether you see continuous motion, a hold, a tracking inconsistency, or insufficient evidence. Wrist video can corroborate visible movement. It cannot establish the exact 3D path through a dropout.
2. Compare independent judgments with the [answer key](answer-key.csv) and the raw and filtered XYZ traces. Record missed jumps, genuine fast movements the filter flagged, and repairs that conflict with visible motion. Include kept intervals and unclear task labels in the comparison.
3. Check reconstruction error on recordings held out from threshold tuning. Hide known positions, inject jumps or freezes, and measure the recovered XYZ against the original trajectory in millimeters. Report how many faults were repaired, withheld, or missed, alongside the error on accepted repairs. Agree on an acceptable error with the team before evaluating a fresh sample.

On two additional bottle recordings, the pilot repaired 366 of 372 injected spikes and 3 of 29 injected freezes. It flagged the other six spikes and 26 freezes. The worst accepted errors were 0.76 mm or less for spikes and 2.33 mm or less for freezes. These trials cover two recordings on one device. Repeat the comparison across devices and task types, ideally including recordings nobody used to set thresholds. [First held-out trial](bottle-pilot/UMI005_20261121T224105Z/validation.json) · [Second held-out trial](bottle-pilot/UMI005_20261121T224219Z/validation.json)

[Watch the labeled bottle trials](bottle-pilot/) or extract [the saved checkpoint](filtered-sessions.zip) and open `report.html` locally. Each completed recording has its own `audit.json`, `poses.csv`, and `segments.csv`.

## Run from the checkpoint

From the repository root, extract the ZIP **once into a new output directory**. This places the completed session folders where the runner can reuse them. The [MCAP inventory](mcap-inventory.json) pins the bucket objects to their recorded generations. For cloud access use a Google Cloud CLI account that can read the class bucket.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy 'mcap>=1,<2' 'protobuf>=4,<7' google-crc32c faster-whisper 'av==14.2.0' Pillow imageio-ffmpeg matplotlib
unzip -q outputs/filtering-checkpoint/filtered-sessions.zip -d ~/umi-all-sessions
```

Recent PyAV releases (19.0.2 was tested) reject an argument that faster-whisper passes when decoding audio, which makes every session report `audio_error`; keep `av` at 14.2.0. If downloads fail with `CERTIFICATE_VERIFY_FAILED` (common with the python.org installer on macOS), point Python at the certifi bundle before running the cohort command:

```bash
.venv/bin/python -m pip install certifi
export SSL_CERT_FILE="$(.venv/bin/python -c 'import certifi; print(certifi.where())')"
```

Set `UMI_ASR_MODEL` to a local faster-whisper model directory. If you need a compatible English speech model, this example downloads one into your cache.

```bash
export UMI_ASR_MODEL="$HOME/.cache/umi-whisper-base"
.venv/bin/python -c 'import os; from faster_whisper.utils import download_model; download_model("base", output_dir=os.environ["UMI_ASR_MODEL"])'
```

The following command starts the remaining work. Rerun it with the same output directory to resume.

```bash
.venv/bin/python work/bottle-quality/filter_cohort.py outputs/filtering-checkpoint/mcap-inventory.json --bucket gradient-umi-gripper-data --model "$UMI_ASR_MODEL" --out ~/umi-all-sessions
```

After the run, check the per-recording coverage, verify the saved samples and generate a blinded review pack. The sampler selects across devices and includes kept, interpolated and withheld intervals, along with candidate and unclear task labels when present.

```bash
.venv/bin/python work/bottle-quality/report_dataset.py ~/umi-all-sessions
.venv/bin/python work/bottle-quality/verify_filtered.py ~/umi-all-sessions --out ~/umi-all-sessions/verified-exports.csv
.venv/bin/python work/bottle-quality/sample_review.py ~/umi-all-sessions ~/umi-review --per-group 4 --seed 106
.venv/bin/python work/bottle-quality/review_panels.py ~/umi-review ~/umi-all-sessions ~/umi-review/panels
```

Then build the categorized summary with `work/bottle-quality/categorize_cohort.py ~/umi-all-sessions outputs/full-cohort`. The completed run is published in [outputs/full-cohort](../full-cohort/README.md).

Report the number of sessions processed, failed, and pending. Count disputed or unjudgeable cases separately during human review. Keep the original observations and the timestamps of every decision alongside the filtered trajectory.
