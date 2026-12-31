# FindMyNTU: reference dataset pipeline

Turns NTU (Singapore) campus videos into clean, labelled reference frames, so that a later search system can find a campus spot from a phone photo or a vague description. This repo covers the dataset only.

**Status:** Gate 2 (place labels, dry run on 4 videos) is waiting for review. Gate 1 (filtering) is approved.

Videos, frames and transcripts are never committed. The repo holds code, config, the place list and manifests.

## Setup

Needs Python 3.13 and FFmpeg on PATH. No GPU needed.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
git config core.hooksPath .githooks
.venv/Scripts/python -X utf8 scripts/check_setup.py
.venv/Scripts/python -X utf8 -m pytest
```

Put the source videos in `raw_videos/`, named `NN - <title> [<id>].<ext>`. `check_setup.py` lists anything missing, including two small detector models to download into `data/models/`.

## Run

```
.venv/Scripts/python -X utf8 scripts/filter_frames.py    # extract, measure and filter the dry-run videos
.venv/Scripts/python -X utf8 scripts/gate1_report.py     # outputs/reports/gate1_filtering.txt and local contact sheets
.venv/Scripts/python -X utf8 scripts/ocr_frames.py       # optional: read signs, to help when writing labels/NN.yaml
.venv/Scripts/python -X utf8 scripts/label_frames.py     # apply labels/NN.yaml, write both manifests and folder views
.venv/Scripts/python -X utf8 scripts/gate2_report.py     # outputs/reports/gate2_labelling.txt
```

After changing how a frame is measured, delete `data/work/NN_measures.csv` first. Changes in `config.yaml` need no deletion, except `person_score_min`.

## Two label sets

| Set | Manifest | Images (local only) |
|---|---|---|
| Kept frames only | `outputs/metadata_manifest.csv` | `data/labeled_ntu_dataset/` |
| Kept and rejected frames | `outputs/metadata_manifest_all.csv` | `data/labeled_ntu_dataset_all/` |

The second set contains the whole first set, with the same labels. `reject_reason` is empty for a kept frame. To compare the two, train once on each and test both on the same kept frames where `split` is `test`. The split is by video.

The folders are rebuilt from the manifests on every run. Fix a label in `labels/NN.yaml`, or set `human_verified` to `True` in the manifest row; never move files by hand.

## Files

| File | Purpose |
|---|---|
| `ntu_data_labeller_ai_prompt_pipeline_spec.md` | The full spec. It wins over the other docs. |
| `config.yaml` | All thresholds |
| `places.yaml` | Allowed place labels |
| `videos.yaml` | Per-video settings: layout, language, parts to skip |
| `labels/` | Reviewed timeline of each video: place, zone, level and the evidence for each stretch |
| `labels/route_points.yaml` | Points each video proves, used by the map check, and what it found |
| `maps/ntu_osm.json` | Campus buildings and paths, (c) OpenStreetMap contributors, ODbL |
| `src/pipeline/` | Extraction, filtering, labelling rules, manifest, place list, room codes, sanity checks |
| `outputs/` | Manifest, segments and gate reports |
