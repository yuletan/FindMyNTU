# FindMyNTU: reference dataset pipeline

Turns NTU (Singapore) campus videos into clean, labelled reference frames, so that a later search system can find a campus spot from a phone photo or a vague description. This repo covers the dataset and a local photo page that uses it. How it was built, and why: `docs/process.md`.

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

## Private Photo Dataset

The top 150 NTU places by number of ratings, each with at least 3 photos and up to 100 photos (JPEG, longest side 1024 px), built locally: places in `outputs/private_photo_dataset_places.csv`, photo manifest in `outputs/private_photo_dataset_photos.csv` (not in this repo, because it links to other people's photos), images under `data/private_photo_dataset/images/`. A local reference set only: the photos belong to their uploaders, so keep them out of git (`data/` is ignored) and do not redistribute them. The photo manifest flags photos posted with a review (`is_review_photo`), and records each photo's source and date.

Labels come from the folders, in `labels/private_photos.yaml`, with exceptions for photos that show something else. To rebuild (about an hour on a CPU, mostly the first step):

```
.venv/Scripts/python -X utf8 scripts/embed_images.py      # describe every image; rerunning skips finished ones
.venv/Scripts/python -X utf8 scripts/measure_photos.py    # photo type, blur, people
.venv/Scripts/python -X utf8 scripts/label_photos.py      # label, filter, split; writes data/work/training_manifest.csv
.venv/Scripts/python -X utf8 scripts/recheck_frames.py    # compare the video labels with the photos
.venv/Scripts/python -X utf8 scripts/check_retrieval.py   # place the held-back photos
```

In `training_manifest.csv`, train only on rows where `use` is `train`. Results: `outputs/reports/private_photo_labelling.txt`.

The next data direction is coverage of under-covered places with recent, diverse photos. See `docs/place_coverage.md`; rebuild its report with `scripts/evaluate_reference_scaling.py`.

## Photo page

Choose, drop or paste a photo and see the three closest NTU places, with matching photos and scores. By default only this computer can open it. Nothing is trained: it compares the photo with the `train` images. Build the private photo dataset first.

```
.venv/Scripts/python -X utf8 scripts/serve.py            # then open http://127.0.0.1:8000
.venv/Scripts/python -X utf8 scripts/fetch_non_ntu.py    # 2,000 non-NTU photos from Places365, for the test below
.venv/Scripts/python -X utf8 scripts/check_cutoff.py     # writes outputs/reports/cutoff_check.txt
```

To show it to a friend, run `scripts/serve.py --share` (needs `cloudflared`). It prints a temporary public link and a password, both new on every start. The NTU photos are never sent in this mode. Ctrl+C turns the link off.

The answer is confident, not sure, or probably not in NTU. The cutoffs are under `matching` in `config.yaml`. Put your own non-NTU photos in `data/non_ntu/own/` to test them too.

The page also reads the text in the photo and shows it. Room codes and building names are strong clues, shop names are weak hints, and direction signs are not used. How often the page is right and how fast it is: `docs/benchmark.md`.

There are two versions, chosen with `version` under `matching` in `config.yaml`. `v2` is the default. `v2.1` also splits collages and takes a second look at small details, but is slower and not clearly better on normal photos. Run `scripts/embed_squares.py` once before using it (2.3 GB, stays local).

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
| `web/` | The photo page and its password page, served by `scripts/serve.py` |
| `docs/process.md` | Every step, the reason for it, what was tried and dropped, and a change log |
| `docs/place_coverage.md` | Which places need more photos |
| `docs/benchmark.md` | What the photo page benchmark measures, and its results |
| `outputs/benchmarks/` | Benchmark data, without photo names |
| `docs/training.md` | How to train the place classifier on Kaggle and compare it with the page |
| `docs/place_coverage.md` | Reference scaling results, priority places and how to collect recent photos |
| `kaggle/train_classifier.ipynb` | The Kaggle notebook |
| `outputs/` | Manifest, segments and gate reports |
| `outputs/private_photo_dataset_places.csv`, `outputs/private_photo_dataset_photos.csv` | Private Photo Dataset: top 150 places by ratings (at least 3 photos each), and their photo manifest (local only) |
| `outputs/place_coverage.csv` | Per-place photo/frame counts, recent-photo counts, accuracy and collection priority |
| `outputs/reports/reference_scaling.txt`, `outputs/reports/reference_scaling_curves.csv` | Reference scaling test tables and curves |
