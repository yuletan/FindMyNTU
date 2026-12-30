# FindMyNTU: reference dataset pipeline

Turns NTU (Singapore) campus videos into clean, labelled reference frames, so that a later search system can find a campus spot from a phone photo or a vague description. This repo covers the dataset only.

**Status:** Gate 0 (setup). Extraction, filtering and labelling are not written yet.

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

## Files

| File | Purpose |
|---|---|
| `ntu_data_labeller_ai_prompt_pipeline_spec.md` | The full spec. It wins over the other docs. |
| `config.yaml` | All thresholds |
| `places.yaml` | Allowed place labels |
| `videos.yaml` | Per-video settings: layout, language, parts to skip |
| `src/pipeline/` | Manifest, place list, room codes, sanity checks |
| `outputs/` | Manifest, segments and gate reports |
