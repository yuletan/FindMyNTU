# Photo page benchmark

Why each version was made and what was decided: [process.md](process.md).

Shows how often the photo page names the right NTU place, how well it turns away photos taken elsewhere, and how long one photo takes. Run it before and after a change to see what the change did.

```
.venv/Scripts/python -X utf8 scripts/benchmark.py NAME [v2|v2.1]    # e.g. v3; about 25 minutes, v2.1 about 2 hours. Close other heavy programs first
```

The second word picks the version; without it, the one in `config.yaml` is tested. If the run is stopped, the same command continues after the last finished photo.

It calls the same function as the page, one photo at a time. Time runs from the bytes of the image file to the finished answer, without upload or display. Each photo is answered twice, by the photo match alone and with the text in the photo (OCR), taking turns to go first.

## Photos

| Set | Photos | What it is |
|---|---|---|
| `ntu_held_back` | 423 (424 before the label correction) | Private photos kept out of the reference images. Photos of the same scene never sit on both sides |
| `ntu_video_17` | 240 | Frames of video 17, which is not used as a reference at all |
| `non_ntu_lookalike` | 500 | Places365 photos of campuses, libraries, malls and similar |
| `non_ntu_other` | 500 | Places365 photos of other places |

The rules and settings were chosen on other photos: the reference images and a separate 1,000 non-NTU photos.

## Measures

- **First right**, **top 3 right**: the correct place is first, or among the three shown.
- **Confident**, **not sure**, **not NTU**: share of photos that got each answer. For non-NTU photos, "not NTU" is the right answer and "confident" is the worst one.
- **Confident and right**: of the confident answers, how many were correct.
- **Median**, **95%**: half, or 95%, of the photos were answered within this time.

## Results of v1 and v2, 31 December 2026

v1 is the page before it could read text. v2 ran both ways on the same photos. The photo-only accuracy in v2 is the same as v1.

| Set | Mode | First right | Top 3 right | Confident | Not sure | Not NTU | Confident and right | Median |
|---|---|---|---|---|---|---|---|---|
| NTU held back (424) | photo only | 76.9% | 88.0% | 57.5% | 33.0% | 9.4% | 93.9% | 0.32 s |
| | with text | **78.3%** | **88.4%** | 58.3% | 32.8% | 9.0% | 93.9% | 0.40 s |
| NTU video 17 (240) | photo only | 84.2% | 88.8% | 50.0% | 42.1% | 7.9% | 99.2% | 0.32 s |
| | with text | **85.8%** | **90.4%** | 51.7% | 40.8% | 7.5% | 99.2% | 0.49 s |
| Non-NTU lookalike (500) | photo only | | | 0.2% | 18.4% | 81.4% | | 0.32 s |
| | with text | | | 0.2% | 18.4% | 81.4% | | 0.38 s |
| Non-NTU other (500) | photo only | | | 0.2% | 9.6% | 90.2% | | 0.32 s |
| | with text | | | 0.2% | 9.6% | 90.2% | | 0.39 s |

- Text corrected the first place in 10 of 664 NTU photos and spoiled none. Confident mistakes stayed at 16.
- Only 48 of the 664 had a room code or building name that could be used. When one was there, the first place was right in 47.
- No answer changed for the 1,000 non-NTU photos.

## Results of v2.1, 1 January 2027

`v2_relabelled` is v2 measured again after labels were corrected (9 images moved from The Hive to the College of Humanities building, one test photo became a reference image). Compare v2.1 with that row. With text:

| Set | Version | First right | Top 3 right | Confident | Not sure | Not NTU | Confident and right |
|---|---|---|---|---|---|---|---|
| NTU held back (423) | v2_relabelled | 78.3% | 88.4% | 58.2% | 32.9% | 9.0% | 93.9% |
| | v2.1 | 78.7% | 89.4% | 62.2% | 35.0% | 2.8% | 93.9% |
| NTU video 17 (240) | v2_relabelled | 85.8% | 90.4% | 51.7% | 40.8% | 7.5% | 99.2% |
| | v2.1 | 85.0% | 90.4% | 57.1% | 31.3% | 11.7% | 99.3% |
| Non-NTU (1,000) | v2_relabelled | | | 0.2% | 14.0% | 85.8% | |
| | v2.1 | | | 0.2% | 15.2% | 84.6% | |

- First place right, v2.1 against v2: +0.5 points on the held-back photos (95% range -1.8 to +2.7) and -0.8 on video 17 (-4.7 to +2.7). That is no clear difference.
- Confident mistakes: 17 in v2.1 and 16 in v2, among 663 photos.
- Non-NTU photos: slightly worse. v2.1 turned away 846 of 1,000 and v2 858. The loss is in the look-alike places (78.6% against 81.4%); other scenes are about equal (90.6% against 90.2%). The same 2 photos were answered with confidence by both.
- Median time of v2.1 is 0.7 s on the held-back photos, 1.0 s on video 17 and 4.1 s on the non-NTU photos, because a photo is checked in parts before it is turned away. Part of the run was on battery power, which slows the processor, so these times are rough.

## How text is used

| Text | Effect |
|---|---|
| Room code or building name | Strong: adds 0.15 to the photo score of that place. Can turn "not NTU" into "not sure" |
| Shop name, lecture theatre number, or a short name of up to three letters such as NIE | Weak: adds 0.02, for the order only. These exist in more than one building |
| Text beside an arrow, after words such as "to" or "next to", or several unrelated places in one photo | Not used, but shown |

An answer is confident only if the photo match and the text agree on the first place. Settings are under `matching` in `config.yaml`; rules are in `src/pipeline/text_evidence.py`.

## Limits

- **Slow moments:** in v2, about 1 photo in 10 took 2 seconds longer, with and without text, so the 95% times are about 2.4 to 2.6 s. In v1 they were 0.32 to 0.51 s. The delay also appeared in a test where OCR was never loaded, so OCR does not cause it; the cause was not found. Compare the medians.
- Some labels of video 17 were made by reading its signs, so the gain from text there is partly circular. The held-back photos are the fairer test.
- The gains are small counts: 6 photos in the held-back set and 4 in video 17, where neighbouring frames show the same sign.
- Labels of private photos come from their folders and may contain mistakes.

## Files

| File | Content |
|---|---|
| `outputs/benchmarks/v1.json` | Photo match alone, before text was added |
| `outputs/benchmarks/v2.csv` | The full comparison table |
| `outputs/benchmarks/v2.json` | The same, with settings and the number of changed answers |
| `outputs/benchmarks/v2_relabelled.*`, `v2.1.*` | The same for v2 on the corrected labels, and for v2.1 |
| `data/work/benchmark/NAME.csv` | One row per photo with the text found. Stays local, because it names private photos |
