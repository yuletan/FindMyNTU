# Place coverage: where to add photos, and how to find recent ones

The next data direction is **coverage**: add recent, diverse photos for under-covered places and missing sub-venues. The scaling test shows that more duplicate video frames, or more photos of already strong places such as Gaia, are not the bottleneck.

All numbers here come from the current local data, split and embeddings. Run `scripts/evaluate_reference_scaling.py` to rebuild them.

## What was tested

- References are the `train` rows of `data/work/training_manifest.csv` (2,868 images in 71 places).
- Queries are the clean held-back photos (423) and video 17 frames (240), 663 queries in 60 places. The 141 `review` photos and 146 unlabelled images are excluded because their labels are not confirmed.
- Retrieval is nearest neighbour in MegaLoc embeddings, top-1 place accuracy. This measures the reference set, not the Kaggle classifier.
- Global tests sample references per place over 50 draws. Per-place curves sample only the target place and keep all other places full; mean over 200 draws, with the full reference count evaluated once.
- A per-place query count can be small (Crescent Hall has 4 held-back photos), so treat small-place percentages as noisy.

## Findings

| Reference set | Refs | Held-back photos | Video 17 |
|---|---:|---:|---:|
| All train references | 2,868 | 76.8% | 84.2% |
| Photos only | 1,415 | 77.1% | 76.3% |
| Frames only | 1,453 | 22.9% | 63.3% |
| All photos + max 100 frames/place | 1,847 | 77.0% | 83.5% |

- **Photos drive photo queries.** Removing every photo drops held-back photos to 22.9%, even with all 1,453 video frames kept. Frames add almost nothing to photo-query accuracy.
- **Frames mainly help video queries, with a cap.** Keeping all photos and capping frames at 75–100 per place keeps the video-17 score at 83.3–83.5% (against 84.2% with all frames) while removing about 1,000 redundant frames. Gaia alone has 732 of the 1,453 frames.
- **Sparse photos are the weak end.** Held-back accuracy by number of train photos for that place: 1–5 photos 50.0% (4 queries), 6–10 43.6% (55), 11–20 68.6% (35), 21–30 62.2% (37), 31–50 82.3% (96), 51–100 88.7% (115), 101+ 87.7% (81). Those small bins have few queries, but the direction is consistent.
- **Places need different actions.**

| Place | Train photos | Train frames | Held-back photos (correct) | Reading |
|---|---:|---:|---:|---|
| Gaia | 50 | 732 | 16 (16), 100% | Saturated. Do not add more frames; new photos are optional. |
| North Spine | 246 | 289 | 81 (71), 87.7% | Still improves with photos: 100 photos gives 68.6%, 246 gives 86.4%. Frames alone plateau near 39.5%. |
| South Spine | 49 | 198 | 16 (9), 56.2% | Under-covered. Photos alone: 49 gives 56.2%; frames alone give 18.8% on photo queries. |
| The Hive | 76 | 202 | 25 (19), 76.0% | Diminishing returns: 100 mixed refs gives 70.9/81.7% (photo/frame queries), full 278 gives 76.0/85.1%. |
| North Hill | 80 | 0 | 26 (23), 88.5% | 50 photos gives 84.3%; 80 gives 88.5%. No frames needed. |
| The Arc | 31 | 0 | 10 (9), 90.0% | 20 photos gives 78.8%; 30 gives 89.4%. |

- **Errors point to sub-venues and aliases, not only missing building photos.**
  - 7 of 16 South Spine misses are predicted as North Spine. In the folder view, Luckin Coffee (`103_luckin_coffee_ntu_south_spine`) has 1 train photo and misses 4 of 6 held-back photos; Fine Food misses 3 of 9.
  - 6 of 9 Nanyang Lake misses are predicted as Yunnan Garden.
  - All 4 Crescent Hall misses are predicted as Pioneer Hall/Hall 15.
  - Hive misses concentrate in the UOB Innovation Hub (5 of 22) and Library Outpost sub-folders.
  - A handful of places have no reference images at all: `cceb`, `hall_1`, `hall_2`, `simtech`, `tan_chin_tuan_lt`. `bus_stop_academic_bldg_sth` and `cavr` have frames only and no photo references.

## Recency of current photos

All 1,415 train photos have a `posted_date` from the private photo manifest.

| Period | Train photos |
|---|---:|
| 2015–2019 | 347 (24.5%) |
| 2020 | 132 |
| 2021 | 136 |
| 2022 | 139 |
| 2023 | 203 |
| 2024 | 109 |
| 2025 | 157 |
| 2026 | 192 |
| **2025–2026 total** | **349 (24.7%)** |

For current training photos, “recent” means posted in 2025–2026 (the last 1–2 years from January 2027). 21 places have photo references but none posted in 2025–2026:

`adm, asian_school_environment, atmri, bus_stop_hall_2, canteen_14, canteen_16, canteen_4, cee, eee, graduate_hall_2, hall_11, hall_12, hall_14, hall_16, hall_3, hall_5, hall_8, learning_vision, lwn_library, maple_residences, rtp`

Some other places have only a few recent photos despite having more total photos: Nanyang Lake 3 of 30, Crescent Hall 1 of 14, SBS 3 of 21, The Hive 30 of 76. `posted_date` is an upload date, not proof of when the photo was taken: someone can upload an old photo today. Prefer recent posts and check the image for current signage/renovation state; use EXIF or sources with capture dates where possible.

**Collection target:** start with 20–40 distinct recent photos for the worst places, and 50–100 for large or error-heavy places such as South Spine. Cover different sub-venues, times of day and angles rather than many near-duplicate photos of one stall or facade. Keep existing validated references for now; replace old ones only after testing that accuracy does not fall.

## Priority targets

`outputs/place_coverage.csv` lists all 76 places with counts, held-back accuracy, recent-photo counts and a priority:

- **P0 (7 places): no photo references.** Frames only: `bus_stop_academic_bldg_sth`, `cavr`. No images at all: `cceb`, `hall_1`, `hall_2`, `simtech`, `tan_chin_tuan_lt`.
- **P1 (55 places): fewer than 20 photos, or held-back accuracy below 70% with at least 4 queries.** The top error places are:

| Place | Photos / frames | Posted 2025–26 | Held-back photos (correct) | Suggested action |
|---|---:|---:|---:|---|
| `south_spine` | 49 / 198 | 27 | 16 (9) | Add sub-venue photos, especially Luckin Coffee and Fine Food; photos still well below saturation. |
| `nanyang_lake` | 30 / 0 | 3 | 9 (3) | Collect distinct lake views that are not confusable with Yunnan Garden. |
| `crescent_hall` | 14 / 0 | 1 | 4 (0) | Add recent exterior/interior views and signage; current refs are old. |
| `sbs` | 21 / 0 | 3 | 7 (3) | Add recent photos of entrances, blocks and interiors. |
| `nanyang_executive_centre` | 37 / 0 | 12 | 12 (8) | Add distinctive interior/exterior views; misses go to Graduate Hall 2. |
| `hall_6` | 15 / 0 | 1 | 4 (2) | Top up recent photos and hall-specific signage. |
| `ntuitive` | 16 / 0 | 2 | 5 (3) | Top up recent photos. |
| `bus_stop_hall_2` | 6 / 0 | 0 | 2 (0) | Refresh with recent stop/shelter photos. |
| `hall_14`, `hall_15`, `hall_16` | 6–7 / 0 | 0–1 | 2 (0) each | Refresh with recent hall entrance and block views. |
| `cee`, `eee`, `spms`, `wkwsci` | 7–8 / 0 | 0–3 | 2 (0) each | Top up recent school/building photos. |

- **P1 sparse places with no held-back queries yet** are still worth filling because they have almost no references: `hall_7` (1 photo), `canteen_1` (2), `cceb_nanyang_link` (3), `lee_kong_chian_lt` (3), `rsis` (3), `man_le_restaurant` (4), `nanyang_musollah` (4), `mse` (5), `atmri` (5), and the 6–10-photo halls/canteens.
- **P2 (7 places): 20–49 photos.** Includes `canteen_2`, `nanyang_crescent_halls`, `pioneer_hall`, `nie`, `the_arc`, `nanyang_auditorium`, `chinese_heritage_centre`.
- **P3 (7 places): 50+ photos.** Gaia and North Spine do not need more frames; Hive only needs new views/sub-venues. `adm` has 75 photos but none posted in 2025–26, so add a small recent refresh if possible.

## How to find recent photos of lesser-known places

### 1. Google Maps and business listings (first choice)

This matches the existing dataset and has upload dates.

- Search the exact place in Google Maps plus its aliases (from `places.yaml`): for example `The Hive / UOB Innovation Hub / LHS`, `Gaia / Wee Cho Yaw Plaza / ABS`. Use both old and new names.
- For large spines and buildings, search **sub-venues** instead of the building name: cafes, food stalls, canteens, labs, lecture theatres, clinics, offices and halls have their own listings and reviewers post dated photos there. Map the photo folder to the parent place, as the existing dataset does.
- Open the place's photo gallery and reviews sorted by newest; collect photos posted in 2025–2026. Review photos often show signage, entrances and interiors and carry `is_review_photo` and `posted_date` in the existing manifest. Exterior shots alone are not enough for indoor photo queries.
- Use block/room codes from `places.yaml` (`LHS`, `ABS`, `SS2`, `NS1`, etc.) and exact venue names in search. Many student photos show room signs or notice boards rather than the official building name.
- The collector that originally built `data/private_photo_dataset/photos/*.json` is not in this repo. Re-use that external workflow if available, or collect a small batch manually into the same folder/manifest format; keep photos and URLs local.

### 2. Official NTU pages and accounts

- NTU news, school/department contact and news pages, hall and research-centre pages, NTU Open House/campus-tour pages (2026/2027), and official YouTube/Instagram/Facebook/LinkedIn accounts.
- Check the page or post date. Recent news and event photos are good for renamed buildings, façades, entrances and signage; they rarely cover small interiors or old halls.
- Avoid old stock renders and photos dominated by portraits or groups of people. Verify the photo actually shows the place, not a nearby landmark.

### 3. Recent campus videos and short posts

- YouTube: filter by upload date or use `yt-dlp --dateafter 20250101`; check `upload_date` in metadata. Sources: NTU official, Open House, orientation, convocation, student vlogs, walking tours, club/event videos.
- TikTok, Instagram Reels, Xiaohongshu and Douyin: search location tags and current building names; recent student posts often show obscure canteens, halls and study spots. Use these to discover current visual details and leads. Do not scrape logged-in or private content.
- Use videos mostly as **video/frame references** (cap around 75–100 frames per place) and to see what changed; they are weak substitutes for photo references.

### 4. Date-filtered image/web search

- Google Images → Tools → Time → past year or custom range 1 Jan 2025 to today. Google web supports `after:2025-01-01` and `site:` operators. Bing Images also has a date filter; Baidu/Xiaohongshu can be searched with Chinese names plus `2025` or `2026`.
- Minimal query recipe: `"<place name>" "<alias>" "<block/room code>" 2025..2026`; add Chinese aliases where present (e.g. `南大湖`, `南洋湖`, `陈振传讲堂`). Search specific sub-venues and “near” landmarks too.
- Earlier bulk Bing/Baidu scraping was noisy: 702 of 997 candidates were the wrong place. Use these engines manually for leads, then open and verify the source page and its date.

### 5. Geotagged photo archives and maps

- **Mapillary:** query images around the place's coordinates and keep `captured_at` in 2025–2026; check each image licence (often CC-BY-SA). Strong for paths, roads and building exteriors, weak for interiors.
- **Google Street View:** capture dates are shown in the UI; keep only recent coverage and follow Google's terms. Use for entrances, blocks and surroundings, not indoor spaces.
- **Wikimedia Commons / Flickr:** use geosearch or bbox plus upload-date filters (Flickr API `min_upload_date`), and keep only free licences. Recent coverage of small NTU rooms is sparse, but renamed buildings and campus landmarks sometimes have new photos.

### 6. Direct capture or current students (best for obscure interiors)

- A phone photo walk covers small halls, labs, lecture theatres and canteens better than any search engine: 20–40 photos per place covering entrance, signs, corridor, interior and distinctive details from several angles and times of day.
- Get consent before photographing people and avoid restricted areas. Your own photos are the cleanest for recency and rights. Keeping photos local (`data/`) and out of git is required either way.

## Recency and quality rules

- **Prefer posted/captured in 2025–2026.** Use 2024 only if nothing newer exists and the scene is unchanged. Reject clearly pre-renovation or pre-renaming photos even if uploaded recently. For rename-sensitive places (The Hive → UOB Innovation Hub, Gaia → Wee Cho Yaw Plaza), use current signage as a check.
- **Check capture date when available.** Google Maps `posted_date` is an upload date; Mapillary `captured_at` and Street View capture dates are stronger. Record `source`, `posted_date`/`captured_at`, `is_review_photo` and the original URL in the local manifest.
- **Skip low-value photos:** food close-ups, menus, receipts, screenshots, heavy collages, faces, night blur and near-duplicates. Run existing measure/filter steps and pHash deduplication before adding any batch.
- **Label sub-venues to the parent place**, but verify ambiguous cases (South Spine vs North Spine; Nanyang Lake vs Yunnan Garden). Keep the existing split frozen; run `scripts/check_retrieval.py` or this scaling test on an evaluation copy before merging a new batch.
- **Add in batches and measure.** Start with the P0/P1 places, add recent photos, re-run the holdout check, and stop when a place's marginal gain flattens. Do not tune thresholds on the held-back photos.

## Reproduce

```
.venv/Scripts/python -X utf8 scripts/evaluate_reference_scaling.py
```

Inputs: `data/work/training_manifest.csv`, `data/work/emb_place.npz`, `outputs/private_photo_dataset_photos.csv`, `places.yaml`.

Outputs:

- `outputs/reports/reference_scaling.txt` — all tables and global/per-place curves.
- `outputs/reports/reference_scaling_curves.csv` — curve data.
- `outputs/place_coverage.csv` — one row per place: reference counts, 2025–2026 vs pre-2020 photo counts, held-back/video17 accuracy, priority and suggested action.
