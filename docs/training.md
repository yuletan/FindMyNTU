# Train the place classifier on Kaggle

The photo page finds the most similar reference photo with MegaLoc, a network that was never trained on NTU photos. This trains that same network on your labelled photos, adds a classifier with one output per place, and compares the result with the page as it is now (v2).

## Steps

1. **Pack the photos.** Already done if `data/kaggle/findmyntu_train.zip` exists. Repeat it after changing labels.
   ```
   .venv/Scripts/python -X utf8 scripts/pack_for_kaggle.py
   ```
2. **Upload the zip** at kaggle.com > Create > New Dataset. Keep it **Private**: the photos belong to other people and must not be shared.
3. **Import the notebook:** Create > New Notebook > File > Import Notebook, and choose `kaggle/train_classifier.ipynb`. Keep it private too.
4. **Set it up:** Add Input > your dataset. Settings > Accelerator > **GPU T4 x2**. Kaggle asks for a verified phone number before it gives you a GPU.
5. **Run it:** Save Version > Save & Run All. You can close the browser meanwhile.
6. **Download** `findmyntu_classifier.zip` from the Output tab of the finished version into `data/kaggle/`.
7. **Compare.** This runs on your computer and does not change the page.
   ```
   .venv/Scripts/python -X utf8 scripts/compare_trained.py trained1
   ```

## Train on all labelled images

Once the train-only model has been judged on the held-back photos, `findmyntu_train_all.zip` and `kaggle/train_classifier_all.ipynb` train the final model on every usable labelled image from both Google Maps and YouTube:

```
.venv/Scripts/python -X utf8 scripts/pack_for_kaggle.py --all
```

The pack has 3,531 confirmed NTU images (`train` 1,414, `holdout` 424, `test` 240) plus the 141 `review` photos, and both 1,000-photo non-NTU sets. The 146 unlabelled images and the rejected or unusable images are left out. Upload it as a new private dataset, import the notebook, set **GPU T4 x2** and run Save & Run All. Download `findmyntu_classifier_all.zip`.

- The review photos have guessed labels. Set `USE_REVIEW = False` at the top of the notebook to train on confirmed labels only.
- Only the non-NTU `choose` photos pick rejection cutoffs; the `test` photos are not used by the notebook.
- The final model has now seen the old held-back photos and video 17. The `ntu_held_back` and `ntu_video_17` benchmark rows are therefore no longer an unbiased test for this model; use the notebook's three-fold scene cross-validation. Keep the earlier benchmark result for the train-only model as the unbiased check.

## What is compared

| Method | How it names a place |
|---|---|
| `now` | v2: the most similar reference photo, untrained network |
| `classifier` | The trained classifier. Has no matching photo to show |
| `trained match` | The most similar reference photo, trained network. Can still show matching photos |
| `now, new cutoffs` | The untrained network with cutoffs picked like those of the trained methods. Compare the confident answers with this row, because new cutoffs alone make more answers confident |

All answer the photos described in `docs/benchmark.md`, with and without the text in the photo. None of those photos are in the train-only Kaggle package. The all-images package contains them, so it cannot be judged on this benchmark.

The trained methods give scores on another scale, so they need their own cutoffs. These are picked on the notebook's cross-validation photos, to turn away as many non-NTU photos as now and to be wrong no more often when confident. The benchmark photos play no part in this.

## When is it better?

Decided before training. Look at the held-back photos (`ntu_held_back`) with text, where v2 has the first place right in 78.3%. A trained method is better if all of these hold:

- its first place is right more often, and the whole 95% range of the change is above 0
- it has no more confident mistakes than v2, which has 15
- it turns away about as many non-NTU photos as v2: 81.4% of the lookalikes and 90.2% of the others

If the range includes 0, the photos cannot show a difference. After several training runs, the best one looks a little better than it is, because the same photos judged them all.

## Limits

- 71 places are very unevenly covered: Gaia has 782 images, half of the places have 9 or fewer, and Hall 7 has one. Training can help places with many photos and hurt those with few.
- The notebook's own table is only a first look. Its video frames are too easy, because neighbouring stretches of a video look alike.
- A new place needs a new training run for `classifier`. `now` and `trained match` only need its photos.

## Results: trained1, 1 January 2027

Kaggle T4, 52 minutes, 10 passes over the photos, last 4 of 12 blocks trained. The full settings are in `classifier.json` inside the downloaded zip.

Cross-validation on training scenes the model had not seen (three rounds). The held-back comparison is recorded separately in `outputs/benchmarks/trained1.json` and `.csv`.

| Method | Photos (1,413): first right | Top 3 right | Video frames (1,430): first right | Top 3 right |
|---|---|---|---|---|
| `now` | 69.7% | 80.4% | 88.0% | 94.8% |
| `classifier` | 68.2% | 80.3% | 90.0% | 96.9% |
| `trained match` | **72.2%** | **82.7%** | 89.3% | 95.7% |

Right on training crops: 94% to 96% after the first pass and 99.8% or more after the last, so the network had nearly memorised the photos.

First place right by number of images the place has (photos only):

| Images of the place | Photos tested | `now` | `trained match` |
|---|---|---|---|
| 1 to 5 | 34 | 52.9% | 50.0% |
| 6 to 20 | 359 | 40.7% | 42.1% |
| 21 to 100 | 597 | 76.9% | 79.2% |
| over 100 | 423 | 85.6% | 89.6% |

Where the correct place was when the first place was wrong:

| Correct place | `now` (428 wrong) | `trained match` (393 wrong) |
|---|---|---|
| second or third | 151 | 148 |
| fourth to tenth | 91 | 77 |
| lower | 186 | 168 |

- With the present cutoff, `now` calls 194 of the 1,413 NTU photos "not NTU". In 42 of them its first place was correct.
- Most common mix-ups of `now` (correct place, answer given): Nanyang Lake and Yunnan Garden 16, Pioneer Hall and Crescent Hall 10, North Spine and Canteen 2 9, Chinese Heritage Centre and Yunnan Garden 7, Crescent Hall and Pioneer Hall 7.
- Adding the scores of `now` and `trained match` together gives 72.3%, no real gain over `trained match` alone.

### Comparison with v2 on the benchmark photos

With the text in the photo. Every row, also without text: `outputs/benchmarks/trained1.csv`.

| Measure | `now` (v2) | `now, new cutoffs` | `classifier` | `trained match` |
|---|---|---|---|---|
| Held back (424): first right | 78.3% | 78.3% | 77.8% | **81.1%** |
| Held back: top 3 right | 88.4% | 88.4% | 87.5% | **89.2%** |
| Held back: confident | 58.3% | 61.6% | 31.8% | **63.2%** |
| Held back: confident mistakes | 15 | 12 | **4** | 18 |
| Held back: wrongly "not NTU" | 9.0% | 9.0% | 33.3% | **8.0%** |
| Video 17 (240): first right | **85.8%** | **85.8%** | 80.4% | 85.4% |
| Lookalikes (500) turned away | 81.4% | 81.2% | **93.6%** | 79.4% |
| Other non-NTU (500) turned away | 90.2% | 90.2% | **95.8%** | 89.0% |

Change in first place right on the held-back photos, against v2: `trained match` +2.8 points (95% range +0.2 to +5.6; 24 corrected, 12 spoiled), `classifier` -0.5 points (-3.8 to +2.7).

**Verdict by the rule above: not better overall.** `trained match` names more places correctly, but makes 18 confident mistakes against 15 and turns away slightly fewer non-NTU photos. `classifier` is not more accurate, and its cutoffs from cross-validation turned out too strict: it rejects a third of the NTU photos. The page was not changed.

## Results: all images, 1 January 2027

Kaggle T4, 46 minutes, same settings as `trained1`, but with the 141 review photos included (`USE_REVIEW = True`): 3,672 NTU images instead of 2,867. Dataset `yuletan69/findmyntu-train-all`; output downloaded to `data/kaggle/run_all/findmyntu_classifier_all.zip`. The model saw the old held-back photos and video 17, so the benchmark rows below cannot judge it fairly; only the notebook's cross-validation is reported.

| Set | `now` | `classifier` | `trained match` |
|---|---|---|---|
| Photos (1,978): first right | 75.8% | 75.1% | **77.8%** |
| Photos, confirmed only (1,837): first right | 74.1% | 73.2% | **76.2%** |
| Video frames (1,670): first right | 88.1% | 89.3% | **90.1%** |

- Scene-bootstrap 95% range for the change against `now`: `trained match` on confirmed photos +2.1 points (+0.8 to +3.4) and on frames +2.0 points (+0.6 to +3.7); `classifier` on confirmed photos -0.9 points (-2.7 to +0.9) and on frames +1.2 points (-1.2 to +3.6).
- The 141 review photos have guessed labels and are much easier: `now` is right on 98.6% of them against 74.1% of confirmed photos. They lift the overall photo score, so use the confirmed-only row.
- Video frames score higher because they are repetitive: 1,693 frames come from 101 video segments (about 17 frames each), while 1,979 photos come from 1,281 scenes (about 1.5 photos each). 98% of training frames are from four places, against 71 places for photos.

**Verdict: `trained match` is about 2 points more accurate, but `classifier` is not more accurate.** The gain is modest, and confident mistakes and non-NTU rejection were not compared on a clean benchmark because this model saw the old benchmark photos. The page was not changed.
