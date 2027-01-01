# How FindMyNTU was built, and why

FindMyNTU names the spot on the NTU campus that a photo shows. This document records each step, the reason for it, what was tried instead, and what the measurements said, including the ideas that failed.

Numbers come from the files listed under [Evidence](#evidence). Newest changes are in the [change log](#change-log).

## In short

- **Method:** the photo is compared with 2,868 labelled NTU images of 71 places. The most similar images decide the answer. Text in the photo, such as a room code, can support it.
- **Result of the default version (v2), on 423 photos it had not seen:** first guess right 78.3%, right place among the first three 88.4%. When it says "confident", it is right 93.9% of the time.
- **Photos from elsewhere:** of 1,000 non-NTU photos, 2 were answered with confidence.
- **Main lesson:** the quality and spread of the labelled photos mattered more than a more complex method. Several cleverer ideas gave little or nothing.

## How a photo is answered (v2, the default)

```mermaid
flowchart TD
    A[Photo] --> B[MegaLoc turns it into a list of 8,448 numbers]
    A --> C[OCR reads the text]
    B --> D[Compare with 2,868 labelled images]
    D --> E[Score of a place = its most similar image]
    C --> F{What kind of text?}
    F -->|Room code or building name| G[Strong clue: +0.15]
    F -->|Shop name| H[Weak clue: +0.02]
    F -->|Direction sign| I[Shown, but not used]
    E --> J[Add up and rank]
    G --> J
    H --> J
    J --> K{Cutoffs}
    K --> L[Confident]
    K --> M[Not sure: three suggestions]
    K --> N[Probably not in NTU]
```

## Stage 1: reference images from campus videos

Four of the 24 source videos were used as a dry run, with a review by the project owner after filtering and after labelling.

| Decision | Why | What we did not do, and why |
|---|---|---|
| Use walking videos | A video shows a place from many angles, and its order of scenes helps to label it | |
| Filter frames before labelling | Blurred, blank, crowded and repeated frames add work but no information. 2,921 frames became 1,755 | Did not delete rejected frames. They are kept as a second set with the reason, so the filter can be checked |
| Measure blur for each video separately | Cameras differ, and a plain wall looks "blurred" even when it is sharp | No single blur limit for all videos |
| Count a face only if a person is detected too | Of 48 frames rejected for a face, 38 had the "face" on a wall, pillar, paper or lamp | |
| Raise the duplicate distance from 8 to 18 | All 40 checked pairs that this newly merges showed the same view | |
| Label stretches of video from evidence: signs, chapters, narration | A building's look alone is easily mistaken for another's | Did not let an AI model name a place from its looks, and did not group similar pictures and name the groups |
| Carry a label at most 60 seconds, never across a cut | The camera may have moved elsewhere | Frames without evidence stay `unknown`. A wrong label is worse than none |
| Check the walking routes on a map | Two places far apart within seconds means a cut or a wrong label | The map only raises questions. Where the picture and the map disagree, the picture wins |

## Stage 2: adding photos

**Why:** the four videos cover only a few buildings, and visitors take photos that look different from video frames. Video frames alone answer 22.9% of the held-back photos correctly; photos alone answer 77.1%.

3,363 photos in 150 folders were used. Each folder is one place.

| Decision | Why | What we did not do, and why |
|---|---|---|
| Take the label from the folder, with listed exceptions | The folders were checked by the project owner | Did not trust every photo blindly: 1,300 were dropped, mostly food, menus and products |
| Keep 141 doubtful photos apart (`review`) | They show another place than their folder, or come from the folder for the whole campus | Not used until a person confirms them |
| Hold back about a fifth of the photos for testing | A system tested on photos it knows looks better than it is | |
| Keep photos of the same scene on one side of that split | Otherwise the test would contain near-copies of the reference images | No random split of single photos |
| Keep photos, videos and names of photo files out of GitHub | They belong to the people who took them, and the repository is public | |

## Stage 3: recognising a place (v1)

**MegaLoc** is a network made for recognising places. It was not trained on NTU photos for this project.

- **Why compare with photos and not train first?** Many places have fewer than 10 images, too few to learn from. Comparing works from the first photo, a new place only needs new photos, and the page can show the photos that led to the answer.
- **Why does the best single image count, and not the average of a place?** One building looks different from each side and inside. Averaging was tested and was worse.
- **Why three answers?** A forced guess is misleading. The cutoffs are 0.25 and a lead of 0.03 for "confident", and below 0.15 for "probably not in NTU".
- **How were the cutoffs chosen?** On 1,000 photos from the Places365 collection, half of them scenes that also exist on a campus. Another 1,000 were kept for testing only.
- **Why not turn away more non-NTU photos?** A stricter cutoff would also reject more real NTU photos. v1 already rejected 9.4% of them.

## Stage 4: reading text (v2)

**Why:** a room code such as `SS2-01-13` names the building when the corridor itself could be anywhere.

- **Strong, weak, ignored.** Room codes and building names are strong. Shops are weak, because chains have several branches. Direction signs are ignored, because "to The Hive" means the photo is *not* at The Hive.
- **Why RapidOCR?** It runs on the computer itself without a graphics card, so photos are not sent to another company, and it adds only about 0.1 to 0.2 seconds.
- **Result:** 10 of 664 photos corrected, none spoiled, no change for the non-NTU photos. The gain is small because only 48 photos had usable text.
- **Decision:** became the default, since it helps and did no harm.

## Stage 5: training on a graphics card (tested, not used)

**Question:** is a network trained on our photos better? The rule for "better" was written down before training: more first guesses right, no more confident mistakes, and about as many non-NTU photos turned away.

| On the held-back photos | v2 | Trained classifier | Trained matching |
|---|---|---|---|
| First guess right | 78.3% | 77.8% | **81.1%** |
| Confident mistakes | 15 | **4** | 18 |
| NTU photos wrongly turned away | 9.0% | 33.3% | **8.0%** |
| Non-NTU lookalikes turned away | 81.4% | **93.6%** | 79.4% |

- **Decision: not used.** Trained matching names more places correctly, but it makes more confident mistakes and accepts slightly more non-NTU photos, so it fails the rule. The classifier rejects a third of the real NTU photos.
- **Why it did not help more:** the network nearly memorised its training photos (99.8% right on them), and many places have very few.
- It remains the strongest candidate once there are more photos. Details: [training.md](training.md).

## Stage 6: correcting labels

The project owner noticed that photos of the College of Humanities, Arts and Social Sciences were labelled as The Hive. Nine images were moved, one photo that shows neither was set to `unknown`, and 54 entries changed in the list of all video frames. The manifests were backed up first.

**Effect on v2:** almost none (78.3% before and after), because few images were involved. It was still worth doing: a wrong reference image gives a wrong answer that looks well supported.

v1, v2 and the trained models were measured before this correction. `v2_relabelled` repeats v2 on the corrected labels, so that v2.1 is compared on equal terms.

## Stage 7: looking at details (v2.1, optional)

**Why:** the right place was often second or third, so a closer look might pick it out. All ideas were tested one by one on 1,414 development photos, and never tuned on the benchmark photos.

| Idea | First guess right | Decision |
|---|---|---|
| v2 without text, for comparison | 72.2% | |
| **Compare small squares of the two photos** | **75.1%** | Used in v2.1 |
| The same, and the squares must also line up in position | Worse than without this | Dropped |
| Learn which details are typical of each place | Worse | Dropped |
| Give rare details more weight | About the same | Dropped: no gain |
| Separate specialists for lookalike places | +0.1 points at best | Dropped: not worth the complexity |
| Add a second general image model (SigLIP) | 73.0% alone, 74.9% with the squares | Dropped: slower, no gain over the squares |
| Describe features in words and search for them | No gain | Dropped |
| Simple trained classifiers on the same numbers | Worse, or +0.7 points at best | Dropped |
| Average the photos of a place | Worse | Dropped |

v2.1 adds two things to v2:

1. **Second look.** If the photo match is not confident, the 10 closest places are compared again, in 529 small squares per photo. Confident photo matches skip this, so the second look cannot spoil them.
2. **Collages.** A collage is cut at its straight borders and each picture is matched separately. The best picture is the answer and other NTU places are listed. If the whole photo would be turned away, its nine parts are checked too.

### Did it hold up in the benchmark?

Only partly. All 663 NTU photos were tested, with text reading on:

| | Held back: v2 | Held back: v2.1 | Video 17: v2 | Video 17: v2.1 |
|---|---|---|---|---|
| First guess right | 78.3% | 78.7% | 85.8% | 85.0% |
| Right place in the first three | 88.4% | **89.4%** | 90.4% | 90.4% |
| Confident | 58.2% | **62.2%** | 51.7% | **57.1%** |
| Right when confident | 93.9% | 93.9% | 99.2% | 99.3% |
| NTU photo wrongly turned away | 9.0% | **2.8%** | **7.5%** | 11.7% |

- **First guess: no clear difference.** Held back: 12 corrected and 10 spoiled (+0.5 points, 95% range -1.8 to +2.7). Video 17: 6 corrected and 8 spoiled (-0.8 points, -4.7 to +2.7). The gain of 2.9 points on the development photos did not repeat.
- **Better:** more confident answers that are right as often as before, and far fewer held-back photos wrongly turned away.
- **Worse:** 18 held-back photos were treated as collages. v2 had 15 of them right, v2.1 has 12. More frames of video 17 are turned away.
- **A possible strength:** for places with 6 to 20 reference images, v2.1 has 54 of 90 held-back photos right and v2 has 50. This was noticed afterwards, so it is a hint and not a result.
- **Non-NTU photos:** slightly worse. v2.1 turned away 846 of 1,000 and v2 858. Both answered the same 2 with confidence, so the extra ones are "not sure".

**Decision:** v2 stays the default. v2.1 remains available for the cases below. We did not adjust v2.1 to these results, because tuning on the test photos would make the test worthless.

## Which version to use

| | v2 (default) | v2.1 (optional) |
|---|---|---|
| Use it for | Normal photos | Collages and screenshots with several pictures; a second opinion when v2 is unsure or says "not in NTU" |
| Time per photo | About 0.5 s | About the same when confident, longer for a second look, about 4 s before it turns a photo away |
| Weak point | A small NTU picture inside a collage is often missed | Can split a normal photo that has strong straight lines |

To switch, set `version` under `matching` in `config.yaml` to `v2` or `v2.1` and restart the page. v2.1 first needs `scripts/embed_squares.py` (2.3 GB on disk).

**Made-up collages, where v2.1 is meant to help** (development photos, first guess right):

| Size of the NTU picture in the collage | Without splitting | With splitting |
|---|---|---|
| A quarter | 50% | **68%** |
| A ninth | 18% | **67%** |
| Small picture laid over a large photo | 37% | No gain from splitting. The nine-part check accepts 19 of 60, and 14 of those are right |

With several NTU places in one collage, v2.1 finds about half to 60% of them: 49 of 100 places in two-place collages and 119 of 200 in four-place ones, and it names 7 and 21 wrong ones. These collages were made by a script. Real ones, with rounded corners, stickers or text, have not been tested.

**When could v2.1 become the default?**

- The collage cutter must leave normal photos alone. This can be fixed.
- More photos are needed for thin places. The second look can only choose the right place if a photo of that view exists, and 70% of the mistakes on the development photos had no similar view at all.
- It must then beat v2 by the rule from stage 5, preferably on new photos, because the present benchmark has now been looked at several times.

## What would help most now

**More photos of thin places, not a more complex method.** Using 25, 50, 75 and 100% of the scenes gave 53.5, 63.6, 68.9 and 72.2% right, and the line is still rising. Places with one to five other scenes are right about 35% of the time, and places with more than 20 about 87%. More video frames of Gaia, which is always right already, would not help. The list of places: [place_coverage.md](place_coverage.md).

**Images from web search** were tried: 997 downloaded, 48 good enough after checking. They corrected 3 of the 424 held-back photos and spoiled none. They were not added, because the gain is small and labels found by search are often wrong.

## Sharing and privacy

- The page runs on one computer. Uploaded photos are handled in memory and not saved.
- A temporary public link is possible. It needs a password that changes at each start, and the matching NTU photos are hidden, because they belong to other people.

## Known limits

- The photo benchmark has 423 photos and some places have only a few, so differences of one or two points may be chance. The 95% ranges are given where versions are compared.
- Labels come from folders, signs and narration. Some may still be wrong, as The Hive showed.
- Only four of the 24 videos are labelled. Five of the 76 listed places have no image.
- Some places look alike or overlap: Yunnan Garden and Nanyang Lake, Crescent Hall and Pioneer Hall, North Spine and South Spine.
- The photos date from 2015 to 2026. Renovated places may look different now.

## Use of AI tools

The code, the first version of the labels and the documents were written with an AI coding assistant (Claude). The project owner set the goals, provided the photo folders and confirmed them as labels, approved or corrected the filter settings and video labels, and found the Hive mistake. Settings that still await approval are marked in `config.yaml`.

## Evidence

| Topic | File |
|---|---|
| Filtering and video labels | `outputs/reports/gate1_filtering.txt`, `gate2_labelling.txt`, `map_check.txt` |
| Photo labels and split | `outputs/reports/private_photo_labelling.txt` |
| Cutoffs | `outputs/reports/cutoff_check.txt` |
| All versions | [benchmark.md](benchmark.md), `outputs/benchmarks/` |
| Training | [training.md](training.md), `outputs/benchmarks/trained1.json` |
| Number of photos per place | [place_coverage.md](place_coverage.md), `outputs/reports/reference_scaling.txt` |
| Images from web search | `outputs/reports/scraped_ntu_review.txt` |

The single tests of stage 7 and the made-up collages were run with temporary scripts that are not in the repository. Their results are recorded only here.

## Change log

Add a line here for every change to the data, method or settings: what, why, and what it did.

| Date | Change | Why | Effect |
|---|---|---|---|
| 30 Dec 2026 | Place list checked against online sources | Labels need one agreed name per place | Gaia and Wee Cho Yaw Plaza became one place, as did South Spine and South Academic Block |
| 30 Dec 2026 | Frames extracted and filtered | Remove unusable and repeated frames | 1,755 of 2,921 kept after the settings were approved |
| 31 Dec 2026 | Four videos labelled, routes checked on a map | Need evidence for each label | 121 stretches; 4% of the kept frames are `unknown` |
| 31 Dec 2026 | Labels corrected after review | The owner recognised places the evidence missed | Among others, Coffee Faculty moved to South Spine |
| 31 Dec 2026 | Private photos added | Videos cover few places | 71 places with reference images |
| 31 Dec 2026 | Photo page, v1 | Make the matching usable | 76.9% first guess right |
| 31 Dec 2026 | Shared link with password | Let others try it without giving away the photos | |
| 31 Dec 2026 | Text reading, v2 | Room codes name a building | 78.3% |
| 1 Jan 2027 | Training tested | See if a trained network is better | 81.1% for trained matching, but more confident mistakes. Not used |
| 1 Jan 2027 | College of Humanities photos no longer labelled The Hive | Wrong labels | v2 stays at 78.3% |
| 1 Jan 2027 | Images from web search tested | Fill thin places | +3 photos right. Not added |
| 1 Jan 2027 | Second look and collages, v2.1 | Right place was often second or third; collages failed | No clear gain on normal photos. Optional |
| 1 Jan 2027 | v2 set as default again | v2.1 is slower without a clear gain | |
| 1 Jan 2027 | Benchmark saves after each photo | Two runs were lost when the computer or session stopped | A stopped run continues where it was |
| 2 Jan 2027 | Benchmark of v2.1 finished with the 1,000 non-NTU photos | They were still missing | 84.6% turned away, v2 85.8%. v2 stays the default |
