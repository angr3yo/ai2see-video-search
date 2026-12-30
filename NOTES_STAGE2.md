# Stage 2 notes

## Frozen baseline on all 13 queries

This is the Stage 1 code at tag `stage1`, unchanged, with V3 and V4 added. Results are in
`results/stage2_baseline/`. It scores **7 of 13**.

| Query | Returned | Correct? | Comment |
|---|---|---|---|
| Q01 waiting area | V3, 10.0 s | No | Was correct with two videos. The gym's bleachers now outrank it |
| Q02 white bus | V2, 19.5 s | Yes | |
| Q03 cyclist | V2, 35.0 s | Yes | |
| Q04 pink or red bench | V1, 3.5 s | Yes | |
| Q05 pedestrian after bus and bicycle | V4, 0.0 s | No | Still wrong, now in another video |
| Q06 camouflage backpack | V3, 10.0 s | No | Wrong video |
| Q07 fire hydrant | V2, 51.0 s | Yes | Any V2 frame counts |
| Q08 drink dispensers | V3, 9.5 s | Yes | Any V3 frame counts |
| Q09 orange snacks | V4, 0.0 s | Yes | Any V4 frame counts |
| Q10 red top, left of chairs | V3, 10.0 s | Yes | |
| Q11 bending over a bag | V1, 43.5 s | No | Wrong video |
| Q12 reaching for the drinks | V3, 54.5 s | No | Right place, wrong moment |
| Q13 getting up from the chair | V4, 45.0 s | No | Right place, wrong moment |

Q07, Q08 and Q09 need care. The objects never leave the frame, so finding the right room is
enough to score. That does not show the model saw the object.

## The miss I investigated: Q06

The backpack is visible in V1 for the whole clip, but the search returned the gym.

**Explanation.** The backpack is about 70 x 105 pixels in a 1920 x 1080 frame. Squashed to CLIP's
224 x 224 input it is about 8 x 22 pixels, smaller than one 32 x 32 patch. The model cannot see
it, so it matches the rest of the sentence, and the gym has far more benches.

**Change.** Embed overlapping square crops as well as the whole frame. A frame's score becomes
half whole-frame similarity and half best-crop similarity. In its best crop the backpack is 49
pixels tall instead of 22.

**Predictions, written before running the change:**

1. Q06 moves to V1, and the best crop contains the backpack.
2. Q11 moves to V4, because the person fills much more of a crop.
3. Q07, Q08 and Q09 stay correct, and their best crops contain the object.
4. Q05, Q12 and Q13 mostly stay wrong. They depend on when something happens, and enlarging the
   picture adds no information about time.
5. Indexing gets several times slower, because each frame needs about 25 embeddings instead of 1.
   Skipping crops that have not changed since they were last encoded should save about a third.

---

*Everything above was written before the experiments ran.*

## Results

Hits out of 13. Full tables are in `results/stage2_experiments.md`.

| Setup | CLIP B/32 (Stage 1 model) | CLIP B/16 DataComp | SigLIP2 B/16 |
|---|---|---|---|
| Whole frame | 7 | 8 | 9 |
| + medium crops | 9 | 9 | 9 |
| + medium and small crops | 8 | 9 | **11** |
| Crops only | 8 | 8 | 10 |

**Final setup:** SigLIP2 B/16, medium and small crops, half weight on the whole frame. SigLIP2
matched or beat both CLIP models in every setup, so the choice does not rest on one lucky cell.
Even so, I compared 12 setups on 13 queries, so I expect a lower score on new videos.

## Predictions checked (CLIP B/32, crops added, model unchanged)

| Prediction | Outcome |
|---|---|
| 1. Q06 moves to V1 and the crop contains the backpack | **Correct** with medium and small crops. Medium crops alone found V1, but not the backpack |
| 2. Q11 moves to V4 | **Wrong.** It stayed in V1 |
| 3. Q07-Q09 stay correct and their crops contain the object | **Partly.** All stayed correct. The crop contained the object for Q08 and Q09, not for the hydrant in Q07 |
| 4. Q05, Q12 and Q13 mostly stay wrong | **Correct** for this model. SigLIP2 later got Q05 and Q13 |
| 5. Several times slower, and skipping saves about a third | **Correct.** 12.3 s became 66.4 s. Skipping cut 98.8 s to 66.4 s |

## Regressions

- **Q10 broke with CLIP B/32 and small crops** (V3 10.0 s became 56.5 s). A small crop can show the
  red top without the chairs, so "left of the chairs" is lost. The final setup gets Q10 right.
- **Q01 was a regression in the baseline**, caused by adding the gym video. The final setup fixes it.
- **Skipping unchanged crops is not free.** Three of 13 top frames changed (8 hits with skipping, 7
  without). Many frames are near-identical, so tiny score differences change which one wins.

## Still wrong

- **Q11, bending over a bag.** Returns V1 at 12.5 s, which shows people in dark jackets beside a
  bench with bags. The first correct frame is ranked 8th. The query has five details, and one
  similarity score cannot require all of them.
- **Q12, reaching for the drinks.** Returns V3 at 53 s: the right person and table, but he is only
  standing there. His jacket looks light blue then because his back is to the camera. While he reaches,
  at 42.5-51.3 s, it looks much darker. Colour beats action.

**Q05 and Q07 count as correct, but the evidence is wrong.** I found this by checking the boxes in
`results/stage2_final/before_after.jpg`. For Q05 the returned frame does show the pedestrian, but the
best crop is the road behind him, where a second bus is parked. For Q07 the best crop shows the red
SUV and the grass, not the hydrant. So 11 of 13 have a correct frame, but these two could easily fail
on another video. The system also still has no idea of before and after.

## Cost

| | Stage 1 setup | CLIP B/32 with crops | Final setup |
|---|---|---|---|
| Indexing, four 60 s clips | 12.3 s | 66.4 s | 199.6 s |
| Embeddings computed | 480 | 7,418 of 11,880 | 7,418 of 11,880 |
| Vector storage | 1.0 MB | 7.6 MB | 11.4 MB |

The final setup is about 16 times slower to index than Stage 1, and still slightly faster than
real time (200 s for 240 s of video). Encoding is now 85% of that, so that is where to optimize.
The submitted run took 171.3 s. It answers a warm query in 22.2 ms (median), but takes 24.1 s to start.

## About the labels

I checked all 13 events against the clips. Start and end times were settled from exact frames.
The Q12 range was widened from 47.5-51.3 s to 42.5-51.3 s to include him reaching across the table.
The experiment tables were computed with the narrower range. No hit changes, because no setup
returned a frame from either range.
