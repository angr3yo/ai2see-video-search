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
