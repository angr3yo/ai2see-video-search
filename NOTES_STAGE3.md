# Stage 3 notes

## Frozen baseline on all 20 queries

The unchanged Stage 2 system scores **13 of 20**. It always returns a frame, so it answered all four
requests for things that are not there. Results are in `results/stage3_baseline/`.

## Why a cut-off on the similarity score is not enough

I tried six rules built from the scores already in the index. Each cut-off was chosen on 24
calibration queries and then applied to the 20 assessment queries.

| Rule | AUC, calibration | AUC, assessment | Real matches kept | Absent rejected |
|---|---|---|---|---|
| Combined score | 0.61 | 0.77 | 9/16 | 4/4 |
| Best crop score | 0.76 | 0.86 | 4/16 | 4/4 |
| Stands out from other frames | 0.46 | 0.38 | 12/16 | 1/4 |
| Lead over other videos | 0.49 | 0.47 | 5/16 | 3/4 |
| Weakest phrase | 0.66 | 0.41 | 6/16 | 2/4 |
| Average phrase | 0.73 | 0.52 | 10/16 | 2/4 |

AUC is the chance that a present query outranks an absent one; 0.5 is guessing. Similarity measures
how related a frame is, not whether the description is true. A brown suitcase that is there scores
0.105, and a man reading on the gym bleachers, who is not there, scores 0.182.

## The rejection rule

1. The similarity search proposes up to 12 moments, at least 1 s apart.
2. Qwen3-VL-2B sees each whole frame plus its best crop, and is asked whether everything in the
   description is clearly shown. The answer is P(yes) against P(no) for its first word.
3. The first moment with P(yes) of at least **0.8926** is returned as `FOUND`.
4. If the first three moments are all below 0.5, it stops and returns `NOT_FOUND`. The same happens
   if no moment out of 12 is accepted.

`score` for a `FOUND` answer is now P(yes).

## How the cut-off was chosen

`eval/calibration.json` holds 24 extra queries about the same videos: 12 present, 12 absent, several
of them near-matches. The coding agent wrote them and I checked every label against the clips. The
cut-off is the midpoint between the weakest present query (0.947) and the strongest absent one (0.839).

The 20 assessment queries were not used to set it. Two caveats: the calibration queries use the same
videos, so they test new questions and not new footage, and I had seen the assessment results before
adding the early stop in step 4. That stop uses the neutral value 0.5 and changes no answer.

## Baseline against improved, 20 queries

| | Baseline | Improved |
|---|---|---|
| Real queries, correct moment | 13/16 | 13/16 |
| Real queries, wrong moment | 3 | 2 (Q12, Q19) |
| Genuine matches lost | 0 | 1 (Q07) |
| Absent queries rejected | 0/4 | 4/4 |
| **All correct** | **13/20** | **17/20** |

- **Gained:** Q14, Q16, Q18 and Q20 are rejected. Q11 is fixed, because the verifier picked the
  person bending over the bag from the sixth candidate.
- **Lost:** Q07, the fire hydrant. The search gave up after three checks with a best P(yes) of 0.25.
  Checking all 12 would only have reached 0.53, still below the cut-off. Stage 2 already showed that its best crop did not
  contain the hydrant, so the verifier was looking at the wrong part of the frame.
- **Still wrong:** Q12 and Q19 return the right people at the wrong moment. Both need motion, and the
  verifier sees one still frame at a time.

## How fragile it is

- **Q05 only just passes.** Its P(yes) is 0.8933 against a cut-off of 0.8926.
- **Colour near-matches are the weak spot.** "A pink suitcase" reached 0.839 because there is a
  brown one. One query on each side of the gap sets the cut-off.
- Only four assessment queries are absent, so 4/4 is encouraging but not proof.

## Cost

| | Baseline | Improved |
|---|---|---|
| Checks per query | none | 2.4 on average, 12 at most |
| Time per check | - | about 3 s when cool, 4.5 s median, up to 7.8 s |
| Checking time per query | - | 4.5 s median, 51.6 s at worst (Q05, 11 checks) |
| Indexing time, 240 s of video | 171.3 s | 202.8 s |
| Index size | 11.5 MB | 11.5 MB plus 214.6 MB of stored frames |
| Extra model download | - | 4.3 GB |

Checking all 12 moments would need five times as many checks for the same answers. The index now also
keeps the sampled frames as JPEGs, so search still works without the videos. That makes the index
about twice the size of the four source videos (103 MB), which is the first thing to shrink. Use
`--no-frames` and `--verifier none` for the fast Stage 2 behaviour, which cannot reject anything.

Qwen3.5 is newer, but on a Mac it falls back to a loop that handles one token at a time, so I used
Qwen3-VL.
