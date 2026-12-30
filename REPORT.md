# Stage 4 report: repeated search

The final system answers **21 of 24** public queries correctly, up from 19 for the Stage 3 system. For the same
number of checks, a query takes half as long with the smaller picture described below.

## Bottleneck and improvement

In the Stage 3 system, 99.7% of a warm query went on asking Qwen3-VL-2B whether a frame really shows the
request. The improvement is a smaller whole-frame picture for that model: **640 px wide instead of 1280**.
B and C use the same commit, laptop, queries and videos. Each has its own cut-off from the same 24
calibration queries.

| | A. Stage 3, frozen | B. Stage 4, 1280 px | C. Stage 4, 640 px (final) |
|---|---|---|---|
| Commit; crops shown | `519a6a4`; 1 | `76712f6`; 2 | `76712f6`; 2 |
| **Seconds per check** | 4.21 | **5.54** | **2.91** |
| **Warm median / p95** | 4.97 / 49.80 s | **6.14 / 20.83 s** | **4.44 / 9.74 s** |
| Checks per query | 3.12 | 1.88 | 1.92 |
| Cold start (new process, one query) | 25.3 s | 26.4 s | 22.4 s |
| Index build (whole process) | 178.6 s | not rebuilt | 263.9 s |
| **Correct** | 19/24 | **21/24** | **21/24** |

All three: 480 indexed frames, 226.1 MB on disk (11.5 MB vectors, 214.6 MB frames), Apple M3, 16 GB, MPS.

**Timing.** One warm-up, then three passes of all 24 queries, each timed on its own with text encoding, search,
frame reading and every check included. The GPU is synchronized before each clock read. Nothing is cached
between queries or passes. All 72 timings per run are in `bench.json` under `results/stage4_*/`.

- The width effect is B against C: 2.0 times faster on the 22 queries that needed equally many checks in both.
- Most of the p95 drop from A to B comes from Q22 and Q23 no longer needing 12 checks, not from the width.
- The laptop slows as it heats up (B went from 3.4 to about 6 s per check). C ran after B, so heat did not help
  C. It probably explains C's slower index build, since the indexing code did not change.

**Trade-off in evidence.** Small objects suffer at 640 px. With one crop, the best P(yes) for Q05, Q07 and Q11
was 0.84, 0.18 and 0.71, all rejected. A second crop, taken where the scene differs most from normal, raised
them to 0.97, 0.94 and 0.96.

**Event order.** "A after B" is split in two. The program finds B, then accepts A only on the correct side of it
in the same video. If B is never seen, the answer is `NOT_FOUND`.

## Two failures

**Q22, "the bus crossing in front of the orange lift, before the cyclist appears".** Returned V2 at **17.0 s**;
the bus crosses the lift from 18.0 to 21.4 s. P(yes) was 0.90 at 17 s and 0.91 at 18 s, then 0.35, 0.39 and 0.47
at 19, 20 and 21 s. While the bus covers the lift, a single frame hardly shows a lift, so the model says no in
the middle of the event. *Next step:* also show a frame from before the crossing.

**Q19, "an exchange across the snack table as the customer in dark sunglasses reaches toward the seller".**
Returned V4 at **22.0 s**, where the customer only stands at the table (P 0.88). The exchange is at 50.8 to
51.9 s, but the model gave 51.0 s only 0.77, so a stricter cut-off would not help. *Next step:* show crops from
half a second before and after, so that reaching is visible as movement.

Q12 is also wrong: V3 at 52.0 s, 0.7 s after the hand leaves the drinks.

## Suggestions from the coding agent (full log in `AGENT_LOG.md`)

- **Accepted: the second crop.** On 19 test moments the object was inside a crop 16 times, against 11 before.
- **Changed: the before/after rule.** An earlier version could fall back to any sighting of B. On 10 calibration
  queries it got 7 right, with a false match for an order that never happens (T08). Now only sightings nearly as
  clear as the clearest one count: 8 of 10, and T08 is rejected.
- **Rejected: also checking the frames 1 s either side.** On the recorded checks it fixed only Q22, by 0.011, and
  it adds two checks, close to 6 s, to every found query.

## Limits

- The second crop and ranking weight were chosen while looking at public queries, so 21 of 24 is a development
  score. The cut-off (0.8584) came from 24 separate calibration queries.
- With one video held out while setting the cut-off, 23 of 24 calibration decisions were right. These are still
  the same four cameras, not new footage.
