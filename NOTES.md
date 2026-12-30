# Stage 1 notes

## Result

Four of the five returned frames show the requested evidence. Q05 is wrong.

| Query | Returned | Score | Evidence visible? |
|---|---|---|---|
| Q01 waiting area | V1, 3.5 s | 0.2890 | Yes |
| Q02 white bus | V2, 19.5 s | 0.3394 | Yes |
| Q03 cyclist | V2, 35.0 s | 0.2650 | Yes |
| Q04 pink or red bench | V1, 3.5 s | 0.2215 | Yes |
| Q05 pedestrian after bus and bicycle | V2, 19.5 s | 0.2330 | **No**, it shows the bus |

Q01 and Q04 are easy: every V1 frame is a valid answer. Q02, Q03 and Q05 are the real tests.

## Measurements

| Item | Value |
|---|---|
| Model and weights | OpenCLIP `ViT-B-32-quickgelu`, `openai` |
| Device | Apple M3, PyTorch MPS |
| Frames processed | 240 (two 60 s clips at 2 fps) |
| Indexing time | 6.2 s: 4.9 s decoding and resizing, 1.4 s encoding |
| Index size | 495,154 bytes |
| Warm query latency | 16.5 ms median, 24.9 ms maximum, over 5 queries |
| Search startup | 2.5 s, including model load |

Decoding takes 78% of indexing time, so a faster image encoder would barely help.

## Why Q05 fails

The first idea was that the words "bus" and "bicycle" pull the search towards the bus. If that
were the whole cause, removing that clause should fix it. It does not:

| Text searched | Top frame | Rank of first correct frame |
|---|---|---|
| Full Q05 text | V2, 19.5 s (bus) | 64 |
| "the bus and bicycle are gone" | V2, 19.5 s (bus) | 17 |
| "a bus and a bicycle" | V2, 19.5 s (bus) | 20 |
| "a pedestrian walking left across the foreground" | V1, 2.5 s (indoors) | 123 |
| "a pedestrian walking across a parking lot" | V2, 34.5 s (cyclist) | 3 |

This points to two separate problems:

1. **Named objects win, even when the query says they are gone.** "The bus and bicycle are gone"
   and "a bus and a bicycle" return the same frame.
2. **The pedestrian is a weak signal.** Without the clause the search goes to the wrong video.
   With a location added, it finds the right scene but prefers the cyclist.

**Predictions to test next.** Searching enlarged crops should move pedestrian frames above the
cyclist for the last wording. Splitting the query at "after" and searching only later frames
should then remove both the bus and the cyclist.

One trap for that second fix: another white bus is parked in the background from about 48 s, while the
pedestrian is walking. A rule that rejects any frame containing a bus would reject correct answers.

## Experiments

Full tables are in `results/stage1_experiments.md`. "Margin" is the best correct score minus the
best wrong score.

- **Frame fit.** Letterboxing scored 5/5 against 4/5 for squashing, but I did not switch. Its
  margins on Q03, Q04 and Q05 are only 0.0055, 0.0050 and 0.0085. On Q03 and Q04, squashing has 0.0219
  and 0.0563. Changing the default for one extra hit on five known queries risks overfitting.
- **Sampling rate.** Every rate from 0.2 to 4 fps scored 4/5, so these queries do not prove that
  2 fps is needed. I kept it for unseen videos: samples are about 0.5 s apart, so a one-second
  action still gets about two frames.
- **Prompts.** Removing "Find" or "Show" and averaging four templates raised the Q01 margin from
  0.0585 to 0.0974 and Q04 from 0.0359 to 0.0563. Q02 and Q03 moved by less than 0.003.
- **Model.** ViT-B/16 also scored 4/5. It improved the margin on the small cyclist (0.0336 against
  0.0219) but lowered Q04. Worth retesting with small objects.

## Limits

- Five queries on two clips is too small a sample to rank settings with confidence.
- The event times in `eval/dev_labels.json` were drafted by the coding agent from extracted
  frames. I then checked all five against the videos and they were correct. Only `experiments/`
  uses them. `main.py` never reads them.
- The system always returns something, even if nothing matches, and has no notion of event order.
