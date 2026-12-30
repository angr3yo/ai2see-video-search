# AI2See Video Search

Find a moment in a set of silent videos by describing it in plain English. Each video is
indexed once, and queries then run against the saved index.

## Setup

Python 3.10 or newer.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

The first run downloads SigLIP2 (about 1.5 GB) and Qwen3-VL-2B (about 4.3 GB) from Hugging Face, so
it needs an internet connection once. The second model needs roughly 5 GB of free memory and is slow
without a GPU. Exact versions used for the submitted results are in `requirements-lock.txt`.

## Run

    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
    python main.py sheet --videos videos --queries queries.json --answers answers.json --out contact_sheet.jpg

`search` only needs the index, not the videos. CUDA, Apple MPS or CPU is picked automatically;
use `--device` to force one. On a CPU, at most 4 moments are checked per event to keep the time
reasonable; `--max-checks` changes that. If the checking model cannot be loaded, `search` prints a
warning and still writes answers, but they are not checked.

## How it works

1. **Sample** two frames per second, keeping each frame's own timestamp from the supplied MP4.
2. **Crop** each frame into overlapping squares at two sizes (2/3 and 4/9 of the short side), and
   keep the whole frame too. Small objects fill more of a crop, so the model can see them.
3. **Embed** with SigLIP2 ViT-B/16. A crop that has not changed since it was last encoded reuses
   the earlier vector, because these cameras do not move.
4. **Save** vectors, timestamps and settings. `search` reads the model name from the index, so the
   two always match.
5. **Search** by removing the leading command ("Find", "Show"), averaging four prompt templates and
   ranking frames across all videos. A frame scores higher when something is unusual for that spot
   in that video, so short events stand out.
6. **Check** the best moments with Qwen3-VL-2B. It sees the frame at 640 pixels wide and two crops,
   the best match and the place that changed most, and is asked whether everything in the
   description is there. The first moment above the cut-off is returned. If none is, the answer is
   `NOT_FOUND`.
7. **Order.** For "A after B" or "A before B", it finds B first and then accepts A only on the
   correct side of it, in the same video. If B is never seen, the answer is `NOT_FOUND`.

### What the score means

For a `FOUND` answer, `score` is the verifier's P(yes) against P(no), from 0 to 1. Anything below
0.8584 is rejected. It is a confidence for ranking and rejection, not a measured accuracy.

With `--verifier none`, `score` is instead half whole-frame and half best-crop cosine similarity, and
every answer is `FOUND`.

## Results by stage

| Stage | Setup | Correct |
|---|---|---|
| 1 | CLIP ViT-B/32, whole frame | 7 of 13 |
| 2 | SigLIP2 ViT-B/16, whole frame and crops | 11 of 13, then 13 of 20 |
| 3 | Stage 2 plus a vision-language check | 17 of 20, then 19 of 24 |
| 4 | Smaller picture, second crop, event order | 21 of 24 |

On an Apple M3, the final system answers a warm query in 4.4 s (median) and 9.7 s (p95). **`REPORT.md`** has the
Stage 4 measurements and failures. `NOTES.md`, `NOTES_STAGE2.md` and `NOTES_STAGE3.md` cover the earlier
stages.

## Reproduce

| Command | What it does |
|---|---|
| `bash run_stage1.sh videos` | Stage 1 settings with the current code. The submitted version is tag `stage1` |
| `bash run_stage2_final.sh videos` | Stage 2 settings with the current code. The submitted version is tag `stage2` |
| `bash run_stage3_final.sh videos` | Stage 3 settings with the current code. The submitted version is tag `stage3` |
| `bash run_stage4_final.sh videos` | Final answers, both timing runs, contact sheet and scores (about 40 minutes) |
| `python experiments/bench.py --label x --videos videos --out results/x` | Index time, size, cold start and warm latency |
| `python experiments/stage4_width.py` | Tests narrower pictures for the checking model |
| `python experiments/stage4_checks.py` | Records the final view's answers for all calibration and public queries |
| `python experiments/stage4_rule.py` | Chooses the cut-off and replays the whole rule on those answers |
| `python experiments/stage2.py --videos videos` | Compares models and crop settings |
| `python experiments/stage3.py` | Tests cut-offs on the similarity scores |
| `python experiments/stage3_verify.py` | Records the verifier's answers for calibration and assessment queries |
| `python tests/check_pipeline.py` | End-to-end checks on synthetic videos |
| `python tests/test_small_objects.py` | Regression test for a missed small object |
| `python tests/test_rejection.py` | Accept, reject and output format |
| `python tests/test_order.py` | Before/after requests, including a wrong order and an event that repeats |

`eval/` holds event times and calibration queries used only by `experiments/` and `tests/`. `main.py`
never reads it.

## Credits

- Footage: MEVA dataset, CC BY 4.0. See `CREDIT.txt`. The MP4s are not in this repository.
- Models: SigLIP2 (Google) and CLIP (Radford et al., 2021), loaded through
  [OpenCLIP](https://github.com/mlfoundations/open_clip), and Qwen3-VL-2B-Instruct (Qwen team), loaded
  through Hugging Face Transformers.
