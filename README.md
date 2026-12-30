# AI2See Video Search

Find a moment in a set of silent videos by describing it in plain English. Each video is
indexed once, and queries then run against the saved index.

## Setup

Python 3.10 or newer.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

The first run downloads SigLIP2 (about 1.5 GB) and Qwen3-VL-2B (about 4.3 GB) from Hugging Face. The
second model needs roughly 5 GB of free memory and is slow without a GPU. Exact versions
used for the submitted results are in `requirements-lock.txt`.

## Run

    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
    python main.py sheet --videos videos --queries queries.json --answers answers.json --out contact_sheet.jpg

`search` only needs the index, not the videos. CUDA, Apple MPS or CPU is picked automatically;
use `--device` to force one.

## How it works

1. **Sample** two frames per second, keeping each frame's own timestamp from the supplied MP4.
2. **Crop** each frame into overlapping squares at two sizes (2/3 and 4/9 of the short side), and
   keep the whole frame too. Small objects fill more of a crop, so the model can see them.
3. **Embed** with SigLIP2 ViT-B/16. A crop that has not changed since it was last encoded reuses
   the earlier vector, because these cameras do not move.
4. **Save** vectors, timestamps and settings. `search` reads the model name from the index, so the
   two always match.
5. **Search** by removing the leading command ("Find", "Show"), averaging four prompt templates and
   ranking frames across all videos.
6. **Check** the best moments with Qwen3-VL-2B, which is asked whether the frame shows everything in
   the description. The first moment above the cut-off is returned. If none is, the answer is
   `NOT_FOUND`.

### What the score means

For a `FOUND` answer, `score` is the verifier's P(yes) against P(no), from 0 to 1. Anything below
0.8926 is rejected. It is a confidence for ranking and rejection, not a measured accuracy.

With `--verifier none`, `score` is instead half whole-frame and half best-crop cosine similarity, and
every answer is `FOUND`.

## Results by stage

| Stage | Setup | Correct |
|---|---|---|
| 1 | CLIP ViT-B/32, whole frame | 7 of 13 |
| 2 | SigLIP2 ViT-B/16, whole frame and crops | 11 of 13, then 13 of 20 |
| 3 | Stage 2 plus a vision-language check | 17 of 20 |

See `NOTES.md`, `NOTES_STAGE2.md` and `NOTES_STAGE3.md` for the reasoning, failures and costs.

## Reproduce

| Command | What it does |
|---|---|
| `bash run_stage1.sh videos` | Stage 1 settings with the current code. The submitted version is tag `stage1` |
| `bash run_stage2_final.sh videos` | Stage 2 settings with the current code. The submitted version is tag `stage2` |
| `bash run_stage3_final.sh videos` | Final Stage 3 answers, pictures and scores |
| `python experiments/stage2.py --videos videos` | Compares models and crop settings |
| `python experiments/stage3.py` | Tests cut-offs on the similarity scores |
| `python experiments/stage3_verify.py` | Records the verifier's answers for calibration and assessment queries |
| `python tests/check_pipeline.py` | End-to-end checks on synthetic videos |
| `python tests/test_small_objects.py` | Regression test for a missed small object |
| `python tests/test_rejection.py` | Accept, reject and output format |

`eval/` holds event times and calibration queries used only by `experiments/` and `tests/`. `main.py`
never reads it.

## Credits

- Footage: MEVA dataset, CC BY 4.0. See `CREDIT.txt`. The MP4s are not in this repository.
- Models: SigLIP2 (Google) and CLIP (Radford et al., 2021), loaded through
  [OpenCLIP](https://github.com/mlfoundations/open_clip), and Qwen3-VL-2B-Instruct (Qwen team), loaded
  through Hugging Face Transformers.
