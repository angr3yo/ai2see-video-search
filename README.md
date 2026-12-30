# AI2See Video Search

Find a moment in a set of silent videos by describing it in plain English. Each video is
indexed once, and queries then run against the saved index.

## Setup

Python 3.10 or newer.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

The first run downloads the SigLIP2 weights (about 1.5 GB) from Hugging Face. Exact versions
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
   returning the best frame across all videos.

### What the score means

`score = 0.5 x whole-frame similarity + 0.5 x best-crop similarity`, both cosine similarities. The
whole frame carries the setting and the crop carries the detail. The score ranks frames within one
query. It is not a probability, and it is not comparable between queries, models or stages. Every
answer is currently `FOUND`.

## Results by stage

| Stage | Setup | Correct on the 13 development queries |
|---|---|---|
| 1 | CLIP ViT-B/32, whole frame | 7 |
| 2 | SigLIP2 ViT-B/16, whole frame and crops | 11 |

See `NOTES.md` and `NOTES_STAGE2.md` for the reasoning, failures and costs.

## Reproduce

| Command | What it does |
|---|---|
| `bash run_stage1.sh videos` | Stage 1 settings with the current code. The submitted version is tag `stage1` |
| `bash run_stage2_final.sh videos` | Final Stage 2 answers, pictures and scores |
| `python experiments/stage2.py --videos videos` | Compares models and crop settings |
| `python tests/check_pipeline.py` | End-to-end checks on synthetic videos |
| `python tests/test_small_objects.py` | Regression test for a missed small object |

`eval/dev_labels.json` holds event times used only by `experiments/` and `tests/`. `main.py` never
reads it.

## Credits

- Footage: MEVA dataset, CC BY 4.0. See `CREDIT.txt`. The MP4s are not in this repository.
- Models: SigLIP2 (Google) and CLIP (Radford et al., 2021), loaded through
  [OpenCLIP](https://github.com/mlfoundations/open_clip).
