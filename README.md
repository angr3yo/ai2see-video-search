# AI2See Video Search

Find a moment in a set of silent videos by describing it in plain English. Each video is
indexed once with CLIP, and queries then run against the saved index.

## Setup

Python 3.10 or newer.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

The first run downloads the CLIP weights (about 600 MB) from Hugging Face. Exact versions
used for the submitted results are in `requirements-lock.txt`.

## Run

    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
    python main.py sheet --videos videos --queries queries.json --answers answers.json --out contact_sheet.jpg

`search` only needs the index, not the videos. CUDA, Apple MPS or CPU is picked automatically;
use `--device` to force one.

`bash run_stage1.sh path/to/videos` reproduces every Stage 1 result, including the experiments.

## How it works

1. **Sample** two frames per second. The timestamp is the frame's own presentation time in the
   supplied MP4, not frame number divided by an assumed frame rate.
2. **Embed** each whole frame with CLIP ViT-B/32 and normalize it to length 1.
3. **Save** vectors, video IDs and timestamps to `index/frames.npz`, and the model name and
   settings to `index/meta.json`. `search` reads the model from there, so the two always match.
4. **Search** by removing the leading command ("Find", "Show"), averaging four prompt templates
   and taking the frame with the highest cosine similarity across all videos.

### What the score means

`score` is the cosine similarity between the query and the frame. It ranks frames within one
query. It is not a probability, and scores from different queries are not directly comparable.
Stage 1 always returns `FOUND`.

### Choices

- **2 frames per second.** Samples are about 0.5 s apart, so an action lasting one second still
  gets about two frames.
- **Whole frame squashed to a square.** CLIP's default centre crop throws away about 44% of a
  16:9 frame. Letterboxing keeps everything but makes objects smaller.
- **NumPy instead of a vector database.** Exact search over a few hundred vectors is one matrix
  multiplication, so an approximate index would add a dependency and save no meaningful time.

`experiments/stage1.py` tests the sampling, framing, prompt and model choices against alternatives.

## Files

| Path | Purpose |
|---|---|
| `main.py` | `index`, `search` and `sheet` commands |
| `vsearch/` | Frame sampling, CLIP encoding, index storage, contact sheet |
| `experiments/` | Setting comparisons. Reads the hand-checked event times in `eval/`, which `main.py` never uses |
| `tests/check_pipeline.py` | End-to-end checks on synthetic videos, no download needed |

## Credits

- Footage: MEVA dataset, CC BY 4.0. See `CREDIT.txt`. The MP4s are not in this repository.
- Model: CLIP (Radford et al., 2021) with OpenAI weights, loaded through
  [OpenCLIP](https://github.com/mlfoundations/open_clip).
