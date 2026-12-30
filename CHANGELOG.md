# Changelog

## Stage 1
- Frame index with CLIP ViT-B/32, saved to disk and searched from a separate process.
- Contact sheet, setting comparisons and synthetic end-to-end checks.

## Stage 2
- Index overlapping crops at two sizes as well as the whole frame. Skip crops that have not changed.
- Score is now half whole-frame similarity, half best-crop similarity.
- Default model changed from CLIP ViT-B/32 to SigLIP2 ViT-B/16.
- Added `--crops`, `--reuse`, `--whole-weight`, `--ranked`, `--top` and the `compare` command.
- Added a regression test for the backpack that was too small to see (Q06).
- `run_stage1.sh` now passes the Stage 1 settings explicitly. The submitted version is tag `stage1`.

## Stage 3
- `search` can return `NOT_FOUND`. Qwen3-VL-2B checks the best moments before one is accepted.
- `score` is now the verifier's P(yes). `--verifier none` restores the Stage 2 behaviour.
- The index keeps sampled frames, so search still needs no videos. `--no-frames` turns this off.
- Added a separate calibration set and tests for the rejection rule.

## Stage 4
- Before/after queries: find the other event first, then look only on the correct side of it.
- The verifier sees a 640 px frame instead of 1280 px, plus a second crop where the scene has changed.
- Ranking also rewards what is unusual at a spot, compared with the rest of that video.
- `vsearch/searcher.py` holds the whole search, so `main.py` and the benchmark time the same code.
- On a CPU, at most 4 moments are checked per event. `--max-checks` changes this.
- Benchmark, width, calibration and rule experiments, and tests for event order.
