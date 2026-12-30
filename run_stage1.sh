#!/usr/bin/env bash
# Stage 1 settings, using the current code. Usage: bash run_stage1.sh [videos_folder]
# The exact submitted version is at the git tag stage1.
set -euo pipefail
cd "$(dirname "$0")"
VIDEOS="${1:-videos}"
OUT=results/stage1_rerun
mkdir -p "$OUT"
python main.py index --videos "$VIDEOS" --out index_stage1_rerun --model ViT-B-32-quickgelu --weights openai --crops none --reuse 0 --no-frames
python main.py search --index index_stage1_rerun --queries queries.json --whole-weight 1 --novelty 0 --no-order --verifier none --out "$OUT/answers.json"
python main.py sheet --videos "$VIDEOS" --queries queries.json --answers "$OUT/answers.json" --out "$OUT/contact_sheet.jpg"
