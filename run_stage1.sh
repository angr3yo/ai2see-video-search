#!/usr/bin/env bash
# Runs everything for checkpoint 1. Usage: bash run_stage1.sh [videos_folder]
set -euo pipefail
cd "$(dirname "$0")"
VIDEOS="${1:-videos}"
mkdir -p results
echo "== 1/5 checks";      python tests/check_pipeline.py
echo "== 2/5 index";       python main.py index --videos "$VIDEOS" --out index | tee results/stage1_index_stats.json
echo "== 3/5 search";      python main.py search --index index --queries queries.json --out answers.json --stats results/stage1_search_stats.json
cat answers.json
echo "== 4/5 sheet";       python main.py sheet --videos "$VIDEOS" --queries queries.json --answers answers.json --out contact_sheet.jpg
echo "== 5/5 experiments"; python experiments/stage1.py --videos "$VIDEOS" --queries queries.json
