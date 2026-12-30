#!/usr/bin/env bash
# Final Stage 2 answers with the default settings. Usage: bash run_stage2_final.sh [videos_folder]
set -euo pipefail
cd "$(dirname "$0")"
VIDEOS="${1:-videos}"
B=results/stage2_baseline
F=results/stage2_final
mkdir -p "$F"
echo "== 1/4 tests"
python tests/check_pipeline.py
python tests/test_small_objects.py
echo "== 2/4 index and search"
python main.py index --videos "$VIDEOS" --out index | tee "$F/index_stats.json"
python main.py search --index index --queries queries.json --out answers.json --stats "$F/search_stats.json" --top 3 --ranked "$F/ranked.json"
cat "$F/search_stats.json"
echo "== 3/4 pictures"
python main.py sheet --videos "$VIDEOS" --queries queries.json --answers answers.json --out contact_sheet.jpg
python main.py compare --videos "$VIDEOS" --queries queries.json --before "$B/ranked.json" --after "$F/ranked.json" --out "$F/before_after.jpg"
echo "== 4/4 score against the labels"
python experiments/score_answers.py "$B/answers.json" answers.json | tee "$F/scores.md"
