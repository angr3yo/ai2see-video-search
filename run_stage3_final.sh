#!/usr/bin/env bash
# Stage 3 settings with the current code. The submitted version is tag stage3. Usage: bash run_stage3_final.sh [videos_folder]
set -euo pipefail
cd "$(dirname "$0")"
VIDEOS="${1:-videos}"
B=results/stage3_baseline
F=results/stage3_final
mkdir -p "$F"
echo "== 1/5 tests"
python tests/check_pipeline.py
python tests/test_small_objects.py
python tests/test_rejection.py
echo "== 2/5 stopping rule on the saved verifier answers"
python experiments/stage3_rule.py results/stage3_verifier.json | tee "$F/rule.md"
echo "== 3/5 index"
python main.py index --videos "$VIDEOS" --out index | tee "$F/index_stats.json"
echo "== 4/5 search"
python main.py search --index index --queries queries.json --out answers.json --stats "$F/search_stats.json" --ranked "$F/ranked.json" \
  --frame-width 1280 --crops-shown 1 --novelty 0 --no-order
cat "$F/search_stats.json"
python main.py sheet --videos "$VIDEOS" --queries queries.json --answers answers.json --out contact_sheet.jpg
echo "== 5/5 score against the labels"
python experiments/score_answers.py "$B/answers.json" answers.json | tee "$F/scores.md"
