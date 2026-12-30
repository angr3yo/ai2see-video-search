#!/usr/bin/env bash
# Stage 4: tests, the width comparison, final timings, final answers. Usage: bash run_stage4_final.sh [videos_folder]
set -euo pipefail
cd "$(dirname "$0")"
VIDEOS="${1:-videos}"
W=results/stage4_1280
F=results/stage4_final
mkdir -p "$F"
echo "== 1/6 tests"
for t in check_pipeline test_small_objects test_rejection test_order; do python "tests/$t.py"; done
[ -f index/meta.json ] || python main.py index --videos "$VIDEOS" --out index
echo "== 2/6 cut-off and before/after rule, from the saved checks"
python experiments/stage4_rule.py --index index --out "$F/rule.md" > /dev/null
sed -n '1,30p' "$F/rule.md"
echo "== 3/6 timing with the 1280-pixel picture (the longest step)"
sleep 120  # let a laptop cool down, so both timings start from a similar temperature
python experiments/bench.py --label "Stage 4 code, 1280 px picture" --videos "$VIDEOS" --index index --reuse-index \
  --search-args "--frame-width 1280" --out "$W"
echo "== 4/6 timing with the final settings, fresh index"
sleep 120
python experiments/bench.py --label "Stage 4 final, 640 px picture" --videos "$VIDEOS" --index index_bench --out "$F"
echo "== 5/6 final answers"
python main.py search --index index_bench --queries queries.json --out answers.json \
  --stats "$F/search_stats.json" --ranked "$F/ranked.json"
python main.py sheet --videos "$VIDEOS" --queries queries.json --answers answers.json --out contact_sheet.jpg
echo "== 6/6 score: Stage 3 baseline, Stage 4 at 1280, Stage 4 final"
python experiments/score_answers.py results/stage4_baseline/answers.json "$W/answers.json" answers.json | tee "$F/scores.md"
