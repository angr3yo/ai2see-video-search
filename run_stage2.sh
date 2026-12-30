#!/usr/bin/env bash
# Stage 2 experiments. Usage: bash run_stage2.sh [videos_folder]
# Needs index_stage1 and results/stage2_baseline from the frozen Stage 1 run.
set -euo pipefail
cd "$(dirname "$0")"
VIDEOS="${1:-videos}"
B=results/stage2_baseline
echo "== 1/3 tests"
python tests/check_pipeline.py
python tests/test_small_objects.py
echo "== 2/3 new code reproduces the frozen baseline"
python main.py search --index index_stage1 --queries queries.json --whole-weight 1 --novelty 0 --no-order --verifier none --top 3 \
  --ranked $B/ranked.json --out $B/answers_new_code.json
python - <<'EOF'
import json
a, b = (json.load(open(f"results/stage2_baseline/{n}.json")) for n in ("answers", "answers_new_code"))
same = [x["id"] == y["id"] and x["video_id"] == y["video_id"] and x["time_s"] == y["time_s"]
        and abs(x["score"] - y["score"]) < 5e-4 for x, y in zip(a, b)]
print(f"{sum(same)} of {len(a)} answers identical")
assert len(a) == len(b) and all(same), "new code does not reproduce the frozen baseline"
EOF
echo "== 3/3 experiments"
python experiments/stage2.py --videos "$VIDEOS" --queries queries.json
