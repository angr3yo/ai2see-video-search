#!/usr/bin/env bash
# Stage 4 experiments on the Stage 3 index. Can be stopped and started again.
set -euo pipefail
cd "$(dirname "$0")"
python experiments/dump_vectors.py --index index --out results/stage4_vectors.npz
python experiments/stage4_width.py --index index
