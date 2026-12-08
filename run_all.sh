#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
python -m pip install -q -r requirements.txt

: "${TABPFN_TOKEN:?Set TABPFN_TOKEN before running}"
python run_experiment.py --sizes 100000 250000 full --tag main
python run_experiment.py \
  --sizes 100000 250000 full \
  --model-path v3.5_default --api-model-version v3.5 --tag baseline35
python make_report.py
python make_comparison.py
python make_video.py
python build_video.py
