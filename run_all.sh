#!/usr/bin/env bash
# Reproduce everything from nothing: data, training, outcomes, evaluation, security, figures, manuscript.
#   bash run_all.sh            everything (several hours on a laptop; safe to leave overnight)
#   bash run_all.sh results    only the fast part, from the saved outcome tables
set -euo pipefail
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && . .venv/bin/activate
python -m experiments.s0_prepare_data        # skips what is already there
if [ "${1:-all}" = all ]; then
  python -m experiments.s1_train_codec --steps 9000
  python -m experiments.s1_train_codec --finetune --steps 3000
  python -m experiments.s2_outcomes
  python -m experiments.s4_security
  python -m experiments.s8_large_photos      # downloads about 2.6 GB
  python -m experiments.s9_large_outcomes
fi
python -m experiments.s3_evaluate
python -m experiments.s10_large_evaluate
python -m experiments.s5_calibrate_tool
python -m experiments.s7_timing
python -m experiments.s6_figures
if [ -f manuscript/build.py ]; then python -m manuscript.build; fi
