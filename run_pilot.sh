#!/bin/bash
# Train "method:seed" jobs one after another while two workers evaluate finished checkpoints.
# Usage: ./run_pilot.sh state:0 fixed:0 warp:0 multi:0 multiwarp:0 fixed:1 warp:1
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}; EPISODES=${EPISODES:-50}; STEPS=${STEPS:-4000}
mkdir -p runs results
JOBS=("$@")
train() { for j in "${JOBS[@]}"; do $PY -m bumpcam.train "${j%:*}" --steps "$STEPS" --seed "${j#*:}" || return 1; touch "runs/$j.done"; done; }
worker() {
  for j in "${JOBS[@]}"; do
    until [ -f "runs/$j.done" ]; do kill -0 "$TRAIN" 2>/dev/null || [ -f "runs/$j.done" ] || return 1; sleep 2; done
    for k in "$@"; do $PY -m bumpcam.evaluate "runs/${j%:*}_d150_s${j#*:}.pt" --episodes "$EPISODES" --only "$k" || return 1; done
  done
}
for j in "${JOBS[@]}"; do rm -f "runs/$j.done"; done
train & TRAIN=$!
worker none turn_deg & A=$!
worker move_cm & B=$!
wait $TRAIN && wait $A && wait $B
