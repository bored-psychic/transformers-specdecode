#!/bin/zsh
# Waits for the main probe and the unrelated pytest run to end (max 90 min), then times on a quiet machine.
cd /Users/kiyo/transformers
export HF_HOME=$PWD/hf_cache HF_HUB_OFFLINE=1
for i in {1..180}; do
  pgrep -f "probe/layer_probe.py|pytest tests" > /dev/null || break
  sleep 30
done
date; pgrep -fl "pytest tests"; ps -Aceo %cpu,comm -r | head -5
caffeinate -i .venv/bin/python probe/timing_followup.py > probe/timing.log 2>&1
echo "exit $?"; date
