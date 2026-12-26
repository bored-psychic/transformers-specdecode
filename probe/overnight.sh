#!/bin/zsh
# After the data-scaling sweep: heal 16 and 14 layers, then finish the 30-prompt evaluation (resumes from its log).
cd /Users/kiyo/transformers
export HF_HOME=$PWD/hf_cache HF_HUB_OFFLINE=1
while pgrep -f scripts/data_scaling.py > /dev/null; do sleep 30; done
echo "start $(date)"
.venv/bin/python scripts/heal_pruned_drafter.py --depths 16 14 --epochs 3 > results/heal_16_14.log 2>&1; echo "healed 16/14 exit $? $(date)"
.venv/bin/python scripts/bench_pruned.py eval >> results/eval.log 2>&1; echo "eval exit $? $(date)"
