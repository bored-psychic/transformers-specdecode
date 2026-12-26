#!/bin/zsh
# Heal 20L, tune on held-out prompts, then the 30-prompt evaluation. Runs in its own process group and
# kills that whole group at $1 (HH:MM, local). Tune and eval logs are append-only, so rerunning resumes.
cd /Users/kiyo/transformers
export HF_HOME=$PWD/hf_cache HF_HUB_OFFLINE=1
PY=.venv/bin/python
end=$(date -j -f "%Y-%m-%d %H:%M:%S" "$(date +%Y-%m-%d) $1:00" +%s)
( sleep $(( end - $(date +%s) )); echo "stopped at $(date)"; kill -TERM -- -$$ ) &
echo "start $(date)"
[ -f results/heal_20L_3ep.done ] || { $PY scripts/heal_pruned_drafter.py --depths 20 --epochs 3 > results/heal_20L_3epochs.log 2>&1 && touch results/heal_20L_3ep.done }
echo "healed $(date)"
$PY scripts/bench_pruned.py tune --depths 28 24 20 --per-domain 2 --max-tokens 128 > results/tune.log 2>&1 && echo "tuned $(date)" &&
$PY scripts/bench_pruned.py eval >> results/eval.log 2>&1
echo "pipeline finished with $? at $(date)"
kill -TERM -- -$$
