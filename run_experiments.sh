#!/usr/bin/env bash
# Runs all the experiments for the report. Each experiment writes its CSV files
# in results/<experiment>/. Then run: python analysis.py
# Usage:  bash run_experiments.sh           (everything, LLM runs need the Anthropic login)
#         bash run_experiments.sh rules     (only the rule-based runs, free and fast)
#         bash run_experiments.sh hybrid    (only the hybrid LLM + veto runs)
set -e
PROVIDER=${PROVIDER:-anthropic}
ONLY=${1:-all}

run() { echo ">>> $*"; python "$@" > /dev/null 2>&1 || python "$@"; }

# 1. Classical (rules): osBrain (asynchronous) vs LangGraph (synchronous), same seeds
for seed in 1 2 3 4 5; do
  run auction_osbrain.py   --strategy rules --seed $seed --outdir results/A_osbrain_rules
  run auction_langgraph.py --strategy rules --seed $seed --outdir results/B_langgraph_rules
done

# 2. Different budgets (60 and 140) and a bigger market
for seed in 1 2 3 4 5; do
  run auction_langgraph.py --strategy rules --merchants 6 --budgets 60,140 --seed $seed --outdir results/E_budgets_rules
  run auction_langgraph.py --strategy rules --operators 3 --merchants 6 --fish-min 5 --fish-max 8 \
      --seed $seed --outdir results/F_big_rules
done

[ "$ONLY" = "rules" ] && exit 0
if [ "$ONLY" = "hybrid" ]; then
  for seed in 1 2 3; do
    run auction_langgraph.py --strategy hybrid --provider $PROVIDER --seed $seed --outdir results/H_langgraph_hybrid
  done
  exit 0
fi

# 3. LLM merchants (same seeds 1-3 as the rule-based runs, so they are comparable)
for seed in 1 2 3; do
  run auction_langgraph.py --strategy llm --provider $PROVIDER --seed $seed --outdir results/D_langgraph_llm
done
for seed in 1 2; do
  run auction_osbrain.py --strategy llm --provider $PROVIDER --seed $seed --outdir results/C_osbrain_llm
done
run auction_langgraph.py --strategy llm --provider $PROVIDER --merchants 6 --budgets 60,140 --seed 1 --outdir results/G_budgets_llm
for seed in 1 2 3; do
  run auction_langgraph.py --strategy hybrid --provider $PROVIDER --seed $seed --outdir results/H_langgraph_hybrid
done
echo "Done. Now run: python analysis.py"
