#!/bin/bash
# [ES] added 28 Nov 2026 - launches the whole round-3 MAPPO-Lagrangian experiment (pre-registration: round-3
# pre-registration doc). Was v3_launch.sh until 15 Dec 2026.
#   batch 1   arm B (lag_orig3) and arm C (lag_teach3), seeds 1-6, then evaluation          -> run_results/21_v3a
#   batch 2   seeds 7-10, started automatically when batch 1's TRAINING ends; after its
#             evaluation it picks each arm's best seed (seeds 1-10, core results only) and
#             runs that seed's full high-density set                                        -> run_results/21_v3b
#   refs      reference runs of the original policy, 4 evaluation workers alongside        -> run_results/21_v3_refs
# Each chain pushes status.md every 6 h and its results when done. Re-running this script resumes
# (finished stages, exports and result files are skipped) - but first check nothing is still running:
#   pgrep -u "$USER" -f lagrangian_chain.py
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -n 65536
PY=.venv/bin/python
SEEDS_ALL=1,2,3,4,5,6,7,8,9,10

nohup setsid $PY -u lagrangian_chain.py --arms lag_orig3,lag_teach3 --seeds 1,2,3,4,5,6 --round3 --no_references \
    --eval_workers 20 --out run_results/21_v3a --push > round3a_chain.log 2>&1 &
echo "batch 1 started (log: round3a_chain.log)"

nohup setsid $PY -u lagrangian_chain.py --refs_round3 --seeds $SEEDS_ALL --eval_workers 4 \
    --out run_results/21_v3_refs --push > round3refs_chain.log 2>&1 &
echo "reference runs started (log: round3refs_chain.log)"

nohup setsid bash -c "until grep -q 'training finished' round3a_chain.log; do sleep 600; done; \
    $PY -u lagrangian_chain.py --arms lag_orig3,lag_teach3 --seeds 7,8,9,10 --round3 --no_references \
    --eval_workers 20 --best_from $SEEDS_ALL --out run_results/21_v3b --push" > round3b_chain.log 2>&1 &
echo "batch 2 armed: starts when batch 1's training finishes (log: round3b_chain.log)"
