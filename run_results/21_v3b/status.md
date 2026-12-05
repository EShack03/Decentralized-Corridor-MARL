# Constrained training - status (Sat 05 Dec 2026 23:46 server time)

Phase: **DONE**. Started Wed 02 Dec 10:47. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 7 | all done | 312/312 | 0 | 0.106 (0.087, 5.44) | 0.35 (0.10, 3.00) | 0.000 | 0.1012 | trained |
| lag_orig3 | 8 | all done | 312/312 | 0 | 0.000 (0.087, 3.55) | 0.02 (0.10, 2.72) | 0.000 | 0.0682 | trained |
| lag_orig3 | 9 | all done | 312/312 | 0 | 0.181 (0.087, 6.98) | 1.42 (0.10, 3.00) | 0.000 | 0.1305 | trained |
| lag_orig3 | 10 | all done | 312/312 | 0 | 0.019 (0.087, 4.50) | 0.02 (0.10, 2.22) | 0.000 | 0.1216 | trained |
| lag_teach3 | 7 | all done | 312/312 | 0 | 0.019 (0.087, 0.00) | 0.77 (0.10, 3.00) | 0.000 | 0.0216 | trained |
| lag_teach3 | 8 | all done | 312/312 | 0 | 0.050 (0.087, 0.00) | 0.44 (0.10, 3.00) | 0.000 | 0.0239 | trained |
| lag_teach3 | 9 | all done | 312/312 | 0 | 0.013 (0.087, 0.00) | 0.48 (0.10, 3.00) | 0.000 | 0.0281 | trained |
| lag_teach3 | 10 | all done | 312/312 | 0 | 0.000 (0.087, 0.00) | 0.05 (0.10, 3.00) | 0.000 | 0.0205 | trained |

Failures: {}

Evaluation: 1224 result files filed in run_results/21_v3b; failed evaluation runs: 0.
