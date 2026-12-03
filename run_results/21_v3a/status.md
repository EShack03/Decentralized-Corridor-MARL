# Constrained training - status (Thu 03 Dec 2026 12:50 server time)

Phase: **DONE**. Started Sat 28 Nov 23:17. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 1 | all done | 312/312 | 0 | 0.044 (0.087, 7.88) | 0.57 (0.10, 3.00) | 0.000 | 0.1327 | trained |
| lag_orig3 | 2 | all done | 312/312 | 0 | 0.006 (0.087, 8.30) | 2.40 (0.10, 3.00) | 0.000 | 0.0989 | trained |
| lag_orig3 | 3 | all done | 312/312 | 0 | 0.044 (0.087, 5.26) | 0.06 (0.10, 3.00) | 0.000 | 0.0901 | trained |
| lag_orig3 | 4 | all done | 312/312 | 0 | 0.075 (0.087, 3.61) | 0.42 (0.10, 3.00) | 0.000 | 0.0737 | trained |
| lag_orig3 | 5 | all done | 312/312 | 0 | 0.156 (0.087, 0.70) | 0.02 (0.10, 0.00) | 0.000 | 0.0670 | trained |
| lag_orig3 | 6 | all done | 312/312 | 0 | 0.031 (0.087, 5.99) | 0.23 (0.10, 3.00) | 0.000 | 0.1265 | trained |
| lag_teach3 | 1 | all done | 312/312 | 0 | 0.031 (0.087, 0.00) | 0.33 (0.10, 3.00) | 0.000 | 0.0303 | trained |
| lag_teach3 | 2 | all done | 312/312 | 0 | 0.000 (0.087, 0.00) | 0.07 (0.10, 3.00) | 0.000 | 0.0234 | trained |
| lag_teach3 | 3 | all done | 312/312 | 0 | 0.031 (0.087, 0.00) | 1.60 (0.10, 3.00) | 0.000 | 0.0317 | trained |
| lag_teach3 | 4 | all done | 312/312 | 0 | 0.000 (0.087, 0.00) | 0.37 (0.10, 3.00) | 0.000 | 0.0222 | trained |
| lag_teach3 | 5 | all done | 312/312 | 0 | 0.013 (0.087, 0.00) | 0.03 (0.10, 3.00) | 0.000 | 0.0244 | trained |
| lag_teach3 | 6 | all done | 312/312 | 0 | 0.000 (0.087, 0.00) | 0.35 (0.10, 3.00) | 0.000 | 0.0258 | trained |

Failures: {}

Evaluation: 1656 result files filed in run_results/21_v3a; failed evaluation runs: 0.
