# Constrained training - status (Wed 02 Dec 2026 05:19 server time)

Phase: **training**. Started Sat 28 Nov 23:17. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 1 | all done | 312/312 | 0 | 0.044 (0.087, 7.88) | 0.57 (0.10, 3.00) | 0.000 | 0.1327 | trained |
| lag_orig3 | 2 | all done | 312/312 | 0 | 0.006 (0.087, 8.30) | 2.40 (0.10, 3.00) | 0.000 | 0.0989 | trained |
| lag_orig3 | 3 | all done | 312/312 | 0 | 0.044 (0.087, 5.26) | 0.06 (0.10, 3.00) | 0.000 | 0.0901 | trained |
| lag_orig3 | 4 | all done | 312/312 | 0 | 0.075 (0.087, 3.61) | 0.42 (0.10, 3.00) | 0.000 | 0.0737 | trained |
| lag_orig3 | 5 | 20 | 304/312 | 0 | 0.000 (0.087, 0.00) | 0.00 (0.10, 0.77) | 0.000 | 0.0635 | training (attempt 1) |
| lag_orig3 | 6 | all done | 312/312 | 0 | 0.031 (0.087, 5.99) | 0.23 (0.10, 3.00) | 0.000 | 0.1265 | trained |
| lag_teach3 | 1 | 20 | 258/312 | 0 | 0.006 (0.087, 0.00) | 0.35 (0.10, 3.00) | 0.000 | 0.0305 | training (attempt 1) |
| lag_teach3 | 2 | 20 | 262/312 | 0 | 0.013 (0.087, 0.00) | 0.17 (0.10, 3.00) | 0.000 | 0.0232 | training (attempt 1) |
| lag_teach3 | 3 | 20 | 254/312 | 0 | 0.037 (0.087, 0.00) | 0.29 (0.10, 3.00) | 0.000 | 0.0226 | training (attempt 1) |
| lag_teach3 | 4 | 20 | 261/312 | 0 | 0.113 (0.087, 0.18) | 0.07 (0.10, 3.00) | 0.000 | 0.0211 | training (attempt 1) |
| lag_teach3 | 5 | 20 | 261/312 | 0 | 0.000 (0.087, 0.00) | 0.06 (0.10, 3.00) | 0.000 | 0.0216 | training (attempt 1) |
| lag_teach3 | 6 | 20 | 262/312 | 0 | 0.031 (0.087, 0.00) | 0.05 (0.10, 3.00) | 0.000 | 0.0228 | training (attempt 1) |

Failures: {}


