# Constrained training - status (Thu 03 Dec 2026 16:48 server time)

Phase: **training**. Started Wed 02 Dec 10:47. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 7 | 20 | 7/312 | 0 | 0.250 (0.087, 1.41) | 0.02 (0.10, 0.00) | 0.000 | 0.0068 | training (attempt 1) |
| lag_orig3 | 8 | 20 | 6/312 | 0 | 0.287 (0.087, 1.60) | 0.01 (0.10, 0.00) | 0.000 | 0.0021 | training (attempt 1) |
| lag_orig3 | 9 | 20 | 4/312 | 1 | 0.281 (0.087, 0.00) | 0.41 (0.10, 0.00) | 0.000 | 0.0000 | training (attempt 1) |
| lag_orig3 | 10 | 15 | 299/312 | 0 | 0.083 (0.320, 0.00) | 0.01 (0.10, 0.00) | 0.000 | 0.0741 | training (attempt 1) |
| lag_teach3 | 7 | 15 | 267/312 | 0 | 0.017 (0.320, 0.00) | 0.66 (0.10, 3.00) | 0.000 | 0.0380 | training (attempt 1) |
| lag_teach3 | 8 | 15 | 272/312 | 0 | 0.000 (0.320, 0.00) | 0.23 (0.10, 3.00) | 0.000 | 0.0351 | training (attempt 1) |
| lag_teach3 | 9 | 15 | 276/312 | 0 | 0.000 (0.320, 0.00) | 0.72 (0.10, 3.00) | 0.000 | 0.0436 | training (attempt 1) |
| lag_teach3 | 10 | 15 | 282/312 | 0 | 0.025 (0.320, 0.00) | 1.02 (0.10, 3.00) | 0.000 | 0.0408 | training (attempt 1) |

Failures: {}


