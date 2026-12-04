# Constrained training - status (Fri 04 Dec 2026 16:48 server time)

Phase: **training**. Started Wed 02 Dec 10:47. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 7 | 20 | 268/312 | 0 | 0.000 (0.087, 6.53) | 0.03 (0.10, 2.96) | 0.000 | 0.1013 | training (attempt 1) |
| lag_orig3 | 8 | 20 | 271/312 | 0 | 0.056 (0.087, 6.91) | 0.05 (0.10, 3.00) | 0.000 | 0.0802 | training (attempt 1) |
| lag_orig3 | 9 | 20 | 263/312 | 0 | 0.200 (0.087, 8.56) | 1.12 (0.10, 3.00) | 0.000 | 0.1530 | training (attempt 1) |
| lag_orig3 | 10 | 20 | 249/312 | 0 | 0.006 (0.087, 5.93) | 0.17 (0.10, 3.00) | 0.000 | 0.1046 | training (attempt 1) |
| lag_teach3 | 7 | 20 | 194/312 | 0 | 0.019 (0.087, 0.00) | 0.10 (0.10, 3.00) | 0.000 | 0.0177 | training (attempt 1) |
| lag_teach3 | 8 | 20 | 198/312 | 0 | 0.025 (0.087, 0.00) | 0.13 (0.10, 3.00) | 0.000 | 0.0223 | training (attempt 1) |
| lag_teach3 | 9 | 20 | 199/312 | 0 | 0.013 (0.087, 0.00) | 0.16 (0.10, 3.00) | 0.000 | 0.0179 | training (attempt 1) |
| lag_teach3 | 10 | 20 | 209/312 | 0 | 0.000 (0.087, 0.00) | 0.01 (0.10, 3.00) | 0.000 | 0.0178 | training (attempt 1) |

Failures: {}


