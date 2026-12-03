# Constrained training - status (Thu 03 Dec 2026 04:48 server time)

Phase: **training**. Started Wed 02 Dec 10:47. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 7 | 15 | 137/312 | 0 | 0.317 (0.320, 6.45) | 0.88 (0.10, 3.00) | 0.000 | 0.0940 | training (attempt 1) |
| lag_orig3 | 8 | 15 | 134/312 | 0 | 0.225 (0.320, 5.43) | 0.90 (0.10, 3.00) | 0.000 | 0.0895 | training (attempt 1) |
| lag_orig3 | 9 | 15 | 131/312 | 0 | 0.292 (0.320, 6.30) | 0.14 (0.10, 3.00) | 0.000 | 0.0784 | training (attempt 1) |
| lag_orig3 | 10 | 15 | 118/312 | 0 | 0.042 (0.320, 4.09) | 0.02 (0.10, 3.00) | 0.000 | 0.0815 | training (attempt 1) |
| lag_teach3 | 7 | 15 | 101/312 | 0 | 0.142 (0.320, 0.00) | 0.03 (0.10, 3.00) | 0.000 | 0.0292 | training (attempt 1) |
| lag_teach3 | 8 | 15 | 99/312 | 0 | 0.050 (0.320, 0.00) | 0.07 (0.10, 3.00) | 0.000 | 0.0218 | training (attempt 1) |
| lag_teach3 | 9 | 15 | 101/312 | 0 | 0.033 (0.320, 0.00) | 0.09 (0.10, 3.00) | 0.000 | 0.0243 | training (attempt 1) |
| lag_teach3 | 10 | 15 | 103/312 | 0 | 0.208 (0.320, 0.00) | 0.47 (0.10, 3.00) | 0.000 | 0.0313 | training (attempt 1) |

Failures: {}


