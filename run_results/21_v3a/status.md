# Constrained training - status (Mon 30 Nov 2026 11:19 server time)

Phase: **training**. Started Sat 28 Nov 23:17. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 1 | 15 | 294/312 | 0 | 0.092 (0.320, 0.00) | 0.00 (0.10, 0.00) | 0.000 | 0.0755 | training (attempt 1) |
| lag_orig3 | 2 | 20 | 4/312 | 1 | 0.400 (0.087, 0.00) | 0.04 (0.10, 0.00) | 0.000 | 0.0000 | training (attempt 1) |
| lag_orig3 | 3 | 15 | 294/312 | 0 | 0.208 (0.320, 0.00) | 0.00 (0.10, 1.41) | 0.000 | 0.0611 | training (attempt 1) |
| lag_orig3 | 4 | 20 | 2/312 | 1 | 0.231 (0.087, 0.00) | 0.00 (0.10, 0.00) | 0.000 | 0.0000 | training (attempt 1) |
| lag_orig3 | 5 | 15 | 294/312 | 0 | 0.200 (0.320, 0.00) | 0.56 (0.10, 2.05) | 0.000 | 0.0835 | training (attempt 1) |
| lag_orig3 | 6 | 15 | 302/312 | 0 | 0.275 (0.320, 0.00) | 0.01 (0.10, 0.00) | 0.000 | 0.0930 | training (attempt 1) |
| lag_teach3 | 1 | 15 | 268/312 | 0 | 0.092 (0.320, 0.00) | 1.16 (0.10, 3.00) | 0.000 | 0.0370 | training (attempt 1) |
| lag_teach3 | 2 | 15 | 258/312 | 0 | 0.125 (0.320, 0.00) | 0.09 (0.10, 3.00) | 0.000 | 0.0403 | training (attempt 1) |
| lag_teach3 | 3 | 15 | 266/312 | 0 | 0.083 (0.320, 0.00) | 0.53 (0.10, 3.00) | 0.000 | 0.0323 | training (attempt 1) |
| lag_teach3 | 4 | 15 | 273/312 | 0 | 0.067 (0.320, 0.00) | 0.66 (0.10, 3.00) | 0.000 | 0.0375 | training (attempt 1) |
| lag_teach3 | 5 | 15 | 277/312 | 0 | 0.033 (0.320, 0.00) | 0.03 (0.10, 2.50) | 0.000 | 0.0391 | training (attempt 1) |
| lag_teach3 | 6 | 15 | 265/312 | 0 | 0.075 (0.320, 0.00) | 0.40 (0.10, 3.00) | 0.000 | 0.0413 | training (attempt 1) |

Failures: {}


