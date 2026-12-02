# Constrained training - status (Wed 02 Dec 2026 22:48 server time)

Phase: **training**. Started Wed 02 Dec 10:47. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 7 | 15 | 45/312 | 0 | 0.542 (0.320, 4.62) | 0.10 (0.10, 3.00) | 0.000 | 0.0628 | training (attempt 1) |
| lag_orig3 | 8 | 15 | 43/312 | 0 | 0.833 (0.320, 4.47) | 0.82 (0.10, 3.00) | 0.000 | 0.0884 | training (attempt 1) |
| lag_orig3 | 9 | 15 | 41/312 | 0 | 0.575 (0.320, 4.15) | 0.35 (0.10, 3.00) | 0.000 | 0.0669 | training (attempt 1) |
| lag_orig3 | 10 | 15 | 34/312 | 0 | 0.608 (0.320, 3.55) | 0.38 (0.10, 2.24) | 0.000 | 0.0521 | training (attempt 1) |
| lag_teach3 | 7 | 15 | 24/312 | 0 | 0.033 (0.320, 0.00) | 0.14 (0.10, 2.50) | 0.000 | 0.0145 | training (attempt 1) |
| lag_teach3 | 8 | 15 | 21/312 | 0 | 0.150 (0.320, 0.00) | 0.35 (0.10, 2.60) | 0.000 | 0.0165 | training (attempt 1) |
| lag_teach3 | 9 | 15 | 21/312 | 0 | 0.233 (0.320, 0.00) | 0.01 (0.10, 2.14) | 0.000 | 0.0177 | training (attempt 1) |
| lag_teach3 | 10 | 15 | 23/312 | 0 | 0.233 (0.320, 0.00) | 1.58 (0.10, 2.80) | 0.000 | 0.0189 | training (attempt 1) |

Failures: {}


