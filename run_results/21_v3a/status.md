# Constrained training - status (Sun 29 Nov 2026 11:19 server time)

Phase: **training**. Started Sat 28 Nov 23:17. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 1 | 15 | 6/312 | 0 | 0.875 (0.320, 1.60) | 0.01 (0.10, 0.00) | 0.000 | 0.0023 | training (attempt 1) |
| lag_orig3 | 2 | 15 | 14/312 | 0 | 0.792 (0.320, 1.90) | 0.00 (0.10, 0.24) | 0.000 | 0.0212 | training (attempt 1) |
| lag_orig3 | 3 | 15 | 6/312 | 0 | 1.392 (0.320, 1.60) | 0.00 (0.10, 0.00) | 0.000 | 0.0024 | training (attempt 1) |
| lag_orig3 | 4 | 15 | 15/312 | 0 | 0.217 (0.320, 1.46) | 0.23 (0.10, 1.42) | 0.000 | 0.0346 | training (attempt 1) |
| lag_orig3 | 5 | 15 | 14/312 | 0 | 0.925 (0.320, 1.90) | 0.27 (0.10, 1.68) | 0.000 | 0.0364 | training (attempt 1) |
| lag_orig3 | 6 | 15 | 13/312 | 0 | 0.617 (0.320, 1.15) | 0.05 (0.10, 1.06) | 0.000 | 0.0407 | training (attempt 1) |
| lag_teach3 | 1 | 15 | 3/312 | 1 | 0.308 (0.320, 0.00) | 0.04 (0.10, 0.00) | 0.000 | 0.0000 | training (attempt 1) |
| lag_teach3 | 2 | 10 | 304/312 | 0 | 0.312 (1.600, 0.00) | 0.17 (0.10, 3.00) | 0.000 | 0.1082 | training (attempt 1) |
| lag_teach3 | 3 | 10 | 310/312 | 0 | 0.312 (1.600, 0.00) | 0.14 (0.10, 3.00) | 0.000 | 0.1246 | training (attempt 1) |
| lag_teach3 | 4 | 15 | 0/312 | | | | | | training (attempt 1) |
| lag_teach3 | 5 | 15 | 4/312 | 1 | 0.883 (0.320, 0.00) | 0.10 (0.10, 0.00) | 0.000 | 0.0000 | training (attempt 1) |
| lag_teach3 | 6 | 15 | 0/312 | | | | | | training (attempt 1) |

Failures: {}


