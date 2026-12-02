# Constrained training - status (Wed 02 Dec 2026 16:47 server time)

Phase: **training**. Started Wed 02 Dec 10:47. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 7 | 10 | 220/312 | 0 | 0.500 (1.600, 2.34) | 0.50 (0.10, 3.00) | 0.000 | 0.1855 | training (attempt 1) |
| lag_orig3 | 8 | 10 | 217/312 | 0 | 1.075 (1.600, 3.06) | 0.40 (0.10, 3.00) | 0.000 | 0.1846 | training (attempt 1) |
| lag_orig3 | 9 | 10 | 212/312 | 0 | 0.975 (1.600, 4.09) | 0.55 (0.10, 3.00) | 0.000 | 0.1688 | training (attempt 1) |
| lag_orig3 | 10 | 10 | 201/312 | 0 | 0.775 (1.600, 2.71) | 0.08 (0.10, 2.36) | 0.000 | 0.1885 | training (attempt 1) |
| lag_teach3 | 7 | 10 | 189/312 | 0 | 1.275 (1.600, 0.00) | 0.95 (0.10, 3.00) | 0.000 | 0.1287 | training (attempt 1) |
| lag_teach3 | 8 | 10 | 182/312 | 0 | 0.912 (1.600, 0.00) | 2.45 (0.10, 3.00) | 0.000 | 0.1051 | training (attempt 1) |
| lag_teach3 | 9 | 10 | 182/312 | 0 | 1.062 (1.600, 0.00) | 0.63 (0.10, 3.00) | 0.000 | 0.1032 | training (attempt 1) |
| lag_teach3 | 10 | 10 | 185/312 | 0 | 1.000 (1.600, 0.00) | 1.01 (0.10, 3.00) | 0.000 | 0.1018 | training (attempt 1) |

Failures: {}


