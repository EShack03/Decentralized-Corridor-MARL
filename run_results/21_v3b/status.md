# Constrained training - status (Thu 03 Dec 2026 22:48 server time)

Phase: **training**. Started Wed 02 Dec 10:47. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 7 | 20 | 67/312 | 0 | 0.000 (0.087, 4.18) | 0.09 (0.10, 3.00) | 0.000 | 0.0912 | training (attempt 1) |
| lag_orig3 | 8 | 20 | 68/312 | 0 | 0.231 (0.087, 4.98) | 0.08 (0.10, 2.65) | 0.000 | 0.0631 | training (attempt 1) |
| lag_orig3 | 9 | 20 | 60/312 | 0 | 0.150 (0.087, 5.55) | 1.03 (0.10, 3.00) | 0.000 | 0.1175 | training (attempt 1) |
| lag_orig3 | 10 | 20 | 49/312 | 0 | 0.312 (0.087, 5.40) | 0.21 (0.10, 2.85) | 0.000 | 0.0894 | training (attempt 1) |
| lag_teach3 | 7 | 20 | 30/312 | 0 | 0.056 (0.087, 0.00) | 0.89 (0.10, 3.00) | 0.000 | 0.0086 | training (attempt 1) |
| lag_teach3 | 8 | 20 | 33/312 | 0 | 0.006 (0.087, 0.00) | 0.37 (0.10, 3.00) | 0.000 | 0.0096 | training (attempt 1) |
| lag_teach3 | 9 | 20 | 35/312 | 0 | 0.031 (0.087, 0.00) | 0.04 (0.10, 3.00) | 0.000 | 0.0148 | training (attempt 1) |
| lag_teach3 | 10 | 20 | 39/312 | 0 | 0.013 (0.087, 0.00) | 0.02 (0.10, 3.00) | 0.000 | 0.0111 | training (attempt 1) |

Failures: {}


