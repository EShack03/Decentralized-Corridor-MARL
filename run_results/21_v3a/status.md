# Constrained training - status (Tue 01 Dec 2026 17:19 server time)

Phase: **training**. Started Sat 28 Nov 23:17. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 1 | 20 | 220/312 | 0 | 0.075 (0.087, 9.16) | 0.12 (0.10, 3.00) | 0.000 | 0.1226 | training (attempt 1) |
| lag_orig3 | 2 | 20 | 245/312 | 0 | 0.025 (0.087, 8.10) | 0.41 (0.10, 3.00) | 0.000 | 0.0982 | training (attempt 1) |
| lag_orig3 | 3 | 20 | 219/312 | 0 | 0.013 (0.087, 6.75) | 0.62 (0.10, 3.00) | 0.000 | 0.1060 | training (attempt 1) |
| lag_orig3 | 4 | 20 | 240/312 | 0 | 0.075 (0.087, 6.26) | 0.06 (0.10, 2.99) | 0.000 | 0.0748 | training (attempt 1) |
| lag_orig3 | 5 | 20 | 215/312 | 0 | 0.050 (0.087, 2.41) | 0.02 (0.10, 0.95) | 0.000 | 0.0919 | training (attempt 1) |
| lag_orig3 | 6 | 20 | 227/312 | 0 | 0.081 (0.087, 8.56) | 0.46 (0.10, 3.00) | 0.000 | 0.1079 | training (attempt 1) |
| lag_teach3 | 1 | 20 | 176/312 | 0 | 0.069 (0.087, 0.00) | 0.06 (0.10, 3.00) | 0.000 | 0.0270 | training (attempt 1) |
| lag_teach3 | 2 | 20 | 176/312 | 0 | 0.013 (0.087, 0.00) | 1.05 (0.10, 3.00) | 0.000 | 0.0193 | training (attempt 1) |
| lag_teach3 | 3 | 20 | 173/312 | 0 | 0.025 (0.087, 0.00) | 0.20 (0.10, 3.00) | 0.000 | 0.0205 | training (attempt 1) |
| lag_teach3 | 4 | 20 | 179/312 | 0 | 0.000 (0.087, 0.00) | 0.28 (0.10, 3.00) | 0.000 | 0.0207 | training (attempt 1) |
| lag_teach3 | 5 | 20 | 179/312 | 0 | 0.013 (0.087, 0.00) | 0.03 (0.10, 2.28) | 0.000 | 0.0175 | training (attempt 1) |
| lag_teach3 | 6 | 20 | 177/312 | 0 | 0.031 (0.087, 0.00) | 0.43 (0.10, 3.00) | 0.000 | 0.0223 | training (attempt 1) |

Failures: {}


