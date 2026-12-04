# Constrained training - status (Fri 04 Dec 2026 04:48 server time)

Phase: **training**. Started Wed 02 Dec 10:47. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 7 | 20 | 134/312 | 0 | 0.062 (0.087, 6.91) | 0.04 (0.10, 3.00) | 0.000 | 0.0875 | training (attempt 1) |
| lag_orig3 | 8 | 20 | 137/312 | 0 | 0.069 (0.087, 7.69) | 0.01 (0.10, 2.42) | 0.000 | 0.0820 | training (attempt 1) |
| lag_orig3 | 9 | 20 | 127/312 | 0 | 0.087 (0.087, 7.23) | 0.07 (0.10, 3.00) | 0.000 | 0.1231 | training (attempt 1) |
| lag_orig3 | 10 | 20 | 115/312 | 0 | 0.094 (0.087, 8.62) | 0.37 (0.10, 3.00) | 0.000 | 0.1232 | training (attempt 1) |
| lag_teach3 | 7 | 20 | 85/312 | 0 | 0.050 (0.087, 0.00) | 0.07 (0.10, 3.00) | 0.000 | 0.0125 | training (attempt 1) |
| lag_teach3 | 8 | 20 | 88/312 | 0 | 0.050 (0.087, 0.00) | 0.35 (0.10, 3.00) | 0.000 | 0.0161 | training (attempt 1) |
| lag_teach3 | 9 | 20 | 90/312 | 0 | 0.013 (0.087, 0.00) | 0.30 (0.10, 3.00) | 0.000 | 0.0166 | training (attempt 1) |
| lag_teach3 | 10 | 20 | 96/312 | 0 | 0.144 (0.087, 0.41) | 0.55 (0.10, 3.00) | 0.000 | 0.0184 | training (attempt 1) |

Failures: {}


