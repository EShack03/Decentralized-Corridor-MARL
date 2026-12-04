# Constrained training - status (Fri 04 Dec 2026 10:48 server time)

Phase: **training**. Started Wed 02 Dec 10:47. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 7 | 20 | 201/312 | 0 | 0.119 (0.087, 7.69) | 0.87 (0.10, 3.00) | 0.000 | 0.1182 | training (attempt 1) |
| lag_orig3 | 8 | 20 | 205/312 | 0 | 0.119 (0.087, 9.07) | 0.07 (0.10, 3.00) | 0.000 | 0.0834 | training (attempt 1) |
| lag_orig3 | 9 | 20 | 195/312 | 0 | 0.206 (0.087, 9.14) | 0.44 (0.10, 3.00) | 0.000 | 0.1472 | training (attempt 1) |
| lag_orig3 | 10 | 20 | 183/312 | 0 | 0.019 (0.087, 7.77) | 0.38 (0.10, 3.00) | 0.000 | 0.1275 | training (attempt 1) |
| lag_teach3 | 7 | 20 | 140/312 | 0 | 0.025 (0.087, 0.00) | 0.41 (0.10, 3.00) | 0.000 | 0.0156 | training (attempt 1) |
| lag_teach3 | 8 | 20 | 144/312 | 0 | 0.025 (0.087, 0.00) | 0.04 (0.10, 3.00) | 0.000 | 0.0219 | training (attempt 1) |
| lag_teach3 | 9 | 20 | 145/312 | 0 | 0.000 (0.087, 0.00) | 0.32 (0.10, 3.00) | 0.000 | 0.0188 | training (attempt 1) |
| lag_teach3 | 10 | 20 | 153/312 | 0 | 0.019 (0.087, 0.00) | 0.16 (0.10, 3.00) | 0.000 | 0.0190 | training (attempt 1) |

Failures: {}


