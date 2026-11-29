# Constrained training - status (Sun 29 Nov 2026 17:19 server time)

Phase: **training**. Started Sat 28 Nov 23:17. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 1 | 15 | 78/312 | 0 | 0.175 (0.320, 2.26) | 0.04 (0.10, 2.66) | 0.000 | 0.0814 | training (attempt 1) |
| lag_orig3 | 2 | 15 | 89/312 | 0 | 0.458 (0.320, 7.21) | 0.05 (0.10, 2.96) | 0.000 | 0.0790 | training (attempt 1) |
| lag_orig3 | 3 | 15 | 77/312 | 0 | 0.125 (0.320, 4.63) | 0.08 (0.10, 2.90) | 0.000 | 0.0899 | training (attempt 1) |
| lag_orig3 | 4 | 15 | 91/312 | 0 | 0.492 (0.320, 6.69) | 0.46 (0.10, 3.00) | 0.000 | 0.0872 | training (attempt 1) |
| lag_orig3 | 5 | 15 | 84/312 | 0 | 0.500 (0.320, 5.68) | 0.03 (0.10, 1.81) | 0.000 | 0.0805 | training (attempt 1) |
| lag_orig3 | 6 | 15 | 84/312 | 0 | 0.200 (0.320, 5.68) | 0.09 (0.10, 3.00) | 0.000 | 0.1058 | training (attempt 1) |
| lag_teach3 | 1 | 15 | 69/312 | 0 | 0.483 (0.320, 0.22) | 1.80 (0.10, 3.00) | 0.000 | 0.0258 | training (attempt 1) |
| lag_teach3 | 2 | 15 | 62/312 | 0 | 0.067 (0.320, 0.00) | 0.06 (0.10, 3.00) | 0.000 | 0.0245 | training (attempt 1) |
| lag_teach3 | 3 | 15 | 66/312 | 0 | 0.233 (0.320, 0.00) | 0.03 (0.10, 3.00) | 0.000 | 0.0216 | training (attempt 1) |
| lag_teach3 | 4 | 15 | 68/312 | 0 | 0.225 (0.320, 0.00) | 0.12 (0.10, 3.00) | 0.000 | 0.0239 | training (attempt 1) |
| lag_teach3 | 5 | 15 | 72/312 | 0 | 0.075 (0.320, 0.00) | 0.57 (0.10, 3.00) | 0.000 | 0.0240 | training (attempt 1) |
| lag_teach3 | 6 | 15 | 66/312 | 0 | 0.000 (0.320, 0.00) | 1.48 (0.10, 3.00) | 0.000 | 0.0319 | training (attempt 1) |

Failures: {}


