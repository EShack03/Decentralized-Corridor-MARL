# Constrained training - status (Mon 30 Nov 2026 17:19 server time)

Phase: **training**. Started Sat 28 Nov 23:17. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 1 | 20 | 31/312 | 0 | 0.294 (0.087, 3.60) | 0.07 (0.10, 0.23) | 0.000 | 0.0976 | training (attempt 1) |
| lag_orig3 | 2 | 20 | 48/312 | 0 | 0.100 (0.087, 4.25) | 1.18 (0.10, 1.86) | 0.000 | 0.0711 | training (attempt 1) |
| lag_orig3 | 3 | 20 | 31/312 | 0 | 0.325 (0.087, 2.19) | 0.47 (0.10, 2.65) | 0.000 | 0.0486 | training (attempt 1) |
| lag_orig3 | 4 | 20 | 46/312 | 0 | 0.106 (0.087, 4.10) | 0.03 (0.10, 1.94) | 0.000 | 0.0424 | training (attempt 1) |
| lag_orig3 | 5 | 20 | 30/312 | 0 | 0.319 (0.087, 3.32) | 0.04 (0.10, 1.58) | 0.000 | 0.0616 | training (attempt 1) |
| lag_orig3 | 6 | 20 | 36/312 | 0 | 0.500 (0.087, 4.10) | 0.13 (0.10, 2.33) | 0.000 | 0.0621 | training (attempt 1) |
| lag_teach3 | 1 | 20 | 17/312 | 0 | 0.081 (0.087, 0.00) | 0.11 (0.10, 1.15) | 0.000 | 0.0073 | training (attempt 1) |
| lag_teach3 | 2 | 20 | 12/312 | 0 | 0.062 (0.087, 0.00) | 0.29 (0.10, 1.70) | 0.000 | 0.0066 | training (attempt 1) |
| lag_teach3 | 3 | 20 | 15/312 | 0 | 0.069 (0.087, 0.00) | 0.13 (0.10, 1.56) | 0.000 | 0.0057 | training (attempt 1) |
| lag_teach3 | 4 | 20 | 19/312 | 0 | 0.056 (0.087, 0.00) | 1.08 (0.10, 2.40) | 0.000 | 0.0072 | training (attempt 1) |
| lag_teach3 | 5 | 20 | 21/312 | 0 | 0.037 (0.087, 0.00) | 0.04 (0.10, 2.05) | 0.000 | 0.0081 | training (attempt 1) |
| lag_teach3 | 6 | 20 | 16/312 | 0 | 0.094 (0.087, 0.00) | 1.40 (0.10, 1.94) | 0.000 | 0.0069 | training (attempt 1) |

Failures: {}


