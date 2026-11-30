# Constrained training - status (Mon 30 Nov 2026 23:19 server time)

Phase: **training**. Started Sat 28 Nov 23:17. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 1 | 20 | 76/312 | 0 | 0.113 (0.087, 5.47) | 0.35 (0.10, 3.00) | 0.000 | 0.1090 | training (attempt 1) |
| lag_orig3 | 2 | 20 | 98/312 | 0 | 0.000 (0.087, 5.69) | 0.16 (0.10, 3.00) | 0.000 | 0.0692 | training (attempt 1) |
| lag_orig3 | 3 | 20 | 75/312 | 0 | 0.219 (0.087, 5.45) | 0.17 (0.10, 3.00) | 0.000 | 0.0792 | training (attempt 1) |
| lag_orig3 | 4 | 20 | 95/312 | 0 | 0.237 (0.087, 7.25) | 0.19 (0.10, 3.00) | 0.000 | 0.0743 | training (attempt 1) |
| lag_orig3 | 5 | 20 | 75/312 | 0 | 0.206 (0.087, 6.14) | 0.58 (0.10, 3.00) | 0.000 | 0.0859 | training (attempt 1) |
| lag_orig3 | 6 | 20 | 84/312 | 0 | 0.113 (0.087, 6.05) | 1.07 (0.10, 3.00) | 0.000 | 0.1186 | training (attempt 1) |
| lag_teach3 | 1 | 20 | 56/312 | 0 | 0.000 (0.087, 0.00) | 0.03 (0.10, 3.00) | 0.000 | 0.0160 | training (attempt 1) |
| lag_teach3 | 2 | 20 | 53/312 | 0 | 0.069 (0.087, 0.00) | 0.76 (0.10, 3.00) | 0.000 | 0.0129 | training (attempt 1) |
| lag_teach3 | 3 | 20 | 55/312 | 0 | 0.000 (0.087, 0.00) | 0.55 (0.10, 3.00) | 0.000 | 0.0118 | training (attempt 1) |
| lag_teach3 | 4 | 20 | 59/312 | 0 | 0.056 (0.087, 0.00) | 0.88 (0.10, 3.00) | 0.000 | 0.0148 | training (attempt 1) |
| lag_teach3 | 5 | 20 | 61/312 | 0 | 0.044 (0.087, 0.00) | 0.44 (0.10, 3.00) | 0.000 | 0.0169 | training (attempt 1) |
| lag_teach3 | 6 | 20 | 56/312 | 0 | 0.013 (0.087, 0.00) | 0.50 (0.10, 3.00) | 0.000 | 0.0111 | training (attempt 1) |

Failures: {}


