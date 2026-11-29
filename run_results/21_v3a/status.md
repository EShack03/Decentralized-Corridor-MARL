# Constrained training - status (Sun 29 Nov 2026 05:17 server time)

Phase: **training**. Started Sat 28 Nov 23:17. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 1 | 10 | 165/312 | 0 | 1.312 (1.600, 3.81) | 0.31 (0.10, 3.00) | 0.000 | 0.1905 | training (attempt 1) |
| lag_orig3 | 2 | 10 | 174/312 | 0 | 0.688 (1.600, 4.69) | 0.31 (0.10, 3.00) | 0.000 | 0.1997 | training (attempt 1) |
| lag_orig3 | 3 | 10 | 166/312 | 0 | 0.800 (1.600, 3.52) | 0.17 (0.10, 3.00) | 0.000 | 0.1658 | training (attempt 1) |
| lag_orig3 | 4 | 10 | 179/312 | 0 | 0.087 (1.600, 5.72) | 1.73 (0.10, 3.00) | 0.000 | 0.2069 | training (attempt 1) |
| lag_orig3 | 5 | 10 | 178/312 | 0 | 1.275 (1.600, 5.18) | 0.68 (0.10, 3.00) | 0.000 | 0.1811 | training (attempt 1) |
| lag_orig3 | 6 | 10 | 179/312 | 0 | 0.812 (1.600, 3.83) | 0.02 (0.10, 3.00) | 0.000 | 0.2019 | training (attempt 1) |
| lag_teach3 | 1 | 10 | 163/312 | 0 | 1.600 (1.600, 0.00) | 1.47 (0.10, 3.00) | 0.000 | 0.1091 | training (attempt 1) |
| lag_teach3 | 2 | 10 | 158/312 | 0 | 1.100 (1.600, 0.00) | 0.09 (0.10, 3.00) | 0.000 | 0.0977 | training (attempt 1) |
| lag_teach3 | 3 | 10 | 159/312 | 0 | 0.875 (1.600, 0.00) | 0.82 (0.10, 3.00) | 0.000 | 0.0957 | training (attempt 1) |
| lag_teach3 | 4 | 10 | 158/312 | 0 | 1.050 (1.600, 0.00) | 4.03 (0.10, 3.00) | 0.000 | 0.1055 | training (attempt 1) |
| lag_teach3 | 5 | 10 | 163/312 | 0 | 1.550 (1.600, 0.00) | 1.74 (0.10, 3.00) | 0.000 | 0.0980 | training (attempt 1) |
| lag_teach3 | 6 | 10 | 161/312 | 0 | 0.613 (1.600, 0.00) | 0.40 (0.10, 3.00) | 0.000 | 0.0927 | training (attempt 1) |

Failures: {}


