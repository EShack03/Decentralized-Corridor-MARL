# Constrained training - status (Tue 01 Dec 2026 05:19 server time)

Phase: **training**. Started Sat 28 Nov 23:17. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 1 | 20 | 124/312 | 0 | 0.156 (0.087, 8.49) | 0.57 (0.10, 3.00) | 0.000 | 0.1166 | training (attempt 1) |
| lag_orig3 | 2 | 20 | 148/312 | 0 | 0.244 (0.087, 7.73) | 0.02 (0.10, 2.78) | 0.000 | 0.0806 | training (attempt 1) |
| lag_orig3 | 3 | 20 | 124/312 | 0 | 0.119 (0.087, 7.20) | 0.82 (0.10, 3.00) | 0.000 | 0.1058 | training (attempt 1) |
| lag_orig3 | 4 | 20 | 144/312 | 0 | 0.119 (0.087, 7.78) | 0.10 (0.10, 3.00) | 0.000 | 0.0922 | training (attempt 1) |
| lag_orig3 | 5 | 20 | 122/312 | 0 | 0.062 (0.087, 4.45) | 0.08 (0.10, 2.89) | 0.000 | 0.0996 | training (attempt 1) |
| lag_orig3 | 6 | 20 | 132/312 | 0 | 0.037 (0.087, 7.26) | 1.17 (0.10, 3.00) | 0.000 | 0.1131 | training (attempt 1) |
| lag_teach3 | 1 | 20 | 97/312 | 0 | 0.031 (0.087, 0.00) | 0.34 (0.10, 3.00) | 0.000 | 0.0211 | training (attempt 1) |
| lag_teach3 | 2 | 20 | 94/312 | 0 | 0.069 (0.087, 0.00) | 0.22 (0.10, 3.00) | 0.000 | 0.0137 | training (attempt 1) |
| lag_teach3 | 3 | 20 | 94/312 | 0 | 0.019 (0.087, 0.00) | 0.00 (0.10, 3.00) | 0.000 | 0.0162 | training (attempt 1) |
| lag_teach3 | 4 | 20 | 99/312 | 0 | 0.000 (0.087, 0.00) | 0.04 (0.10, 3.00) | 0.000 | 0.0152 | training (attempt 1) |
| lag_teach3 | 5 | 20 | 100/312 | 0 | 0.000 (0.087, 0.00) | 0.50 (0.10, 3.00) | 0.000 | 0.0165 | training (attempt 1) |
| lag_teach3 | 6 | 20 | 97/312 | 0 | 0.081 (0.087, 0.00) | 0.05 (0.10, 3.00) | 0.000 | 0.0137 | training (attempt 1) |

Failures: {}


