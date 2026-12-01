# Constrained training - status (Tue 01 Dec 2026 11:19 server time)

Phase: **training**. Started Sat 28 Nov 23:17. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 1 | 20 | 173/312 | 0 | 0.081 (0.087, 9.72) | 0.55 (0.10, 3.00) | 0.000 | 0.1461 | training (attempt 1) |
| lag_orig3 | 2 | 20 | 198/312 | 0 | 0.069 (0.087, 8.29) | 0.36 (0.10, 3.00) | 0.000 | 0.0932 | training (attempt 1) |
| lag_orig3 | 3 | 20 | 172/312 | 0 | 0.013 (0.087, 7.05) | 0.54 (0.10, 3.00) | 0.000 | 0.0841 | training (attempt 1) |
| lag_orig3 | 4 | 20 | 193/312 | 0 | 0.013 (0.087, 6.72) | 0.23 (0.10, 3.00) | 0.000 | 0.0699 | training (attempt 1) |
| lag_orig3 | 5 | 20 | 170/312 | 0 | 0.062 (0.087, 4.57) | 0.03 (0.10, 3.00) | 0.000 | 0.0980 | training (attempt 1) |
| lag_orig3 | 6 | 20 | 181/312 | 0 | 0.037 (0.087, 8.68) | 0.02 (0.10, 2.74) | 0.000 | 0.0949 | training (attempt 1) |
| lag_teach3 | 1 | 20 | 137/312 | 0 | 0.037 (0.087, 0.00) | 0.85 (0.10, 3.00) | 0.000 | 0.0232 | training (attempt 1) |
| lag_teach3 | 2 | 20 | 136/312 | 0 | 0.031 (0.087, 0.00) | 0.16 (0.10, 3.00) | 0.000 | 0.0202 | training (attempt 1) |
| lag_teach3 | 3 | 20 | 134/312 | 0 | 0.013 (0.087, 0.00) | 1.08 (0.10, 3.00) | 0.000 | 0.0198 | training (attempt 1) |
| lag_teach3 | 4 | 20 | 140/312 | 0 | 0.050 (0.087, 0.00) | 0.14 (0.10, 3.00) | 0.000 | 0.0196 | training (attempt 1) |
| lag_teach3 | 5 | 20 | 140/312 | 0 | 0.050 (0.087, 0.00) | 0.40 (0.10, 3.00) | 0.000 | 0.0212 | training (attempt 1) |
| lag_teach3 | 6 | 20 | 137/312 | 0 | 0.050 (0.087, 0.00) | 0.35 (0.10, 3.00) | 0.000 | 0.0200 | training (attempt 1) |

Failures: {}


