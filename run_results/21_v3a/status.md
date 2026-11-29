# Constrained training - status (Sun 29 Nov 2026 23:19 server time)

Phase: **training**. Started Sat 28 Nov 23:17. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 1 | 15 | 147/312 | 0 | 0.167 (0.320, 2.25) | 0.01 (0.10, 3.00) | 0.000 | 0.0795 | training (attempt 1) |
| lag_orig3 | 2 | 15 | 164/312 | 0 | 0.225 (0.320, 6.07) | 0.02 (0.10, 2.66) | 0.000 | 0.0666 | training (attempt 1) |
| lag_orig3 | 3 | 15 | 146/312 | 0 | 0.325 (0.320, 5.61) | 0.30 (0.10, 3.00) | 0.000 | 0.0974 | training (attempt 1) |
| lag_orig3 | 4 | 15 | 166/312 | 0 | 0.100 (0.320, 4.62) | 0.63 (0.10, 3.00) | 0.000 | 0.0902 | training (attempt 1) |
| lag_orig3 | 5 | 15 | 151/312 | 0 | 0.192 (0.320, 4.89) | 0.09 (0.10, 3.00) | 0.000 | 0.1002 | training (attempt 1) |
| lag_orig3 | 6 | 15 | 157/312 | 0 | 0.275 (0.320, 6.11) | 0.07 (0.10, 3.00) | 0.000 | 0.1244 | training (attempt 1) |
| lag_teach3 | 1 | 15 | 132/312 | 0 | 0.117 (0.320, 0.00) | 0.28 (0.10, 3.00) | 0.000 | 0.0247 | training (attempt 1) |
| lag_teach3 | 2 | 15 | 124/312 | 0 | 0.067 (0.320, 0.00) | 0.25 (0.10, 3.00) | 0.000 | 0.0288 | training (attempt 1) |
| lag_teach3 | 3 | 15 | 130/312 | 0 | 0.092 (0.320, 0.00) | 0.03 (0.10, 3.00) | 0.000 | 0.0294 | training (attempt 1) |
| lag_teach3 | 4 | 15 | 132/312 | 0 | 0.050 (0.320, 0.00) | 0.05 (0.10, 3.00) | 0.000 | 0.0285 | training (attempt 1) |
| lag_teach3 | 5 | 15 | 137/312 | 0 | 0.050 (0.320, 0.00) | 0.31 (0.10, 3.00) | 0.000 | 0.0329 | training (attempt 1) |
| lag_teach3 | 6 | 15 | 129/312 | 0 | 0.083 (0.320, 0.00) | 0.17 (0.10, 3.00) | 0.000 | 0.0365 | training (attempt 1) |

Failures: {}


