# Constrained training - status (Tue 01 Dec 2026 23:19 server time)

Phase: **training**. Started Sat 28 Nov 23:17. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 1 | 20 | 266/312 | 0 | 0.031 (0.087, 8.58) | 0.28 (0.10, 3.00) | 0.000 | 0.1031 | training (attempt 1) |
| lag_orig3 | 2 | 20 | 297/312 | 0 | 0.081 (0.087, 8.96) | 0.23 (0.10, 3.00) | 0.000 | 0.0951 | training (attempt 1) |
| lag_orig3 | 3 | 20 | 265/312 | 0 | 0.075 (0.087, 7.02) | 0.03 (0.10, 3.00) | 0.000 | 0.0993 | training (attempt 1) |
| lag_orig3 | 4 | 20 | 286/312 | 0 | 0.075 (0.087, 4.81) | 0.03 (0.10, 3.00) | 0.000 | 0.0635 | training (attempt 1) |
| lag_orig3 | 5 | 20 | 259/312 | 0 | 0.044 (0.087, 0.19) | 0.19 (0.10, 0.73) | 0.000 | 0.0590 | training (attempt 1) |
| lag_orig3 | 6 | 20 | 273/312 | 0 | 0.037 (0.087, 7.82) | 0.31 (0.10, 3.00) | 0.000 | 0.1152 | training (attempt 1) |
| lag_teach3 | 1 | 20 | 214/312 | 0 | 0.006 (0.087, 0.00) | 0.25 (0.10, 3.00) | 0.000 | 0.0303 | training (attempt 1) |
| lag_teach3 | 2 | 20 | 216/312 | 0 | 0.000 (0.087, 0.00) | 0.04 (0.10, 2.26) | 0.000 | 0.0203 | training (attempt 1) |
| lag_teach3 | 3 | 20 | 211/312 | 0 | 0.013 (0.087, 0.00) | 0.52 (0.10, 3.00) | 0.000 | 0.0212 | training (attempt 1) |
| lag_teach3 | 4 | 20 | 217/312 | 0 | 0.000 (0.087, 0.00) | 0.04 (0.10, 3.00) | 0.000 | 0.0193 | training (attempt 1) |
| lag_teach3 | 5 | 20 | 217/312 | 0 | 0.013 (0.087, 0.00) | 0.27 (0.10, 3.00) | 0.000 | 0.0230 | training (attempt 1) |
| lag_teach3 | 6 | 20 | 217/312 | 0 | 0.138 (0.087, 0.29) | 0.03 (0.10, 3.00) | 0.000 | 0.0207 | training (attempt 1) |

Failures: {}


