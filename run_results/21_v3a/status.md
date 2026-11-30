# Constrained training - status (Mon 30 Nov 2026 05:19 server time)

Phase: **training**. Started Sat 28 Nov 23:17. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 1 | 15 | 220/312 | 0 | 0.283 (0.320, 0.00) | 0.00 (0.10, 0.62) | 0.000 | 0.0739 | training (attempt 1) |
| lag_orig3 | 2 | 15 | 243/312 | 0 | 0.067 (0.320, 3.27) | 0.03 (0.10, 2.05) | 0.000 | 0.0736 | training (attempt 1) |
| lag_orig3 | 3 | 15 | 221/312 | 0 | 0.142 (0.320, 2.51) | 0.01 (0.10, 1.96) | 0.000 | 0.1107 | training (attempt 1) |
| lag_orig3 | 4 | 15 | 243/312 | 0 | 0.067 (0.320, 1.49) | 0.01 (0.10, 2.36) | 0.000 | 0.0584 | training (attempt 1) |
| lag_orig3 | 5 | 15 | 223/312 | 0 | 0.333 (0.320, 2.50) | 0.70 (0.10, 3.00) | 0.000 | 0.0821 | training (attempt 1) |
| lag_orig3 | 6 | 15 | 230/312 | 0 | 0.058 (0.320, 2.97) | 0.00 (0.10, 2.28) | 0.000 | 0.1149 | training (attempt 1) |
| lag_teach3 | 1 | 15 | 200/312 | 0 | 0.067 (0.320, 0.00) | 0.20 (0.10, 3.00) | 0.000 | 0.0290 | training (attempt 1) |
| lag_teach3 | 2 | 15 | 191/312 | 0 | 0.058 (0.320, 0.00) | 0.04 (0.10, 3.00) | 0.000 | 0.0297 | training (attempt 1) |
| lag_teach3 | 3 | 15 | 198/312 | 0 | 0.083 (0.320, 0.00) | 0.55 (0.10, 3.00) | 0.000 | 0.0324 | training (attempt 1) |
| lag_teach3 | 4 | 15 | 202/312 | 0 | 0.075 (0.320, 0.00) | 0.08 (0.10, 3.00) | 0.000 | 0.0354 | training (attempt 1) |
| lag_teach3 | 5 | 15 | 207/312 | 0 | 0.100 (0.320, 0.00) | 0.01 (0.10, 2.11) | 0.000 | 0.0300 | training (attempt 1) |
| lag_teach3 | 6 | 15 | 197/312 | 0 | 0.025 (0.320, 0.00) | 0.47 (0.10, 3.00) | 0.000 | 0.0333 | training (attempt 1) |

Failures: {}


