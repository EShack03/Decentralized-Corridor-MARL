# Constrained training - status (Thu 03 Dec 2026 10:48 server time)

Phase: **training**. Started Wed 02 Dec 10:47. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 7 | 15 | 228/312 | 0 | 0.158 (0.320, 3.22) | 0.39 (0.10, 3.00) | 0.000 | 0.0916 | training (attempt 1) |
| lag_orig3 | 8 | 15 | 224/312 | 0 | 0.142 (0.320, 1.56) | 0.03 (0.10, 2.25) | 0.000 | 0.0609 | training (attempt 1) |
| lag_orig3 | 9 | 15 | 221/312 | 0 | 0.150 (0.320, 1.52) | 0.00 (0.10, 3.00) | 0.000 | 0.0640 | training (attempt 1) |
| lag_orig3 | 10 | 15 | 203/312 | 0 | 0.258 (0.320, 1.53) | 0.03 (0.10, 1.05) | 0.000 | 0.0791 | training (attempt 1) |
| lag_teach3 | 7 | 15 | 178/312 | 0 | 0.117 (0.320, 0.00) | 0.45 (0.10, 3.00) | 0.000 | 0.0316 | training (attempt 1) |
| lag_teach3 | 8 | 15 | 179/312 | 0 | 0.083 (0.320, 0.00) | 0.05 (0.10, 3.00) | 0.000 | 0.0299 | training (attempt 1) |
| lag_teach3 | 9 | 15 | 182/312 | 0 | 0.042 (0.320, 0.00) | 0.06 (0.10, 3.00) | 0.000 | 0.0308 | training (attempt 1) |
| lag_teach3 | 10 | 15 | 186/312 | 0 | 0.058 (0.320, 0.00) | 0.04 (0.10, 2.84) | 0.000 | 0.0322 | training (attempt 1) |

Failures: {}


