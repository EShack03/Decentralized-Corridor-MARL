# Constrained training - status (Fri 04 Dec 2026 22:48 server time)

Phase: **training**. Started Wed 02 Dec 10:47. Stages [10, 15, 20], 1000000 steps per stage (~312 updates), 16 workers, episodes 200 s, PPO epochs 4.

| Arm | Seed | Stage | Updates in stage | Warm-up | J sep (budget, lambda) | J corr (budget, lambda) | Fallback | KL | State |
|---|---|---|---|---|---|---|---|---|---|
| lag_orig3 | 7 | all done | 312/312 | 0 | 0.106 (0.087, 5.44) | 0.35 (0.10, 3.00) | 0.000 | 0.1012 | trained |
| lag_orig3 | 8 | all done | 312/312 | 0 | 0.000 (0.087, 3.55) | 0.02 (0.10, 2.72) | 0.000 | 0.0682 | trained |
| lag_orig3 | 9 | all done | 312/312 | 0 | 0.181 (0.087, 6.98) | 1.42 (0.10, 3.00) | 0.000 | 0.1305 | trained |
| lag_orig3 | 10 | all done | 312/312 | 0 | 0.019 (0.087, 4.50) | 0.02 (0.10, 2.22) | 0.000 | 0.1216 | trained |
| lag_teach3 | 7 | 20 | 252/312 | 0 | 0.000 (0.087, 0.00) | 0.04 (0.10, 2.51) | 0.000 | 0.0153 | training (attempt 1) |
| lag_teach3 | 8 | 20 | 257/312 | 0 | 0.119 (0.087, 0.07) | 0.07 (0.10, 3.00) | 0.000 | 0.0211 | training (attempt 1) |
| lag_teach3 | 9 | 20 | 257/312 | 0 | 0.019 (0.087, 0.00) | 0.99 (0.10, 3.00) | 0.000 | 0.0254 | training (attempt 1) |
| lag_teach3 | 10 | 20 | 270/312 | 0 | 0.000 (0.087, 0.00) | 0.04 (0.10, 2.68) | 0.000 | 0.0219 | training (attempt 1) |

Failures: {}


