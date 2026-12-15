#!/usr/bin/env python3
"""
[ES] added 11 Dec 2026 - finer Gaussian noise sweep for the final system (descriptive; pre-registered
11 Dec 2026, noise-sweep pre-registration). No filter or policy setting changes because of these results.

Why: the sensing robustness test (16 Nov, tags EXPS_* / NS_EXPS*) used position-error levels 15 / 50 / 100 m only,
so the operating envelope is known to pass at 50 m and fail at 100 m but not where in between. The new levels sit
on the ADS-B accuracy categories (FAA AC 20-165B, Table A-1: NACp 8 = 95 % bound < 92.6 m, NACp 7 < 185.2 m).
With a Gaussian error of standard deviation s on each axis, 95 % of horizontal errors fall within 2.4477 s, so
s = 37.8 m is just inside NACp 8 (the 14 CFR 91.227 minimum) and s = 75.6 m just inside NACp 7.

Runs: 30 aircraft, evaluation seeds 1-3, 30 episodes of 450 s, on the six layouts of the robustness test (single
and sequential with goal points hidden, merge, merge-sequential, triple merge, successive joins), at position
error s = 0, 15, 25, 37.8, 50, 75.6, 100, 150 m, every level in this one batch with the current code:
  NZkf{s}    final filter, policy and filter sharing the sensed picture (the 16 Nov command; checked: the
             rebuilt 50 m command reproduces NS_EXPSkfn50 triple merge seed 1 exactly)                144 runs
  NZnone{s}  policy alone on the sensed picture, through the same receiver as the filter (ground-velocity
             broadcasts, Kalman tracker, latency compensation). The 16 Nov policy-alone runs used a receiver
             setting that is not recorded, so the whole policy-alone curve is re-run in this stated setting. 144 runs
Velocity error: linear interpolation of the earlier pairs (15 m, 1 m/s), (50 m, 3 m/s), (100 m, 10 m/s); 150 m
continues the last segment: 25 -> 1.6, 37.8 -> 2.3, 75.6 -> 6.6, 150 -> 17.0 m/s. No delay.

Results: run_results/25_noise_sweep (status.md, timing.csv), pushed at the end with --push. Resumes if re-run.
About 4 h on 20 workers (CPU only).
  Check:  .venv/bin/python noise_sweep.py --dry_run ;  .venv/bin/python noise_sweep.py --smoke
  Launch: ulimit -n 65536; OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup setsid .venv/bin/python -u noise_sweep.py --push \
              > noise_sweep_chain.log 2>&1 &
"""
import argparse, csv, glob, re, shutil, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import eval_settings as H

OUT = Path("run_results/25_noise_sweep")
LAYS = ["seq", "single", "merge", "mergeseq", "triple", "joins"]
N, SEEDS, EPS = 30, (1, 2, 3), 30
LEVELS = [0, 15, 25, 37.8, 50, 75.6, 100, 150]          # position error s per axis, m
FROM = "--sense_pos_sigma 0 --sense_vel_sigma 0 --sense_delay 0"
RECEIVER = " --sense_ground_vel --sense_kalman --sense_compensate"
SHORT = {"merge": "merge"}   # file-name key of the results writer (eval_metrics._SCENARIO_SHORT)
LOCK = threading.Lock()


def vel_sigma(s):
    if s == 0: return 0.0
    return round(float(np.interp(s, [15, 50, 100], [1, 3, 10])) if s <= 100 else 10 + (s - 100) * 7 / 50, 1)


def lvl(s):
    return f"{s:g}".replace(".", "p")


def log(m):
    print(f"[noise {time.strftime('%d %b %H:%M')}] {m}", flush=True)


def jobs():
    assert FROM in H.FINAL, "FINAL changed: update FROM"
    J = []
    for lay in LAYS:
        for sd in SEEDS:
            for cfg in ("kf", "none"):
                for s in LEVELS:
                    sig = f"--sense_pos_sigma {s:g} --sense_vel_sigma {vel_sigma(s):g} --sense_delay 0"
                    extra = (H.FINAL.replace(FROM, sig) + " --policy_sense") if cfg == "kf" else (" --policy_sense " + sig + RECEIVER)
                    tag = f"NZ{cfg}{lvl(s)}_tanh"
                    cmd = f"{H.PY} -u onpolicy/scripts/eval_mpe.py " + H.BASE.format(
                        md="model_weights", sc=H.SC[lay], n=N, L=H.eplen(lay, N), E=EPS, s=sd, t=tag, slug="original") + extra
                    J.append(dict(cmd=cmd, tag=tag, lay=lay, seed=sd, cfg=cfg, s=s, w=(2 if cfg == "kf" else 1)))
    return J


def exists(j):
    keys = [SHORT[j["lay"]]] if j["lay"] in SHORT else H.file_keys(j["lay"])     # current and pre-15-Dec names
    pats = [f"{j['tag']}_original_*_{key}N{N}_{EPS}ep_seed{j['seed']}_*.txt" for key in keys]
    return any("perep" not in f for pat in pats for f in glob.glob(pat) + glob.glob(str(OUT / pat)))


def file_finished(final=False):
    OUT.mkdir(parents=True, exist_ok=True); n = 0
    for f in glob.glob("NZ*_tanh_*.txt"):
        c = f[:-4] + "_perep.csv"
        if Path(c).exists() and (final or time.time() - Path(c).stat().st_mtime > 120):
            shutil.move(f, OUT / f); shutil.move(c, OUT / c); n += 1
    return n


def write_status(a, st):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "status.md").write_text(f"# Noise sweep - status ({time.strftime('%a %d %b %Y %H:%M')} server time)\n\n"
                                   f"Phase: **{st['phase']}**. {a.workers} workers. Pre-registration: noise-sweep pre-registration, 11 Dec 2026.\n\n"
                                   f"Runs finished: {st['done']} / {st['total']}; failed: {st['failed']}.\n")


def smoke(a):
    J = [j for j in jobs() if j["seed"] == 1 and j["lay"] in ("merge", "triple") and j["s"] in (0, 37.8, 75.6, 150)]
    J = [dict(j, cmd=re.sub(r"--render_episodes \d+", "--render_episodes 1", re.sub(r"--episode_length \d+", "--episode_length 25", j["cmd"])).replace("_tanh", "_smoketest")) for j in J]
    def one(j):
        rc = H.sh(j["cmd"], "noise_smoke.log")
        log(f"smoke {j['cfg']:4s} {j['lay']:7s} sigma {j['s']:>5g} m / {vel_sigma(j['s']):>4g} m/s -> {'ok' if rc == 0 else 'FAILED'}")
        return rc
    with ThreadPoolExecutor(2) as ex: codes = list(ex.map(one, J))
    for f in glob.glob("*_smoketest*"): Path(f).unlink(missing_ok=True)
    log(f"smoke test: {sum(c == 0 for c in codes)} ok, {sum(c != 0 for c in codes)} failed (details: noise_smoke.log)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--push", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if not Path("train_lag.py").exists(): raise SystemExit("run from the repo root")
    if a.smoke: return smoke(a)
    J = jobs(); total = len(J); J = [j for j in J if not exists(j)]
    J.sort(key=lambda j: (-j["w"], -j["s"]))
    log(f"queue: {len(J)} of {total} runs (kf {sum(j['cfg'] == 'kf' for j in J)}, policy alone {sum(j['cfg'] == 'none' for j in J)})")
    if a.dry_run:
        for j in J[:1] + [j for j in J if j["cfg"] == "none"][:1]: log("   " + j["cmd"])
        return
    st = {"phase": "evaluation", "done": 0, "total": len(J), "failed": 0}; write_status(a, st)
    tf = OUT / "timing.csv"
    def one(j):
        t0 = time.time(); rc = H.sh(j["cmd"], "noise_eval.log"); dt = time.time() - t0
        with LOCK:
            st["done"] += 1; st["failed"] += rc != 0; new = not tf.exists()
            with open(tf, "a", newline="") as f:
                w = csv.writer(f)
                if new: w.writerow(["tag", "layout", "seed", "pos_sigma_m", "vel_sigma_ms", "minutes", "return_code"])
                w.writerow([j["tag"], j["lay"], j["seed"], j["s"], vel_sigma(j["s"]), f"{dt / 60:.1f}", rc])
            file_finished(); write_status(a, st)
        return rc
    with ThreadPoolExecutor(a.workers) as ex: list(ex.map(one, J))
    st["phase"] = "DONE"
    with LOCK: n = file_finished(final=True); write_status(a, st)
    H.git_push([str(OUT)], f"Results: noise sweep ({st['done']} runs, {st['failed']} failed)", a)
    log(f"DONE ({n} result files filed in {OUT})")


if __name__ == "__main__":
    main()
