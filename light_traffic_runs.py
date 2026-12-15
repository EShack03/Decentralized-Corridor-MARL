#!/usr/bin/env python3
"""
[ES] added 10 Dec 2026 - light-traffic runs: 3 and 5 aircraft, and the paper's original layouts (round-3
pre-registration, Amendment 3: descriptive only, not used to choose the final system). Was v3_lowdensity.py until
15 Dec 2026.

Why: the confirmation runs start at 10 aircraft (sequential at 5). The original policy was trained at 5 aircraft
and the corridor paper reports 3, 5 and 10 aircraft. This set shows (a) whether the retrained policies still
behave when traffic is light, and (b) the original policy on the paper's own layouts.

1. WAIT       until the confirmation runs are DONE (run_results/22_v3_confirm/status.md), unless --no_wait.
2. EVALUATE   evaluation seed 11, 100 episodes, the same settings as the confirmation runs:
                the original policy and the four shortlisted policies (run_results/22_v3_confirm/shortlist.json):
                  single, sequential (hidden goals), merge, merge-sequential at 3 and 5 aircraft
                  (sequential 5 is already in the confirmation runs, so it is not repeated),
                  alone (LDA) and with the final filter (LDF, intervention rate logged);           70 runs
                the original policy alone on the paper's original single and sequential layouts at 3, 5 and 10
                  aircraft, 200 s episodes as in the paper's evaluation code (PAP);                   6 runs
              Result files carry the training seed in the policy name (lagorig3s3, ...), so nothing can
              overwrite anything, and use their own tags, so the confirmation scripts never touch them.
3. STATUS     finished results are filed in run_results/24_v3_lowdensity with status.md and timing.csv,
              committed and pushed at the end (--push).
Re-running resumes (existing result files are skipped).

Launch (repo root; it waits for the confirmation runs):
  ulimit -n 65536; OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup setsid .venv/bin/python -u light_traffic_runs.py --push \
      > light_traffic_runs.log 2>&1 &
Check first:  .venv/bin/python light_traffic_runs.py --dry_run
"""
import argparse
import csv
import glob
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import eval_settings as H

OUT = Path("run_results/24_v3_lowdensity")
CONFIRM = Path("run_results/22_v3_confirm")
TAGS = ("LDA_tanh", "LDF_tanh", "PAP_tanh")
GRID = [(l, n) for l in ("single", "seq", "merge", "mergeseq") for n in (3, 5) if (l, n) != ("seq", 5)]
PAPER = {"paper_single": "working_three_phase_graph", "paper_seq": "three_phase_graph_sequential"}
PAPER_N = (3, 5, 10)
# file-name key the results writer uses (eval_metrics._SCENARIO_SHORT)
SHORT = {"working_three_phase_graph": "single", "three_phase_graph_sequential": "seq", "three_phase_graph_merge": "merge"}
LOCK = threading.Lock()


def log(msg):
    print(f"[lowdens {time.strftime('%d %b %H:%M')}] {msg}", flush=True)


def scen(lay):
    return PAPER.get(lay) or H.SC[lay]


def jobs_for(a, md, slug):
    fin = H.FINAL + " --filter_log_interventions"
    J = []

    def add(tag, lay, n, L, flags):
        cmd = f"{H.PY} -u onpolicy/scripts/eval_mpe.py " + H.BASE.format(
            md=md, sc=scen(lay), n=n, L=L, E=a.episodes, s=a.eval_seed, t=tag, slug=slug) + flags
        J.append((n * L, cmd, tag, slug, lay, n))
    for lay, n in GRID:
        add("LDA_tanh", lay, n, H.eplen(lay, n), "")
        add("LDF_tanh", lay, n, H.eplen(lay, n), fin)
    return J


def paper_jobs(a):
    return [(n * 200, f"{H.PY} -u onpolicy/scripts/eval_mpe.py " + H.BASE.format(
        md=a.model_dir, sc=scen(lay), n=n, L=200, E=a.episodes, s=a.eval_seed, t="PAP_tanh", slug="original"),
        "PAP_tanh", "original", lay, n) for lay in PAPER for n in PAPER_N]


def exists(tag, slug, lay, n, eval_seed):
    sc = scen(lay)
    pat = f"{tag}_{slug}_*_{SHORT.get(sc, sc)}N{n}_*seed{eval_seed}_*.txt"
    return any("perep" not in f for f in glob.glob(pat) + glob.glob(str(OUT / pat)))


def file_finished(final=False):
    OUT.mkdir(parents=True, exist_ok=True)
    moved = 0
    for t in TAGS:
        for f in glob.glob(f"{t}_*.txt"):
            csvf = f[:-4] + "_perep.csv"
            if Path(csvf).exists() and (final or time.time() - Path(csvf).stat().st_mtime > 120):
                shutil.move(f, OUT / f); shutil.move(csvf, OUT / csvf); moved += 1
    return moved


def write_status(a, st):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "status.md").write_text("\n".join([
        f"# Light-traffic runs - status ({time.strftime('%a %d %b %Y %H:%M')} server time)", "",
        f"Phase: **{st['phase']}**. Evaluation seed {a.eval_seed}, {a.episodes} episodes per run, {a.workers} workers. "
        "Pre-registration: round 3, Amendment 3 (descriptive only).", "",
        f"Runs finished: {st['done']} / {st['total']}; failed: {st['failed']}.", ""]) + "\n")


def smoke(a):
    import re
    short = json.loads((CONFIRM / "shortlist.json").read_text())
    arm = next(iter(short)); s = short[arm]["shortlist"][0]
    J = jobs_for(a, a.model_dir, "original") + paper_jobs(a)
    J += [j for j in jobs_for(a, str(H.WOUT / arm / f"seed{s}"), f"{H.SLUG[arm]}s{s}") if j[5] == 3]
    J = [(c, re.sub(r"--render_episodes \d+", "--render_episodes 1",
                    re.sub(r"--episode_length \d+", "--episode_length 25", cmd)).replace(f"_tanh", "_smoketest"),
          *r) for c, cmd, *r in J]

    def one(j):
        rc = H.sh(j[1], "light_traffic_smoke.log")
        log(f"smoke {j[2].replace('_tanh', ''):4s} {j[3]:12s} {j[4]:13s} N{j[5]:<3d} -> {'ok' if rc == 0 else 'FAILED'}")
        return rc
    log(f"smoke test: {len(J)} runs, 1 episode of 25 s each")
    with ThreadPoolExecutor(2) as ex:
        codes = list(ex.map(one, J))
    for f in glob.glob("*_smoketest_*") + glob.glob("*_smoketest*"):
        Path(f).unlink(missing_ok=True)
    log(f"smoke test: {sum(c == 0 for c in codes)} ok, {sum(c != 0 for c in codes)} failed "
        f"(details: light_traffic_smoke.log); test files deleted")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_seed", type=int, default=11)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--model_dir", default="model_weights", help="the original policy")
    p.add_argument("--no_wait", action="store_true")
    p.add_argument("--push", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="print the queue, run nothing")
    p.add_argument("--smoke", action="store_true",
                   help="check every layout / aircraft count / filter combination with 1 short episode (original "
                        "policy and one shortlisted policy, 2 workers), then delete the test files; does not wait")
    a = p.parse_args()
    if not Path("train_lag.py").exists():
        raise SystemExit("run from the repo root")
    if a.smoke:
        return smoke(a)

    if not (a.no_wait or a.dry_run):
        while "Phase: **DONE**" not in ((CONFIRM / "status.md").read_text() if (CONFIRM / "status.md").exists() else ""):
            log("waiting for the confirmation runs"); time.sleep(1800)

    short = json.loads((CONFIRM / "shortlist.json").read_text())
    jobs = jobs_for(a, a.model_dir, "original") + paper_jobs(a)
    for arm, v in short.items():
        for s in v["shortlist"]:
            md = H.WOUT / arm / f"seed{s}"
            if not (md / "actor.pt").exists() and not a.dry_run:
                raise SystemExit(f"missing weights: {md}/actor.pt")
            jobs += jobs_for(a, str(md), f"{H.SLUG[arm]}s{s}")
    total_all = len(jobs)
    jobs = [j for j in jobs if not exists(j[2], j[3], j[4], j[5], a.eval_seed)]
    jobs.sort(key=lambda j: -j[0])
    log(f"shortlist {({k: v['shortlist'] for k, v in short.items()})}; queue: {len(jobs)} of {total_all} runs")
    if a.dry_run:
        for j in jobs[:2] + [j for j in jobs if j[2] == "PAP_tanh"][:1] + jobs[-1:]:
            log("   " + j[1])
        return

    st = {"phase": "evaluation", "done": 0, "total": len(jobs), "failed": 0}
    write_status(a, st)
    tfile = OUT / "timing.csv"

    def one(j):
        t0 = time.time()
        rc = H.sh(j[1], "light_traffic_eval.log")
        dt = time.time() - t0
        with LOCK:
            st["done"] += 1; st["failed"] += rc != 0
            new = not tfile.exists()
            with open(tfile, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["tag", "policy", "layout", "aircraft", "episodes", "minutes", "return_code"])
                w.writerow([j[2], j[3], j[4], j[5], a.episodes, f"{dt/60:.1f}", rc])
            file_finished()
            write_status(a, st)
        return rc
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))
    st["phase"] = "DONE"
    with LOCK:
        n = file_finished(final=True)
        write_status(a, st)
    H.git_push([str(OUT)], f"Results: light-traffic runs ({st['done']} runs, {st['failed']} failed)", a)
    log(f"DONE ({n} result files filed in {OUT})")


if __name__ == "__main__":
    main()
