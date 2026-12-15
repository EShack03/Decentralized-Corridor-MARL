#!/usr/bin/env python3
"""
[ES] added 3 Dec 2026 - round-3 final-choice runs: the confirmation evaluation that chose the final system
(round-3 pre-registration, Amendments 1 and 2). Was v3_confirm.py until 15 Dec 2026.

1. WAIT       until batch 2 has finished (run_results/21_v3b/status.md says DONE), unless --no_wait.
2. SHORTLIST  per arm (lag_orig3 = arm B, lag_teach3 = arm C, round 3), seeds 1-10, policy alone:
                gate (core 20 cases at 10-30 aircraft, paired with the original + filter at the same seed):
                  level 0 meets "matches the original + filter", level 1 passes the success guard, level 2 the rest;
                within a level, rank on adaptability: mean of the ranks of unseen-layout losses and high-density
                (10-episode) losses; tie-breaks: mean of the success ranks, then core losses, then core success.
                Levels are taken in order; the first --top seeds of each arm are shortlisted.
              Written to <out>/shortlist.json (with the full table). --shortlist overrides it.
3. EVALUATE   at a fresh evaluation seed (--eval_seed, default 11), --episodes episodes (default 100) for every run:
                each shortlisted policy and the original policy:
                  core 21 cases, 6 unseen layouts, 15 high-density cases - alone (CFA) and with the filter (CFF);
                  two-way river at 60 / 80 / 100 - with the filter (CFF);
                  core 20 cases + 6 unseen layouts with realistic sensing (50 m position, 3 m/s velocity error,
                  1 s delay; policy and filter share the sensed picture) - with the filter (CFS).
              Every run with the filter logs the filter intervention rate. Longest runs first.
4. STATUS     every --status_hours: finished result files are moved to <out>, status.md and timing.csv
              (wall time of every run) written, committed and pushed (--push).
Re-running resumes (existing result files are skipped).

Launch (repo root, after batch 2 has been launched; it waits for it):
  ulimit -n 65536; OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup setsid .venv/bin/python -u final_choice_runs.py --push \
      > final_choice_runs.log 2>&1 &
Check first:  .venv/bin/python final_choice_runs.py --dry_run --no_wait
"""
import argparse
import csv
import glob
import json
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import eval_settings as H

ARMS = ("lag_orig3", "lag_teach3")
CORE20 = [(l, n) for l, n in H.CORE if n >= 10]
NEWL = ("merge_uturn", "unbal", "river", "triple", "joins", "branch")    # filed with the NS_ prefix
RIVER = [("river", n) for n in (60, 80, 100)]
SENSE_FROM = "--sense_pos_sigma 0 --sense_vel_sigma 0 --sense_delay 0"
SENSE_TO = "--sense_pos_sigma 50 --sense_vel_sigma 3 --sense_delay 1"
TAGS = ("CFA_tanh", "CFF_tanh", "CFS_tanh")
OUT = Path("run_results/22_v3_confirm")
LOCK = threading.Lock()


def log(msg):
    print(f"[confirm {time.strftime('%d %b %H:%M')}] {msg}", flush=True)


def pre(lay):
    return "NS_" if H.old_names.layout_key(lay) in NEWL else ""


# ---------------------------------------------------------------- 2. shortlist (Amendment 1 rule)
def _mean(L, k):
    return float(np.mean([x[k] for x in L]))


def _ranks(vals, higher_better=False):
    """Average ranks, 1 = best."""
    v = np.asarray(vals, float) * (-1 if higher_better else 1)
    order = v.argsort(kind="stable")
    r = np.empty(len(v))
    r[order] = np.arange(1, len(v) + 1)
    for x in np.unique(v):                         # ties share the mean rank
        m = v == x
        r[m] = r[m].mean()
    return r


def seed_row(arm, s, ref_sd):
    sl = H.SLUG[arm]
    pol = [H.read_result("LGA_tanh", sl, l, n, s) for l, n in CORE20]
    ref = [H.ref_core(l, n, s) for l, n in CORE20]
    new = [H.read_result("NS_LGA_tanh", sl, l, n, s) for l, n in H.NEW]
    den = [H.read_result(H.ns_prefix(l) + "LGDA10_tanh", sl, l, n, s) for l, n in H.DENSE15]
    if any(x is None for x in pol + ref + new + den):
        return None
    c1 = all(p["los"] <= 0.1 for p in pol)
    c2 = _mean(pol, "succ") >= _mean(ref, "succ") - 0.5 and all(p["succ"] >= r["succ"] - 2 - ref_sd for p, r in zip(pol, ref))
    c3 = _mean(pol, "conf") >= _mean(ref, "conf") - 0.5
    c4 = _mean(pol, "thr") >= 0.98 * _mean(ref, "thr") and _mean(pol, "comp") <= 1.03 * _mean(ref, "comp")
    return dict(seed=s, level=0 if (c1 and c2 and c3 and c4) else (1 if c2 else 2),
                core_los=_mean(pol, "los"), core_succ=_mean(pol, "succ"),
                new_los=_mean(new, "los"), new_succ=_mean(new, "succ"),
                dense_los=_mean(den, "los"), dense_succ=_mean(den, "succ"))


def shortlist(seeds, top):
    ref_sd = max(np.std([(H.ref_core(l, n, s) or {}).get("succ", np.nan) for s in seeds]) for l, n in CORE20)
    out, missing = {}, []
    for arm in ARMS:
        rows = []
        for s in seeds:
            r = seed_row(arm, s, ref_sd)
            if r is None:
                missing.append(f"{arm} seed {s}")
            else:
                rows.append(r)
        ordered = []
        for lev in (0, 1, 2):
            g = [r for r in rows if r["level"] == lev]
            if not g:
                continue
            los = (_ranks([r["new_los"] for r in g]) + _ranks([r["dense_los"] for r in g])) / 2
            suc = (_ranks([r["new_succ"] for r in g], True) + _ranks([r["dense_succ"] for r in g], True)) / 2
            for r, a_, b_ in zip(g, los, suc):
                r["rank_losses"], r["rank_success"] = float(a_), float(b_)
            ordered += sorted(g, key=lambda r: (r["rank_losses"], r["rank_success"], r["core_los"], -r["core_succ"]))
        out[arm] = dict(shortlist=[r["seed"] for r in ordered[:top]], table=ordered)
    return out, missing


# ---------------------------------------------------------------- 3. evaluation queue
def jobs_for(a, md, slug, s):
    J = []
    fin = H.FINAL + " --filter_log_interventions"
    assert SENSE_FROM in fin, "FINAL changed: update SENSE_FROM"
    sense = fin.replace(SENSE_FROM, SENSE_TO) + " --policy_sense"

    def add(tag, lay, n, flags):
        E = a.episodes
        cmd = f"{H.PY} -u onpolicy/scripts/eval_mpe.py " + H.BASE.format(
            md=md, sc=H.SC[lay], n=n, L=H.eplen(lay, n), E=E, s=s, t=pre(lay) + tag, slug=slug) + flags
        J.append((n * H.eplen(lay, n) * E, cmd, pre(lay) + tag, slug, lay, n, s))
    for lay, n in H.CORE + H.NEW + H.DENSE15:
        add("CFA_tanh", lay, n, "")
        add("CFF_tanh", lay, n, fin)
    for lay, n in RIVER:
        add("CFF_tanh", lay, n, fin)
    for lay, n in CORE20 + H.NEW:
        add("CFS_tanh", lay, n, sense)
    return J


def exists(tag, slug, lay, n, s):
    pats = [f"{tag}_{slug}_*_{key}N{n}_*seed{s}_*.txt" for key in H.file_keys(lay)]   # current and pre-15-Dec names
    return any("perep" not in f for pat in pats for f in glob.glob(pat) + glob.glob(str(OUT / pat)))


def file_finished(final=False):
    """Move finished result pairs (.txt + _perep.csv, the csv is written last) into OUT."""
    OUT.mkdir(parents=True, exist_ok=True)
    moved = 0
    for t in TAGS:
        for p in ("", "NS_"):
            for f in glob.glob(f"{p}{t}_*.txt"):
                csvf = f[:-4] + "_perep.csv"
                if Path(csvf).exists() and (final or time.time() - Path(csvf).stat().st_mtime > 120):
                    shutil.move(f, OUT / f); shutil.move(csvf, OUT / csvf); moved += 1
    return moved


# ---------------------------------------------------------------- 4. status
def write_status(a, st):
    OUT.mkdir(parents=True, exist_ok=True)
    done, total = st["done"], st["total"]
    L = [f"# Round-3 final-choice runs - status ({time.strftime('%a %d %b %Y %H:%M')} server time)", "",
         f"Phase: **{st['phase']}**. Started {st['start']}. Evaluation seed {a.eval_seed}, {a.episodes} episodes per run, "
         f"{a.eval_workers} workers. Pre-registration: round 3, Amendments 1-2.", "",
         f"Runs finished: {done} / {total}; failed: {st['failed']}.", ""]
    if st.get("short"):
        L.append("| Arm | Shortlisted seeds |")
        L.append("|---|---|")
        for arm, v in st["short"].items():
            L.append(f"| {arm} | {', '.join(str(x) for x in v['shortlist'])} |")
        L.append("")
    if st.get("secs"):
        per = float(np.mean(st["secs"]))
        L.append(f"Mean wall time per finished run so far: {per/60:.1f} min (longest runs go first, so this falls).")
    (OUT / "status.md").write_text("\n".join(L) + "\n")


def push(a, msg):
    if not a.push:
        return
    H.git_push([str(OUT)], msg, a)


def status_loop(a, st, stop):
    while not stop.wait(a.status_hours * 3600):
        with LOCK:
            file_finished()
            write_status(a, st)
        push(a, f"Status: round-3 final-choice runs ({st['done']}/{st['total']} runs)")


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="1,2,3,4,5,6,7,8,9,10")
    p.add_argument("--top", type=int, default=2, help="policies shortlisted per arm")
    p.add_argument("--shortlist", default="", help="override, e.g. lag_orig3:3,6;lag_teach3:3,6")
    p.add_argument("--eval_seed", type=int, default=11)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--eval_workers", type=int, default=20)
    p.add_argument("--model_dir", default="model_weights", help="the original policy")
    p.add_argument("--wait_for", default="run_results/21_v3b/status.md")
    p.add_argument("--no_wait", action="store_true")
    p.add_argument("--status_hours", type=float, default=4.0)
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--push", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="print the shortlist and the queue, run nothing")
    p.add_argument("--mini", action="store_true", help="local test: 2 tiny runs per configuration type")
    a = p.parse_args()
    globals()["OUT"] = Path(a.out)
    if not Path("train_lag.py").exists():
        raise SystemExit("run from the repo root")
    st = {"start": time.strftime("%a %d %b %H:%M"), "phase": "waiting for batch 2", "done": 0, "total": 0,
          "failed": 0, "secs": []}

    if not (a.no_wait or a.dry_run):
        while "Phase: **DONE**" not in (Path(a.wait_for).read_text() if Path(a.wait_for).exists() else ""):
            log(f"waiting for batch 2 ({a.wait_for})"); time.sleep(1800)

    seeds = [int(x) for x in a.seeds.split(",")]
    if a.shortlist:
        short = {k: dict(shortlist=[int(x) for x in v.split(",")], table="manual (--shortlist)")
                 for k, v in (kv.split(":") for kv in a.shortlist.split(";"))}
    else:
        while True:
            short, missing = shortlist(seeds, a.top)
            if not missing or a.dry_run:
                break
            log(f"results missing for {missing}; waiting"); time.sleep(1800)
        if missing:
            log(f"(dry run) results missing for: {missing}")
    for arm, v in short.items():
        log(f"{arm}: shortlist {v['shortlist']}")
        if isinstance(v["table"], list):
            for r in v["table"]:
                log("   seed {seed:2d} level {level} | core {core_los:.3f} / {core_succ:.2f} | unseen {new_los:.2f} / "
                    "{new_succ:.2f} | dense {dense_los:.2f} / {dense_succ:.2f} | rank losses {rank_losses:.2f} "
                    "success {rank_success:.2f}".format(**r))
    st["short"] = short

    jobs = jobs_for(a, a.model_dir, "original", a.eval_seed)
    for arm, v in short.items():
        for s in v["shortlist"]:
            jobs += jobs_for(a, str(H.WOUT / arm / f"seed{s}"), H.SLUG[arm], a.eval_seed)
    if a.mini:
        keep = {("merge", 10), ("merge_uturn", 30)}
        jobs = [j for j in jobs if (j[4], j[5]) in keep]
        jobs = [(c, re.sub(r"--episode_length \d+", "--episode_length 30", cmd).replace(
            f"--render_episodes {a.episodes}", "--render_episodes 1"), *r) for c, cmd, *r in jobs]
    jobs = [j for j in jobs if not exists(*j[2:])]
    jobs.sort(key=lambda j: -j[0])
    st["total"] = len(jobs)
    kinds = {}
    for j in jobs:
        kinds[j[2].replace("NS_", "")] = kinds.get(j[2].replace("NS_", ""), 0) + 1
    log(f"queue: {len(jobs)} runs {kinds}")
    if a.dry_run:
        for j in jobs[:3] + jobs[-2:]:
            log("   " + j[1])
        sens = [j for j in jobs if j[2].endswith("CFS_tanh")][:1]
        if sens:
            log("   sensing example: " + sens[0][1])
        return

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shortlist.json").write_text(json.dumps(short, indent=1))
    st["phase"] = "evaluation"
    write_status(a, st)
    push(a, "Status: round-3 final-choice runs started (shortlist chosen)")
    stop = threading.Event()
    threading.Thread(target=status_loop, args=(a, st, stop), daemon=True).start()
    tfile = OUT / "timing.csv"

    def one(j):
        t0 = time.time()
        rc = H.sh(j[1], "final_choice_eval.log")
        dt = time.time() - t0
        with LOCK:
            st["done"] += 1; st["secs"].append(dt); st["failed"] += rc != 0
            new = not tfile.exists()
            with open(tfile, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["tag", "policy", "layout", "aircraft", "episodes", "minutes", "return_code"])
                w.writerow([j[2], j[3], j[4], j[5], 1 if a.mini else a.episodes, f"{dt/60:.1f}", rc])
        if st["done"] % 25 == 0:
            log(f"{st['done']}/{st['total']} finished")
        return rc
    with ThreadPoolExecutor(a.eval_workers) as ex:
        list(ex.map(one, jobs))
    stop.set()
    st["phase"] = "DONE"
    with LOCK:
        n = file_finished(final=True)
        write_status(a, st)
    push(a, f"Results: round-3 final-choice runs ({st['done']} runs, {st['failed']} failed)")
    log(f"DONE ({n} result files filed in {OUT})")


if __name__ == "__main__":
    main()
