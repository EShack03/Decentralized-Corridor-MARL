#!/usr/bin/env python3
"""
[ES] added 9 Dec 2026 - protects and repairs the round-3 final-choice results. Was v3_confirm_guard.py until
15 Dec 2026.

Problem found 9 Dec: final_choice_runs.py gives both shortlisted seeds of an arm the same policy slug, and result
file names do not contain the training seed, so when the two seeds of an arm finished the same case on the
same day the later result file overwrote the earlier one (11 of the first 72 runs lost).

This script runs alongside final_choice_runs.py (which is left running untouched):
  1. LABEL   every confirmation result file (in run_results/22_v3_confirm and in the repo root) gets the
             training seed in its policy slug, read from the model_dir recorded inside the file:
             ..._lagorig3_... -> ..._lagorig3s3_...  (the original policy keeps "original").
             A pass runs every --poll seconds, so new results are labelled within a minute of finishing.
  2. REDO    runs the lost runs again (same commands as final_choice_runs.py: evaluation seed 11, 100 episodes),
             found by comparing timing.csv (every finished run) with the labelled results present.
             Pass --no_redo to skip.
  3. PUSH    status every --status_hours and a final push once final_choice_runs.py is DONE and the redo runs
             have finished.
The results writer (eval_metrics.py) no longer overwrites an existing file (adds _2, _3, ...), and this
script removes that suffix when it labels the file.

Launch (repo root):
  ulimit -n 65536; OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup setsid .venv/bin/python -u final_choice_guard.py \
      --push > final_choice_guard.log 2>&1 &
Check first: .venv/bin/python final_choice_guard.py --dry_run
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import eval_settings as H
import final_choice_runs as C

OUT = Path("run_results/22_v3_confirm")
PAT = re.compile(r"^((?:NS_)?CF[AFS]_tanh)_(original|lagorig3|lagteach3)_(.*)\.txt$")


def log(msg):
    print(f"[guard {time.strftime('%d %b %H:%M:%S')}] {msg}", flush=True)


def header(path):
    with open(path, encoding="utf-8") as f:
        head = f.read(3000)
    md = re.search(r"model_dir=(\S+)", head)
    sc = re.search(r"scenario=(\S+)", head)
    n = re.search(r"# N=(\d+)", head)
    return (md.group(1) if md else None, sc.group(1) if sc else None, int(n.group(1)) if n else None)


def seed_of(md):
    m = re.search(r"seed(\d+)/?$", md or "")
    return int(m.group(1)) if m else None


def label_pass(min_age=20.0):
    """Label (and move into OUT) every unlabelled confirmation result. Returns the number labelled."""
    OUT.mkdir(parents=True, exist_ok=True)
    done = 0
    for d in (Path("."), OUT):
        for f in sorted(d.glob("*.txt")):
            m = PAT.match(f.name)
            if not m:
                continue
            csvf = f.with_name(f.name[:-4] + "_perep.csv")
            if not csvf.exists() or time.time() - max(f.stat().st_mtime, csvf.stat().st_mtime) < min_age:
                continue                                   # still being written
            tag, slug, rest = m.groups()
            md, _, _ = header(f)
            if slug == "original":
                if d == OUT:
                    continue
                new = f.name
            else:
                s = seed_of(md)
                if s is None:
                    log(f"cannot read the training seed of {f}; left in place"); continue
                rest = re.sub(r"(_\d{6})_\d+$", r"\1", rest)   # drop a _2, _3 ... no-overwrite suffix
                new = f"{tag}_{slug}s{s}_{rest}.txt"
            target = OUT / new
            k = 2
            while target.exists() and target.resolve() != f.resolve():
                target = OUT / f"{new[:-4]}_{k}.txt"; k += 1
            if target.resolve() == f.resolve():
                continue
            shutil.move(str(csvf), str(target.with_name(target.name[:-4] + "_perep.csv")))
            shutil.move(str(f), str(target))
            done += 1
    return done


def present():
    """(tag, slug, scenario, N) -> set of training seeds with a labelled result (original -> {0})."""
    P = defaultdict(set)
    for f in OUT.glob("*.txt"):
        m = re.match(r"^((?:NS_)?CF[AFS]_tanh)_(original|lagorig3s(\d+)|lagteach3s(\d+))_", f.name)
        if not m:
            continue
        md, sc, n = header(f)
        slug = "original" if m.group(2) == "original" else ("lagorig3" if "orig3" in m.group(2) else "lagteach3")
        P[(m.group(1), slug, H.old_names.scenario(sc), n)].add(seed_of(md) or 0)   # pre-15-Dec names -> current
    return P


def missing_runs(short):
    """Finished runs (timing.csv) whose result file is not present: list of (tag, slug, layout, n, seed)."""
    T = Counter()
    for r in csv.DictReader(open(OUT / "timing.csv")):
        T[(r["tag"], r["policy"], r["layout"], int(r["aircraft"]))] += 1
    P = present()
    seeds = {"lagorig3": short["lag_orig3"]["shortlist"], "lagteach3": short["lag_teach3"]["shortlist"]}
    miss, unclear = [], []
    for (tag, slug, lay, n), c in T.items():
        if slug == "original":
            continue
        have = P.get((tag, slug, H.SC[lay], n), set())
        if c > len(have):
            lost = [s for s in seeds[slug] if s not in have]
            if len(lost) == c - len(have):
                miss += [(tag, slug, lay, n, s) for s in lost]
            else:
                unclear.append((tag, slug, lay, n, c, sorted(have)))
    return miss, unclear


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--poll", type=float, default=30.0)
    p.add_argument("--status_hours", type=float, default=4.0)
    p.add_argument("--redo_workers", type=int, default=12)
    p.add_argument("--no_redo", action="store_true")
    p.add_argument("--push", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()
    if not Path("train_lag.py").exists():
        raise SystemExit("run from the repo root")
    short = json.loads((OUT / "shortlist.json").read_text())
    n = label_pass(min_age=5.0) if not a.dry_run else 0
    if a.dry_run:
        # report what labelling would do, without moving anything
        todo = [f for d in (Path("."), OUT) for f in d.glob("*.txt") if PAT.match(f.name)
                and not (d == OUT and f.name.split("_tanh_")[1].startswith("original"))]
        log(f"dry run: {len(todo)} result files would be labelled with their training seed")
        for f in todo[:4]:
            log(f"   {f.name}  (model_dir {header(f)[0]})")
        log("dry run: missing runs are worked out after labelling; run without --dry_run to see them")
        return
    log(f"labelled {n} result files")
    miss, unclear = missing_runs(short)
    log(f"lost runs to redo: {len(miss)}")
    for m in miss:
        log(f"   {m}")
    for u in unclear:
        log(f"   UNCLEAR (not redone): {u}")
    (OUT / "redo_list.json").write_text(json.dumps({"redo": miss, "unclear": unclear}, indent=1))

    state = {"redo_done": a.no_redo or not miss, "codes": []}

    def redo():
        ns = argparse.Namespace(episodes=100)
        jobs = []
        for tag, slug, lay, nn, s in miss:
            arm = "lag_orig3" if slug == "lagorig3" else "lag_teach3"
            for j in C.jobs_for(ns, str(H.WOUT / arm / f"seed{s}"), slug, 11):
                if j[2] == tag and j[4] == lay and j[5] == nn:
                    jobs.append(j)
        jobs.sort(key=lambda j: -j[0])
        log(f"redo: starting {len(jobs)} runs on {a.redo_workers} workers")
        with ThreadPoolExecutor(a.redo_workers) as ex:
            state["codes"] = list(ex.map(lambda j: H.sh(j[1], "final_choice_guard_eval.log"), jobs))
        log(f"redo: finished ({sum(c != 0 for c in state['codes'])} failed)")
        state["redo_done"] = True

    if not state["redo_done"]:
        threading.Thread(target=redo, daemon=True).start()
    last_push = time.time()
    while True:
        k = label_pass()
        if k:
            log(f"labelled {k}")
        main_done = "Phase: **DONE**" in ((OUT / "status.md").read_text() if (OUT / "status.md").exists() else "")
        if main_done and state["redo_done"]:
            time.sleep(60); label_pass(min_age=0)
            if a.push:
                H.git_push([str(OUT)], "Results: round-3 final-choice runs, results labelled by training seed + redo of lost runs", a)
            log("DONE"); return
        if a.push and time.time() - last_push > a.status_hours * 3600:
            H.git_push([str(OUT)], "Status: round-3 final-choice guard (results labelled by seed)", a)
            last_push = time.time()
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
