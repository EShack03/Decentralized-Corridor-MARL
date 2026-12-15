#!/usr/bin/env python3
"""
[ES] added 3 Dec 2026 - what the trained policies do differently from the original (policy alone, no filter).
Was v3_policy_probe.py until 15 Dec 2026.

For each policy and case, the policy flies --episodes episodes on its own (deterministic, evaluation seed
--eval_seed, same settings as the evaluation runs). At every step, for every ACTIVE aircraft (not yet parked),
the script records, from the same network inputs:
  - the policy's own move probabilities: probability of its chosen (top) move, entropy;
  - the move it picks, split into turn rate (5 levels) and acceleration (5 levels);
  - the ORIGINAL policy's probabilities on the same inputs (a copy of the original network with its own
    recurrent state, fed the same observations): how often it would pick a different move, the
    KL divergence KL(original || policy), and the original's own top-move probability on those states.
The flown trajectory is the policy's own (the original copy only observes). Results per run:
<out>/<policy>__<layout>N<n>.json; a summary table: <out>/summary.csv. The evaluator's usual result
files (tag PRB_tanh) are filed in <out> too.

Policies: the original, and every round-3 seed (--policies all, default) or the confirmation shortlist
(--policies shortlist, read from run_results/22_v3_confirm/shortlist.json).
Default cases: the four core layouts at 20 aircraft, merge-U-turn / triple merge / successive joins at 30.

Launch (repo root; waits for the confirmation runs so as not to slow them, unless --no_wait):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup setsid .venv/bin/python -u policy_probe.py --push \
      > policy_probe.log 2>&1 &
"""
import argparse
import copy
import csv
import glob
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import eval_settings as H   # noqa: E402

OUT = Path("run_results/23_v3_probe")
CASES = [("seq", 20), ("single", 20), ("merge", 20), ("mergeseq", 20), ("merge_uturn", 30), ("triple", 30), ("joins", 30)]
N_ACC = 5                              # move index = turn_index * 5 + accel_index (multiagent/environment.py)


def log(msg):
    print(f"[probe {time.strftime('%d %b %H:%M')}] {msg}", flush=True)


# ---------------------------------------------------------------- one (policy, case) run, in its own process
def run_one(a):
    import torch
    from onpolicy.algorithms import graph_MAPPOPolicy as GP
    from onpolicy.algorithms.graph_actor_critic import minibatchGenerator
    from onpolicy.algorithms.utils.util import check
    from onpolicy.runner.shared import graph_mpe_runner as GR

    REF, S = {}, dict(n=0, top=[], top_orig=[], ent=[], kl=[], diff=0, mismatch=0,
                      act=np.zeros(25, int), act_orig=np.zeros(25, int))

    init0 = GR.GMPERunner.__init__

    def init(self, config):
        init0(self, config)
        REF["runner"] = self
    GR.GMPERunner.__init__ = init

    def probs(A, obs, node_obs, adj, agent_id, rnn, masks, avail):
        """The actor's move probabilities, exactly as in GR_Actor.forward (returns probs, new rnn state)."""
        obs = check(obs).to(**A.tpdv); node_obs = check(node_obs).to(**A.tpdv); adj = check(adj).to(**A.tpdv)
        agent_id = check(agent_id).to(**A.tpdv).long(); rnn = check(rnn).to(**A.tpdv)
        masks = check(masks).to(**A.tpdv)
        avail = None if avail is None else check(avail).to(**A.tpdv)
        if A.split_batch and obs.shape[0] > A.max_batch_size:
            feats = []
            for ob, no, ad, aid in minibatchGenerator(obs, node_obs, adj, agent_id, A.max_batch_size):
                feats.append(A.base(torch.cat([ob, A.gnn_base(no, ad, aid)], dim=1)))
            f = torch.cat(feats, dim=0)
        else:
            f = A.base(torch.cat([obs, A.gnn_base(node_obs, adj, agent_id)], dim=1))
        if A._use_naive_recurrent_policy or A._use_recurrent_policy:
            f, rnn = A.rnn(f, rnn, masks)
        return A.act.get_probs(f, avail).detach().cpu().numpy(), rnn.detach().cpu().numpy()

    act0 = GP.GR_MAPPOPolicy.act

    def act(self, obs, node_obs, adj, agent_id, rnn_states_actor, masks, available_actions=None, deterministic=False):
        actions, rnn_out = act0(self, obs, node_obs, adj, agent_id, rnn_states_actor, masks,
                                available_actions=available_actions, deterministic=deterministic)
        with torch.no_grad():
            if "orig" not in REF:
                o = copy.deepcopy(self.actor)
                o.load_state_dict(torch.load(str(Path(a.original) / "actor.pt"), map_location="cpu"))
                o.eval(); REF["orig"] = o
                REF["orig_rnn"] = np.zeros_like(np.asarray(rnn_states_actor))
            if not np.any(np.asarray(rnn_states_actor)):          # the runner zeroes the state at each episode start
                REF["orig_rnn"] = np.zeros_like(np.asarray(rnn_states_actor))
            p, _ = probs(self.actor, obs, node_obs, adj, agent_id, rnn_states_actor, masks, available_actions)
            q, REF["orig_rnn"] = probs(REF["orig"], obs, node_obs, adj, agent_id, REF["orig_rnn"], masks,
                                       available_actions)
        runner = REF.get("runner")
        on = np.array([not bool(x.status) for x in runner.envs.envs[0].world.agents], bool) if runner else \
            np.ones(len(p), bool)
        if on.any():
            pa, qa = p[on], q[on]
            top, otop = pa.argmax(1), qa.argmax(1)
            S["mismatch"] += int((top != np.asarray(actions.detach().cpu().numpy() if hasattr(actions, "detach")
                                                     else actions).reshape(-1)[on]).sum())
            S["n"] += int(on.sum()); S["diff"] += int((top != otop).sum())
            S["top"].append(pa.max(1)); S["top_orig"].append(qa.max(1))
            S["ent"].append(-(pa * np.log(np.clip(pa, 1e-12, 1))).sum(1))
            S["kl"].append((qa * (np.log(np.clip(qa, 1e-12, 1)) - np.log(np.clip(pa, 1e-12, 1)))).sum(1))
            np.add.at(S["act"], top, 1); np.add.at(S["act_orig"], otop, 1)
        return actions, rnn_out
    GP.GR_MAPPOPolicy.act = act

    spec = importlib.util.spec_from_file_location("eval_mpe", str(ROOT / "onpolicy/scripts/eval_mpe.py"))
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    lay, n = a.layout, a.n
    argv = H.BASE.format(md=a.model_dir, sc=H.SC[lay], n=n, L=a.episode_length or H.eplen(lay, n), E=a.episodes,
                         s=a.eval_seed, t="PRB_tanh", slug=a.slug).split()
    t0 = time.time()
    ev.main(argv)
    cat = lambda k: np.concatenate(S[k]) if S[k] else np.zeros(0)
    top, topo, ent, kl = cat("top"), cat("top_orig"), cat("ent"), cat("kl")
    A, Ao = S["act"].reshape(5, 5), S["act_orig"].reshape(5, 5)          # rows: turn level, cols: acceleration level
    res = dict(policy=a.name, layout=lay, aircraft=n, episodes=a.episodes, eval_seed=a.eval_seed,
               active_agent_steps=S["n"], minutes=round((time.time() - t0) / 60, 1),
               check_mismatch=S["mismatch"],
               top_prob_median=float(np.median(top)) if top.size else None,
               top_prob_mean=float(top.mean()) if top.size else None,
               top_prob_original_same_states_median=float(np.median(topo)) if topo.size else None,
               entropy_mean_nats=float(ent.mean()) if ent.size else None,
               entropy_mean_frac_of_max=float(ent.mean() / np.log(25)) if ent.size else None,
               share_decisive_top_over_0p5=float((top > 0.5).mean()) if top.size else None,
               differs_from_original=S["diff"] / max(S["n"], 1),
               kl_original_to_policy_mean=float(kl.mean()) if kl.size else None,
               moves=A.tolist(), moves_original_same_states=Ao.tolist(),
               turn_share=(A.sum(1) / max(A.sum(), 1)).tolist(), accel_share=(A.sum(0) / max(A.sum(), 1)).tolist(),
               turn_share_original=(Ao.sum(1) / max(Ao.sum(), 1)).tolist(),
               accel_share_original=(Ao.sum(0) / max(Ao.sum(), 1)).tolist())
    Path(a.json).write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- driver
def policies(a):
    P = [("original", a.original, "original")]
    if a.policies == "shortlist":
        sl = json.loads(Path(a.shortlist_file).read_text())
        for arm, v in sl.items():
            P += [(f"{arm}_s{s}", str(H.WOUT / arm / f"seed{s}"), H.SLUG[arm]) for s in v["shortlist"]]
    else:
        for arm in ("lag_orig3", "lag_teach3"):
            for s in [int(x) for x in a.seeds.split(",")]:
                d = H.WOUT / arm / f"seed{s}"
                if (d / "actor.pt").exists():
                    P.append((f"{arm}_s{s}", str(d), H.SLUG[arm]))
    return P


def summarise():
    rows = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(OUT / "*.json")))]
    if not rows:
        return
    keys = ["policy", "layout", "aircraft", "active_agent_steps", "top_prob_median", "top_prob_mean",
            "top_prob_original_same_states_median", "entropy_mean_frac_of_max", "share_decisive_top_over_0p5",
            "differs_from_original", "kl_original_to_policy_mean", "turn_share", "accel_share", "check_mismatch"]
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(keys)
        for r in rows:
            w.writerow([json.dumps(r[k]) if isinstance(r[k], list) else r[k] for k in keys])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policies", default="all", choices=["all", "shortlist"])
    p.add_argument("--seeds", default="1,2,3,4,5,6,7,8,9,10")
    p.add_argument("--shortlist_file", default="run_results/22_v3_confirm/shortlist.json")
    p.add_argument("--original", default="model_weights")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--eval_seed", type=int, default=11)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--cases", default="", help="e.g. merge:20,merge_uturn:30 (default: 7 cases)")
    p.add_argument("--wait_for", default="run_results/22_v3_confirm/status.md")
    p.add_argument("--no_wait", action="store_true")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--push", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    # single-run mode (used internally)
    p.add_argument("--one", action="store_true")
    for k in ("name", "model_dir", "slug", "layout", "json"):
        p.add_argument(f"--{k}", default="")
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--episode_length", type=int, default=0)
    a = p.parse_args()
    globals()["OUT"] = Path(a.out)
    if a.one:
        return run_one(a)
    if not Path("train_lag.py").exists():
        raise SystemExit("run from the repo root")
    if not (a.no_wait or a.dry_run):
        while "Phase: **DONE**" not in (Path(a.wait_for).read_text() if Path(a.wait_for).exists() else ""):
            log(f"waiting for the confirmation runs ({a.wait_for})"); time.sleep(1800)
    cases = [(H.old_names.layout_key(c.split(":")[0]), int(c.split(":")[1])) for c in a.cases.split(",")] if a.cases else CASES
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, md, slug in policies(a):
        for lay, n in cases:
            js = OUT / f"{name}__{lay}N{n}.json"
            olds = [OUT / f"{name}__{k}N{n}.json" for k, v in H.old_names.LAYOUT_KEYS.items() if v == lay]
            if js.exists() or any(o.exists() for o in olds):     # also a result filed under its pre-15-Dec key
                continue
            cmd = (f"{H.PY} -u {ROOT / 'policy_probe.py'} --one --name {name} --model_dir {md} --slug {slug} "
                   f"--layout {lay} --n {n} --episodes {a.episodes} --eval_seed {a.eval_seed} "
                   f"--original {a.original} --json {js}")
            if a.dry_run and a.episodes <= 1:
                cmd += " --episode_length 30"
            jobs.append((n * H.eplen(lay, n), cmd, name, lay, n))
    jobs.sort(key=lambda j: -j[0])
    log(f"{len(jobs)} probe runs ({len(policies(a))} policies x {len(cases)} cases, {a.episodes} episodes each)")
    if a.dry_run:
        log("   " + jobs[0][1] if jobs else "   nothing to do")
        return
    if a.push:
        H.git_push([str(OUT)], "Status: policy probe started", a)
    with ThreadPoolExecutor(a.workers) as ex:
        codes = list(ex.map(lambda j: H.sh(j[1], "policy_probe_eval.log"), jobs))
    for f in glob.glob("PRB_tanh_*") + glob.glob("NS_PRB_tanh_*"):
        shutil.move(f, OUT / f)
    summarise()
    bad = sum(c != 0 for c in codes)
    log(f"DONE: {len(jobs) - bad} finished, {bad} failed; summary in {OUT / 'summary.csv'}")
    if a.push:
        H.git_push([str(OUT)], f"Results: policy probe ({len(jobs) - bad} runs)", a)


if __name__ == "__main__":
    main()
