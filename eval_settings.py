"""
[ES] added 15 Dec 2026 (moved out of holiday_chain.py, now lagrangian_chain.py) - the evaluation settings and small
helpers shared by the experiment scripts: lagrangian_chain.py, final_choice_runs.py, final_choice_guard.py,
light_traffic_runs.py, policy_probe.py, noise_sweep.py and video_tools/. Nothing here runs anything by itself.

  SC          short layout key -> layout (scenario) file name; old keys ('vertiport', 'ladder') still work
  CORE, NEW, DENSE, DENSE15   the evaluation cases (layout key, aircraft)
  BASE        the standard eval_mpe.py arguments (safety metrics on; the filter's settings when one is used)
  FINAL       the final filter's flags (route-map prediction, exact move model, 1.2x separation margin,
              3 s look-ahead, parked aircraft ignored, no learned barrier, ground-velocity broadcasts,
              Kalman tracker with latency compensation; perfect sensing unless changed)
  eplen       episode length (s) per layout and number of aircraft
  read_result metrics of the newest matching result file
"""
import glob
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from onpolicy.utils import old_names   # noqa: E402

PY = sys.executable
WOUT = Path("model_weights_lag")
SLUG = {"lag_final": "lagfinal", "lag_orig": "lagorig", "lag_teach": "lagteach", "lag_orig2": "lagorig2", "lag_teach2": "lagteach2",
        "lag_orig3": "lagorig3", "lag_teach3": "lagteach3"}
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", GIT_TERMINAL_PROMPT="0")   # never wait for a password


class _Layouts(dict):
    """dict of short layout key -> scenario name that also accepts the keys used before 15 Dec."""
    def __missing__(self, key):
        new = old_names.layout_key(key)
        if new != key:
            return self[new]
        raise KeyError(key)

    def get(self, key, default=None):
        return self[key] if (key in self or old_names.layout_key(key) in self) else default

    def __contains__(self, key):
        return dict.__contains__(self, old_names.layout_key(key))


# ---------------------------------------------------------------- evaluation cases (as E1/E2, 17-18 Nov)
SC = _Layouts({"seq": "three_phase_graph_sequential_hidegoals", "single": "working_three_phase_graph_hidegoals",
               "merge": "three_phase_graph_merge", "mergeseq": "three_phase_graph_merge_sequential",
               "merge_uturn": "three_phase_graph_merge_uturn", "unbal": "three_phase_graph_merge_unbalanced",
               "river": "three_phase_graph_two_way_river", "triple": "three_phase_graph_triple_merge",
               "joins": "three_phase_graph_successive_joins", "branch": "three_phase_graph_branching_trunk"})
CORE = [("seq", n) for n in (5, 10, 15, 20, 25, 30)] + [(l, n) for l in ("single", "merge", "mergeseq") for n in (10, 15, 20, 25, 30)]
NEW = [(l, 30) for l in ("merge_uturn", "unbal", "river", "triple", "joins", "branch")]
DENSE = [("merge_uturn", 60), ("merge_uturn", 80), ("merge_uturn", 100), ("joins", 80), ("joins", 100), ("mergeseq", 100), ("single", 100)]
# [ES] 27 Nov (round 3): the full high-density grid, 5 layouts x 60 / 80 / 100 (sequential excluded: at its limit at 40-50).
# The 7 cases above are a subset, so earlier results stay comparable.
DENSE15 = [(l, n) for l in ("merge_uturn", "joins", "single", "merge", "mergeseq") for n in (60, 80, 100)]
NS_LAYS = ("merge_uturn", "joins")                     # layouts filed with the NS_ (new scenario) prefix
BASE = ("--model_dir {md} --env_name GraphMPE --algorithm_name rmappo --scenario_name {sc} --dynamics_type air_taxi "
        "--num_agents {n} --num_landmarks {n} --world_size 5.0 --episode_length {L} --render_episodes {E} --seed {s} "
        "--formation_type point --total_actions 9 --zeroshift 10 --use_dones False --ifi 0.0 --model_name {t} --safety_metrics "
        "--barrier_path learned_barrier.pt --barrier_alpha 1.0 --filter_horizon 3 --filter_fallback least_unsafe --run_stage {t} "
        "--policy_slug {slug} --eval_tag {t} --use_ReLU")
FINAL = (" --safety_filter --filter_neighbour_model route_map --filter_ignore_parked --filter_no_barrier --filter_sep_scale 1.2 "
         "--filter_route_variant fix --filter_exact_dynamics --sense_ground_vel --sense_pos_sigma 0 --sense_vel_sigma 0 "
         "--sense_delay 0 --sense_kalman --sense_compensate")
LENS = {"mergeseq": {10: 300, 15: 300, 20: 350, 25: 400, 30: 450}}


def eplen(lay, n):
    return {60: 850, 80: 1100, 100: 1350}.get(n) or LENS.get(lay, {}).get(n, 300 if n <= 20 else (400 if n == 25 else 450))


def ns_prefix(lay):
    """Tag prefix of a layout's result files: NS_ (new scenario) for the merge-U-turn and the successive joins."""
    return "NS_" if old_names.layout_key(lay) in NS_LAYS else ""


def file_keys(lay):
    """The scenario names a result file of this layout can carry in its file name: the current name and any name it
    was recorded under before 15 Dec (eval_mpe.py files the plain merge as '..._mergeN<n>')."""
    return ["merge"] if lay == "merge" else old_names.scenario_names(SC[lay])


def log(msg):
    print(f"[{Path(sys.argv[0]).stem} {time.strftime('%d %b %H:%M')}] {msg}", flush=True)


def sh(cmd, logfile=None):
    if logfile:
        with open(logfile, "a") as f:
            return subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=ENV).returncode
    return subprocess.run(cmd, shell=True, env=ENV).returncode


# ---------------------------------------------------------------- git
def git_push(paths, message, a):
    if not a.push:
        log(f"(no --push) would commit {paths}: {message}")
        return
    for p in paths:
        sh(f"git add -f {p}", "git_push.log")
    if sh(f'git commit -q -m "{message}"', "git_push.log") != 0:
        log("nothing new to commit")
    for k in range(3):
        if sh("git push -q", "git_push.log") == 0:
            log(f"pushed: {message}")
            return
        time.sleep(60)
    log("push failed three times (see git_push.log); will retry at the next status")


# ---------------------------------------------------------------- reading results
_MET = {"los": r"^collisions \(LoS\)\s+([\d.]+)", "succ": r"^mean success rate\s+([\d.]+)%",
        "conf": r"^corridor conformance\s+([\d.]+)%", "thr": r"^throughput \(agents/min\)\s+([\d.]+)",
        "comp": r"^completion time \(s\)\s+([\d.]+)"}


def read_result(tag, slug, lay, n, s):
    """Metrics of the newest matching result file anywhere under run_results (or the repo root), else None."""
    fs = []
    for key in file_keys(lay):
        pat = f"{tag}_{slug}_*_{key}N{n}_*seed{s}_*.txt"
        fs += glob.glob(pat) + glob.glob(f"run_results/**/{pat}", recursive=True)
    fs = sorted(f for f in fs if "perep" not in f and "_superseded" not in f)
    if not fs:
        return None
    txt = open(fs[-1]).read(); d = {}
    for k, rx in _MET.items():
        m = re.search(rx, txt, re.M)
        if m:
            d[k] = float(m.group(1))
    return d if len(d) == len(_MET) else None


def ref_core(lay, n, s):
    """The original + filter on a core case (seeds 1-3: EX_fix12, seed 4 and later: REFF)."""
    return read_result("EX_fix12_tanh" if s <= 3 else "REFF_tanh", "*", lay, n, s)
