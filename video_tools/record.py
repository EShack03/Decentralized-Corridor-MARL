"""Record one evaluation episode (positions, headings, status, policy-preferred vs executed move) for videos.
Runs the project's own eval_mpe.py unchanged; hooks are read-only wrappers installed in this process only.
Usage (from the repo root, with the repo's Python): python video_tools/record.py OUT.npz LAYOUT N SLUG MODEL_DIR {alone|filter|alone_relu} [TEST_SEED (default 11)] [EXTRA FLAGS...]
  LAYOUT: a key of eval_settings.SC (seq, single, merge, mergeseq, merge_uturn, unbal, river, triple, joins, branch),
          or any layout (scenario) file name
  MODEL_DIR: model_weights for the original policy, or a trained policy's folder (e.g. model_weights_lag/lag_orig3/seed3)
  alone = no filter; filter = the final filter; alone_relu = no filter with the released ReLU evaluation
Extra flags are appended last, so they override earlier values (argparse keeps the last occurrence),
e.g. "--sense_pos_sigma 50 --sense_vel_sigma 3 --sense_delay 1" (units m, m/s, s) for 50 m position error,
3 m/s velocity error and a 1 s delay seen by the filter; add "--policy_sense" so the policy sees the same imperfect picture.
Side effects: the evaluation writes its usual result .txt and per-episode .csv into the repo root; this script moves
them into OUT's folder (eval_files/) so organise_results.py never files them as results. Small VIDA_/VIDF_ CSV files
are also written into MODEL_DIR (ignored by git). Keep OUT outside the repo, e.g. ~/videos/seq_none.npz."""
import sys, importlib.util, pickle
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
out, lay, n, slug, md, mode = str(Path(sys.argv[1]).resolve()), sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
seed = int(sys.argv[7]) if len(sys.argv) > 7 else 11
extra = " ".join(sys.argv[8:])
sys.argv = ["x"]
import eval_settings as H
from onpolicy.algorithms import graph_MAPPOPolicy as GP
from onpolicy.algorithms.utils import eval_metrics as CM
REC = {"pos": [], "theta": [], "active": [], "calls": [], "steps_calls": [], "tubes": None, "goals": [], "sense": [], "sense_steps": []}
from onpolicy.algorithms.utils import sensing_model as CS
ap0 = CS.SensingModel.apply
def ap(self, wstate, *a, **k):              # read-only: keep a copy of the sensed positions
    out = ap0(self, wstate, *a, **k)
    REC["sense"].append(np.asarray(out, float)[:, :2].copy())
    return out
CS.SensingModel.apply = ap
act0 = GP.GR_MAPPOPolicy.act
def act(self, *a, **k):
    actions, rnn = act0(self, *a, **k)
    REC["calls"].append(np.asarray(actions.detach().cpu().numpy() if hasattr(actions, "detach") else actions).reshape(-1).copy())
    return actions, rnn
GP.GR_MAPPOPolicy.act = act
step0 = CM.EvalCollector.step
def step(self, world_agents, scen, world):
    if REC["tubes"] is None:
        tubes = []
        tp = getattr(world, "tube_params", None)
        if isinstance(tp, dict): tp = [tp]          # single-corridor layouts store one tube
        if tp:
            for t in tp: tubes.append((np.array(t["entrance"], float), np.array(t["e"], float), np.array(t["n"], float), float(t["L"]), float(t["half_width"])))
        else:
            ent, e, nn, L, hw = scen._tube_frame(world) if hasattr(scen, "_tube_frame") else (None,) * 5
            if ent is not None: tubes.append((np.array(ent, float), np.array(e, float), np.array(nn, float), float(L), float(hw)))
        REC["tubes"] = tubes
    REC["goals"].append(np.array([l.state.p_pos for l in getattr(world, "landmarks", [])], float).reshape(-1, 2))
    REC["pos"].append(np.array([x.state.p_pos for x in world_agents], float))
    REC["theta"].append(np.array([float(x.state.theta) for x in world_agents], float))
    REC["active"].append(np.array([not bool(getattr(x, "status", False)) for x in world_agents], bool))
    REC["steps_calls"].append(list(REC["calls"])); REC["calls"].clear()
    REC["sense_steps"].append(REC["sense"][-1] if REC["sense"] else None); REC["sense"].clear()
    return step0(self, world_agents, scen, world)
CM.EvalCollector.step = step
spec = importlib.util.spec_from_file_location("eval_mpe", str(ROOT / "onpolicy/scripts/eval_mpe.py"))
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
flags = "" if mode.startswith("alone") else H.FINAL + " --filter_log_interventions"
sc = H.SC.get(lay, lay); el = H.eplen(lay if lay in H.SC else "seq", n)
tag = "VIDA_tanh" if mode == "alone" else "VIDF_tanh"
argv = (H.BASE.format(md=md, sc=sc, n=n, L=el, E=1, s=seed, t=tag, slug=slug) + flags + " " + extra).split()
print("EXTRA:", extra, "| SEED:", seed, flush=True)
if mode == "alone_relu": argv = [x for x in argv if x != "--use_ReLU"]     # as the released evaluation ran it
import os, time, shutil; os.chdir(ROOT)
t_start = time.time()
ev.main(argv)
keep = Path(out).parent / "eval_files"; keep.mkdir(parents=True, exist_ok=True)
for f in ROOT.glob(tag + "_*"):                     # this run's result files: out of the repo root
    if f.is_file() and f.stat().st_mtime >= t_start - 1:
        shutil.move(str(f), str(keep / f.name)); print("moved", f.name, "->", keep)
# per step: executed move = last policy call; policy's own preferred move = first call when two calls were made
pref, exe = [], []
for c in REC["steps_calls"]:
    exe.append(c[-1] if c else None); pref.append(c[0] if len(c) >= 2 else (c[-1] if c else None))
np.savez_compressed(out, pos=np.array(REC["pos"]), theta=np.array(REC["theta"]), active=np.array(REC["active"]),
                    pref=np.array([p if p is not None else np.full(n, -1) for p in pref]),
                    exe=np.array([p if p is not None else np.full(n, -1) for p in exe]),
                    tubes=np.array(pickle.dumps(REC["tubes"])), meta=np.array([lay, str(n), slug, mode, str(seed), extra]),
                    goals=np.array(REC["goals"]),
                    sense=np.array([x if (x is not None and len(x) == n) else np.full((n, 2), np.nan) for x in REC["sense_steps"]]))
print("recorded", len(REC["pos"]), "steps; tubes", len(REC["tubes"]), "; calls per step", sorted(set(len(c) for c in REC["steps_calls"])))
