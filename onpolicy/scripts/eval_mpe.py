#!/usr/bin/env python
import argparse
from distutils.util import strtobool 
import sys
import os
from typing import Dict
import wandb
import numpy as np
from pathlib import Path
import torch

import os,sys
sys.path.append(os.path.abspath(os.getcwd()))

from utils.utils import print_args, print_box
from onpolicy.config import get_config
from multiagent.MPE_env import MPEEnv, GraphMPEEnv
from onpolicy.envs.env_wrappers import SubprocVecEnv, DummyVecEnv, GraphSubprocVecEnv, GraphDummyVecEnv

def make_render_env(all_args:argparse.Namespace):
    def get_env_fn(rank:int):
        def init_env():
            if all_args.env_name == "MPE":
                env = MPEEnv(all_args)
            elif all_args.env_name == "GraphMPE":
                env = GraphMPEEnv(all_args)

            else:
                print(f"Can not support the {all_args.env_name} environment.")
                raise NotImplementedError
            env.seed(all_args.seed + rank * 1000)
            return env
        return init_env
    if all_args.n_rollout_threads == 1:
        if all_args.env_name == "GraphMPE":
            return GraphDummyVecEnv([get_env_fn(0)])
        return DummyVecEnv([get_env_fn(0)])
    else:
        if all_args.env_name == "GraphMPE":
            return GraphSubprocVecEnv([get_env_fn(i) for i in 
                                        range(all_args.n_rollout_threads)])
        return SubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])

def parse_args(args, parser):
    parser.add_argument('--scenario_name', type=str,
                        default='simple_spread', help="Which scenario to run on")
    parser.add_argument("--num_landmarks", type=int, default=2)
    parser.add_argument('--num_agents', type=int, default=2, 
                        help="number of players")
    parser.add_argument('--num_obstacles', type=int, default=0, 
                        help="Number of obstacles")
    parser.add_argument("--collaborative", type=lambda x:bool(strtobool(x)), 
                    default=False, help="Number of agents in the env")
    parser.add_argument("--max_speed", type=float, default=2, 
                        help="Max speed for agents. NOTE that if this is None, "
                        "then max_speed is 2 with discrete action space")
    # parser.add_argument("--goal_rew", type=float, default=20, 
    #                     help="The reward to be added if agent reaches the goal")
    # parser.add_argument("--fair_wt", type=int,
    #                     default=1,help="choice of weight")
    # parser.add_argument("--fair_rew", type=int,
    #                     default=1, help ="choice of fairness reward")
    parser.add_argument("--min_dist_thresh", type=float, default=0.05, 
                        help="The minimum distance threshold to classify whether "
                        "agent has reached the goal or not")
    parser.add_argument("--use_dones", type=lambda x:bool(strtobool(x)),
                        default=True, help="Whether we want to use the 'done=True' "
                        "when agent has reached the goal or just return False like "
                        "the `simple.py` or `simple_spread.py`")
    '''
    parser.add_argument("--dynamics_type", type=str,
                        default="unicycle_vehicle",
                        choices=["unicycle_vehicle", "double_integrator", "air_taxi"],
                        help="Dynamics model type for agents.")
    '''

    # === Safety evaluation (added) — all off by default, so a plain invocation of
    # eval_mpe.py behaves exactly as the original. When --safety_metrics is set, the
    # runner's render() loop additionally records separation-severity metrics
    # (read-only); when --safety_filter is also set, the safety filter masks
    # unsafe primitives in-loop. The original metrics are unchanged either way. ===
    parser.add_argument("--safety_metrics", "--cbf_eval", action="store_true",
                        help="record the extra safety/severity metrics in render()")
    parser.add_argument("--safety_filter", "--cbf_filter", action="store_true",
                        help="apply the safety filter in render() (the learned barrier comes from --barrier_path unless --filter_no_barrier)")
    parser.add_argument("--barrier_path", "--cbf_barrier", type=str, default="learned_barrier.pt")
    parser.add_argument("--filter_no_barrier", "--cbf_no_barrier", action="store_true",
                        help="[ES] added: filter without the learned barrier (hard "
                             "separation test only); the barrier is not loaded.")
    parser.add_argument("--barrier_alpha", "--cbf_alpha", type=float, default=1.0)
    parser.add_argument("--barrier_eps", "--cbf_eps", type=float, default=0.0)
    parser.add_argument("--filter_horizon", "--cbf_horizon", type=int, default=3)
    parser.add_argument("--filter_fallback", "--cbf_fallback", type=str, default="least_unsafe",
                        choices=["least_unsafe", "unfiltered"])
    parser.add_argument("--filter_neighbour_model", "--cbf_neighbour_model", type=str, default="static",
                        choices=["static", "constant_velocity", "route", "route_map"])  # [ES] added: "route", "route_map"
    parser.add_argument("--barrier_hidden", "--cbf_hidden", type=int, default=64)
    parser.add_argument("--barrier_layers", "--cbf_layers", type=int, default=2)
    # --- Rung-1 geometry-adaptive class-K gain (proactive, alpha-only) ---------
    parser.add_argument("--filter_adaptive", "--cbf_adaptive", action="store_true",
                        help="ramp the class-K gain alpha per agent from --barrier_alpha "
                             "toward --barrier_alpha_max using the local conflict-geometry "
                             "(liveness) signal; horizon stays fixed at --filter_horizon. "
                             "Rung 1 of the geometry-adaptive filter.")
    parser.add_argument("--barrier_alpha_max", "--cbf_alpha_max", type=float, default=2.0,
                        help="upper end of the adaptive alpha ramp (used only with "
                             "--filter_adaptive).")
    parser.add_argument("--filter_ell_thresh", "--cbf_ell_thresh", type=float, default=0.32,
                        help="conflict angle (rad) at/below which the alpha ramp is "
                             "full (Chandra et al. liveness threshold ~0.32).")
    parser.add_argument("--filter_ell_hi", "--cbf_ell_hi", type=float, default=0.80,
                        help="conflict angle (rad) above which the alpha ramp is off.")
    parser.add_argument("--filter_adaptive_range", "--cbf_sense_range", type=float, default=None,
                        help="km; only neighbours within this range feed the adaptive "
                             "signal. Default None = every other agent counts.")
    parser.add_argument("--filter_heading_gate", "--cbf_heading_gate", type=float, default=0.6,
                        help="rad; a neighbour whose heading is within this of the "
                             "ego's is treated as in-line following and excluded from "
                             "the adaptive ramp (so corridor queueing stays at base "
                             "alpha; only crossing/opposing geometry ramps). 0 disables "
                             "the gate (ungated Rung-1 behaviour).")
    parser.add_argument("--filter_adaptive_horizon", "--cbf_adaptive_horizon", action="store_true",
                        help="Rung 2: also ramp the per-agent look-ahead horizon DOWN "
                             "from --filter_horizon toward --filter_h_min on the same "
                             "conflict-geometry signal (more convergence -> shorter "
                             "horizon). Use together with --filter_adaptive.")
    parser.add_argument("--filter_h_min", "--cbf_h_min", type=int, default=1,
                        help="shortest horizon the adaptive ramp can reach (used only "
                             "with --filter_adaptive_horizon). Default 1.")
    parser.add_argument("--filter_sep_scale", "--cbf_sep_scale", type=float, default=1.0,
                        help="safety buffer for the FILTER's separation test only: "
                             "the filter keeps sep_scale x 152.4 m (e.g. 1.2 -> 183 m). "
                             "The loss-of-separation metric stays at 152.4 m. "
                             "Default 1.0 (reproduces earlier runs).")
    # [ES] added: turn-rate-limited route prediction (route / route_map models only)
    parser.add_argument("--filter_route_turn_limit", "--cbf_route_turn_limit", type=float, default=0.0,
                        help="route/route_map neighbour models: cap the predicted neighbour's "
                             "turn rate (rad/s; the air-taxi limit is 0.075) so its path arcs "
                             "through corners; 0 = off (instant turn onto the route)")
    parser.add_argument("--filter_route_lookahead", "--cbf_route_lookahead", type=float, default=0.2,
                        help="pure-pursuit look-ahead along the route (km) for --filter_route_turn_limit")
    # [ES] added: variants of the route / route_map neighbour prediction
    parser.add_argument("--filter_route_variant", "--cbf_route_variant", type=str, default="orig",
                        choices=["orig", "fix", "hybrid", "goal"],
                        help="route/route_map models: orig = as first built (constant velocity in "
                             "the final corridor); fix = follow the route in the final corridor too; "
                             "hybrid = fix inside the current corridor, steer at the neighbour's goal "
                             "(turn-limited) outside it; goal = always steer at the goal")
    # [ES] added (13 Nov): imperfect sensing of neighbours for the safety filter (robustness
    # test, sensing_model.py). All zero = off = filter unchanged.
    parser.add_argument("--sense_pos_sigma", "--cbf_sense_pos_sigma", type=float, default=0.0,
                        help="m; Gaussian error (per axis) on each neighbour's sensed position")
    parser.add_argument("--sense_vel_sigma", "--cbf_sense_vel_sigma", type=float, default=0.0,
                        help="m/s; Gaussian error (per axis) on each neighbour's sensed velocity")
    parser.add_argument("--sense_delay", "--cbf_sense_delay", type=int, default=0,
                        help="s; neighbours' sensed states are this many steps old (uncompensated)")
    parser.add_argument("--sense_smooth", "--cbf_sense_smooth", action="store_true",
                        help="receiver tracker on each neighbour's broadcasts (sensing_model.py)")
    parser.add_argument("--sense_compensate", "--cbf_sense_compensate", action="store_true",
                        help="dead-reckon each delayed broadcast forward by its known age")
    parser.add_argument("--sense_kalman", "--cbf_sense_kalman", action="store_true",
                        help="Kalman tracker (position + velocity, noise from the stated accuracy) instead of the fixed-gain one")
    parser.add_argument("--sense_ground_vel", "--cbf_sense_ground_vel", action="store_true",
                        help="[ES] added: each aircraft broadcasts its actual ground velocity (its motion over the "
                             "last second, as GNSS-derived ADS-B velocity) instead of its heading/speed state; the "
                             "state underestimates motion at full speed because the speed cap is applied after the step")
    parser.add_argument("--filter_exact_dynamics", "--cbf_exact_dynamics", action="store_true",
                        help="[ES] added: the filter models each candidate move exactly as the environment executes "
                             "it: the environment multiplies every action by its sensitivity (x5, multiagent/"
                             "environment.py _set_action) and caps speed only after integrating the step")
    parser.add_argument("--policy_sense", action="store_true",
                        help="apply the same imperfect sensing to the POLICY's observations of its neighbours "
                             "(one picture shared with the filter; sensing_model.attach_policy_sensing)")
    # [ES] added: how neighbours are recognised as parked (with --filter_ignore_parked)
    parser.add_argument("--filter_parked_rule", "--cbf_parked_rule", type=str, default="flag", choices=["flag", "sensed"],
                        help="flag = simulator finished flag; sensed = inside the goal radius of a "
                             "published final destination (needs --filter_neighbour_model route or "
                             "route_map, which supply the destinations)")
    parser.add_argument("--filter_horizon_out", "--cbf_horizon_out", type=int, default=0,
                        help="look-ahead (s) used instead of --filter_horizon while an "
                             "aircraft is outside its corridor tube (e.g. the junction "
                             "gap). Default 0 = off (reproduces earlier runs).")
    # [ES] 28 Nov (round 3): report how often the filter overrides the policy's own move (needs --safety_filter)
    parser.add_argument("--filter_log_interventions", "--cbf_log_interventions", action="store_true",
                        help="count agent-steps where the filter blocks the move the policy would pick without it")
    parser.add_argument("--filter_ignore_parked", "--cbf_ignore_parked", action="store_true",
                        help="drop aircraft that have reached their goal (agent.status "
                             "True) from the filter's neighbour set: separation test, "
                             "barrier candidate graph and adaptive ramp. Matches the "
                             "env, which already ignores them for collisions and the "
                             "policy graph. Off by default (reproduces earlier runs).")
    parser.add_argument("--filter_gap_guard", "--cbf_gap_guard", action="store_true",
                        help="Variant 1 junction gap guard: suppress the adaptive ramp "
                             "(force base alpha / deployed horizon) for any agent NOT "
                             "physically inside its corridor tube. Removes the 90-deg "
                             "junction turn-artifact over-ramp in the sequential bend "
                             "while in-tube merge convergence still ramps. Uses the "
                             "scenario's own is_in_tube (same test as the in/out metric).")
    parser.add_argument("--run_stage", type=str, default=None)
    parser.add_argument("--policy_slug", type=str, default=None)
    parser.add_argument("--eval_tag", type=str, default=None)
    parser.add_argument("--draw_frames", "--cbf_show", action="store_true",
                        help="draw the per-step render while evaluating (watch it "
                             "live, or save the GIF if --save_gifs). OFF by default: "
                             "a safety-evaluation run is metrics-only so it is fast and cannot "
                             "hit the render-buffer OOM. The numbers are identical "
                             "either way -- this only controls whether a frame is drawn.")
    parser.add_argument("--barrier_device", "--cbf_device", type=str, default="cpu",
                        choices=["cpu", "cuda", "auto"],
                        help="device for the barrier network inside the safety filter. "
                             "cpu (default) is fully reproducible. cuda runs the barrier "
                             "forward passes on the GPU (faster for a FILTERED run, which "
                             "is barrier-bound); auto = cuda if available else cpu. NOTE: "
                             "CPU and GPU float arithmetic differ at ~1e-7, which can flip "
                             "a few borderline keep/drop decisions, so FILTERED numbers may "
                             "shift very slightly vs cpu. The policy/env stay on CPU, so the "
                             "BASELINE (no-filter) numbers are unaffected.")
    # === end safety evaluation args ===

    all_args = parser.parse_known_args(args)[0]
    # [ES] added 15 Dec 2026: layout names used before the renaming still work (onpolicy/utils/old_names.py)
    from onpolicy.utils import old_names
    all_args.scenario_name = old_names.scenario(all_args.scenario_name)

    return all_args


def modify_args(model_dir:str, 
                args:argparse.Namespace, 
                exclude_args:list=['model_dir', 'model_dir_slow', 'slow_agent_ids',
                                'num_agents', 'num_obstacles', 
                                'num_landmarks', 'render_episodes', 'world_size',
                                'seed', 'save_gifs', 'use_render', 'episode_length',
                                'use_dones', 'goal_rew','collaborative', 
                                'min_dist_thresh', 'scenario_name','fair_rew','model_name',
                                'num_walls','zero_shift','min_obs_dist','max_edge_dist',
                                'total_actions', 'formation_type', 'formation_rew']):
    """
    Update args using model config.yaml — but only fill missing values.
    User-provided CLI args take priority.
    """
    import yaml
    with open(str(model_dir) + '/config.yaml') as f:
        ydict = yaml.safe_load(f)

    print('_'*50)
    for k, v in ydict.items():
        if k in exclude_args:
            print(f"Keeping CLI-provided {k} = {vars(args)[k]}")
            continue
        if isinstance(v, dict) and 'value' in v:
            # only update if CLI didn't specify
            if not hasattr(args, k) or getattr(args, k) is None:
                setattr(args, k, v['value'])
    print('_'*50)

    # manual overrides
    args.cuda = False
    args.use_wandb = False
    args.use_render = True
    args.n_rollout_threads = 1
    return args


# === Safety evaluation helpers (added) =========================================
# air_taxi constants (mirrored from multiagent/config.AirTaxiConfig), used only
# to build the world-frame safety filter.
_KTS = 0.514444 * 0.001
_FILTER_V_MIN = 60 * _KTS
_FILTER_V_MAX = 175 * _KTS
_FILTER_ACCEL_MIN = -0.001
_FILTER_ACCEL_MAX = 0.002
_FILTER_ANG_RATE_MAX = 0.075
_FILTER_N_ACCEL = 5
_FILTER_N_ANGRATE = 5
_FILTER_DT = 1.0
_FILTER_SEP = 500 * 0.0003048
_ENV_ACTION_SENSITIVITY = 5.0   # [ES] added: multiagent/environment.py _set_action: agent.action.u *= 5.0 (agent.accel is None)
_FILTER_MAX_EDGE = 2 * 1.60934


def _attach_safety_metrics(runner, all_args, device):
    """Attach the safety-metrics collector (and optionally the safety filter) to the
    runner so render() picks them up. Does nothing unless --safety_metrics is set."""
    if not getattr(all_args, "safety_metrics", False):
        return

    # per-seed list for the result filename (one seed per eval_mpe invocation)
    all_args._seeds = [int(all_args.seed)]
    if not getattr(all_args, "eval_tag", None):
        all_args.eval_tag = getattr(all_args, "run_stage", None) or "eval"

    from onpolicy.algorithms.utils.eval_metrics import EvalCollector

    filtered = bool(getattr(all_args, "safety_filter", False))
    if filtered:
        from onpolicy.algorithms.utils.barrier_gnn import BarrierGNN
        from onpolicy.algorithms.utils.safety_filter import (
            SafetyFilter, build_primitive_table)
        # Barrier device, chosen independently of the (forced-CPU) policy/env device.
        # Only the barrier's GNN forward passes move; all of the filter's geometry
        # stays in CPU numpy, so moving the barrier to CUDA speeds up a barrier-bound
        # FILTERED run without touching the BASELINE path.
        _want = getattr(all_args, "barrier_device", "cpu")
        if _want == "auto":
            _want = "cuda" if torch.cuda.is_available() else "cpu"
        if _want == "cuda" and not torch.cuda.is_available():
            print("[eval] --barrier_device cuda requested but no GPU is visible; using cpu")
            _want = "cpu"
        bdev = torch.device(_want)
        prim_table = build_primitive_table(_FILTER_N_ACCEL, _FILTER_N_ANGRATE,
                                           _FILTER_ACCEL_MIN, _FILTER_ACCEL_MAX,
                                           _FILTER_ANG_RATE_MAX)
        if getattr(all_args, "filter_exact_dynamics", False):   # [ES] added: the moves actually executed
            prim_table = (prim_table * _ENV_ACTION_SENSITIVITY).astype(np.float32)
        if getattr(all_args, "filter_no_barrier", False):
            barrier = None                          # [ES] added: no learned barrier
        else:
            barrier = BarrierGNN(node_obs_dim=7, edge_dim=1,
                             hidden_size=all_args.barrier_hidden,
                             num_layers=all_args.barrier_layers,
                             max_edge_dist=_FILTER_MAX_EDGE).to(bdev)
            from onpolicy.utils.old_names import path as _old_path   # [ES] the pre-15-Dec file name still loads
            barrier.load_state_dict(torch.load(_old_path(all_args.barrier_path), map_location=bdev))
            barrier.eval()
        runner.eval_filter = SafetyFilter(
            barrier=barrier, prim_table=prim_table,
            sep=_FILTER_SEP * all_args.filter_sep_scale, dt=_FILTER_DT,
            v_min=_FILTER_V_MIN, v_max=_FILTER_V_MAX,
            alpha=all_args.barrier_alpha, eps=all_args.barrier_eps,
            horizon=all_args.filter_horizon, fallback=all_args.filter_fallback,
            num_agents=all_args.num_agents,
            neighbour_model=all_args.filter_neighbour_model, device=bdev,
            adaptive_alpha=all_args.filter_adaptive,
            alpha_max=all_args.barrier_alpha_max,
            ell_thresh=all_args.filter_ell_thresh, ell_hi=all_args.filter_ell_hi,
            sense_range=all_args.filter_adaptive_range,
            heading_gate=all_args.filter_heading_gate,
            adaptive_horizon=all_args.filter_adaptive_horizon,
            h_min=all_args.filter_h_min,
            gap_guard=all_args.filter_gap_guard,
            ignore_parked=all_args.filter_ignore_parked,
            horizon_out=all_args.filter_horizon_out,
            route_turn_limit=all_args.filter_route_turn_limit,
            route_lookahead=all_args.filter_route_lookahead,
            route_variant=all_args.filter_route_variant,
            parked_rule=all_args.filter_parked_rule,
            clamp_after=getattr(all_args, "filter_exact_dynamics", False))
        # [ES] added: imperfect sensing (only when one of its flags is non-zero; with --policy_sense the
        # filter instead reads the picture shared with the policy, set up below)
        if not getattr(all_args, "policy_sense", False) and (all_args.sense_pos_sigma > 0 or all_args.sense_vel_sigma > 0 or all_args.sense_delay > 0
                or all_args.sense_smooth or all_args.sense_compensate or all_args.sense_kalman
                or all_args.sense_ground_vel):
            from onpolicy.algorithms.utils.sensing_model import SensingModel
            runner.sensing_model = SensingModel(pos_sigma_km=all_args.sense_pos_sigma / 1000.0,
                                              vel_sigma_kms=all_args.sense_vel_sigma / 1000.0,
                                              delay_steps=all_args.sense_delay, seed=all_args.seed,
                                              smooth=all_args.sense_smooth, compensate=all_args.sense_compensate,
                              kalman=all_args.sense_kalman, ground_vel=all_args.sense_ground_vel)
            print(f"[eval] imperfect sensing ON: position sigma {all_args.sense_pos_sigma} m, velocity sigma "
                  f"{all_args.sense_vel_sigma} m/s, delay {all_args.sense_delay} s, smoothing "
                  f"{all_args.sense_smooth}, latency compensation {all_args.sense_compensate}, ground velocity "
                  f"{all_args.sense_ground_vel}")
        if all_args.filter_adaptive or all_args.filter_adaptive_horizon:
            _hz_desc = (f"horizon {all_args.filter_horizon}->{all_args.filter_h_min} (ADAPTIVE)"
                        if all_args.filter_adaptive_horizon
                        else f"horizon={all_args.filter_horizon} (fixed)")
            print(f"[eval] safety filter attached (neighbour={all_args.filter_neighbour_model}, "
                  f"ADAPTIVE alpha {all_args.barrier_alpha}->{all_args.barrier_alpha_max} "
                  f"[ell_thresh={all_args.filter_ell_thresh}, ell_hi={all_args.filter_ell_hi}, "
                  f"sense={all_args.filter_adaptive_range}, heading_gate={all_args.filter_heading_gate}, "
                  f"gap_guard={all_args.filter_gap_guard}], "
                  f"{_hz_desc}, "
                  f"fallback={all_args.filter_fallback}); barrier={'none' if all_args.filter_no_barrier else all_args.barrier_path}; "
                  f"barrier_device={bdev}")
        else:
            print(f"[eval] safety filter attached (neighbour={all_args.filter_neighbour_model}, "
                  f"alpha={all_args.barrier_alpha}, horizon={all_args.filter_horizon}, "
                  f"fallback={all_args.filter_fallback}); barrier={'none' if all_args.filter_no_barrier else all_args.barrier_path}; "
                  f"barrier_device={bdev}")
    else:
        print("[eval] metrics-only (no filter): recording severity for the raw policy")

    runner.safety_metrics = EvalCollector(filtered=filtered)
    # [ES] added (14 Nov): imperfect sensing for the policy's observations too (one shared picture)
    if getattr(all_args, "policy_sense", False):
        from onpolicy.algorithms.utils.sensing_model import SensingModel, attach_policy_sensing
        _model = SensingModel(pos_sigma_km=all_args.sense_pos_sigma / 1000.0,
                              vel_sigma_kms=all_args.sense_vel_sigma / 1000.0,
                              delay_steps=all_args.sense_delay, seed=all_args.seed,
                              smooth=all_args.sense_smooth, compensate=all_args.sense_compensate,
                              kalman=all_args.sense_kalman, ground_vel=all_args.sense_ground_vel)
        runner.policy_sensing = attach_policy_sensing(runner.envs.envs[0], _model)
        runner.sensing_summary = _model
        print(f"[eval] imperfect sensing ON for the policy (shared with the filter): position sigma "
              f"{all_args.sense_pos_sigma} m, velocity sigma {all_args.sense_vel_sigma} m/s, delay "
              f"{all_args.sense_delay} s, smoothing {all_args.sense_smooth}, latency compensation "
              f"{all_args.sense_compensate}")


def main(args):
    # model_dir = 'trained_models/navigation/Navigation/rmappo/wandb/offline-run-20210720_220614-1eqhk4l1/files'
    parser = get_config()
    all_args = parse_args(args, parser)
    all_args = modify_args(all_args.model_dir, all_args)

    if all_args.algorithm_name == "rmappo" or all_args.algorithm_name == "rmappg":
        assert (
            all_args.use_recurrent_policy or all_args.use_naive_recurrent_policy), ("check recurrent policy!")
    elif all_args.algorithm_name == "mappo" or all_args.algorithm_name == "mappg":
        assert (all_args.use_recurrent_policy and all_args.use_naive_recurrent_policy) == False, (
            "check recurrent policy!")
    else:
        raise NotImplementedError

    assert all_args.use_render, ("Need to set use_render be True")
    assert not (all_args.model_dir == None or all_args.model_dir == ""), ("set model_dir first")
    assert all_args.n_rollout_threads==1, ("only support to use 1 env to render.")
    
    device = torch.device("cpu")

    # run dir
    # run_dir = Path(os.path.split(os.path.dirname(os.path.abspath(__file__)))[0]
    # if not run_dir.exists():
    #     os.makedirs(str(run_dir))

    # seed
    torch.manual_seed(all_args.seed)
    np.random.seed(all_args.seed)

    # env init
    envs = make_render_env(all_args)
    eval_envs = None
    num_agents = all_args.num_agents
    run_dir = None

    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "num_agents": num_agents,
        "device": device,
        "run_dir": run_dir
    }

    # run experiments
    if all_args.share_policy:
        if all_args.env_name == "GraphMPE":
            from onpolicy.runner.shared.graph_mpe_runner import GMPERunner as Runner
        else:
            from onpolicy.runner.shared.mpe_runner import MPERunner as Runner
    else:
        if all_args.env_name == "GraphMPE":
            raise NotImplementedError
        from onpolicy.runner.separated.mpe_runner import MPERunner as Runner
    
    print_args(config['all_args'])

    runner = Runner(config)
    # actor_state_dict = torch.load(str(model_dir) + '/actor.pt')
    # runner.policy.actor.load_state_dict(actor_state_dict)

    # === Safety evaluation (added) — attach the metrics collector and (optionally)
    # the safety filter to the runner before rendering. No-op when --safety_metrics
    # is not set, so the original path is untouched. ===
    _attach_safety_metrics(runner, all_args, device)
    # === end safety evaluation ===

    # For a safety-evaluation run, default to metrics-only mode: the per-step frame (a
    # 700x700 draw every step) is skipped, but every metric is computed exactly
    # the same, so the numbers are identical to runner.render(False) while the run
    # is far faster and carries no risk of the render-buffer OOM. Pass --draw_frames
    # to draw the frame anyway (watch it live, or save the GIF with --save_gifs).
    # A plain invocation (no --safety_metrics) still renders as the original did.
    _metrics_only = (bool(getattr(all_args, "safety_metrics", False))
                         and not getattr(all_args, "draw_frames", False))
    # When watching a safety-evaluation run, use the live window (envs.render('human')) rather
    # than accumulating GIF frames: it shows exactly the same thing, step for step,
    # but holds no frame buffer, so a long watched run can't hit the OOM that GIF
    # saving caused earlier.
    if getattr(all_args, "safety_metrics", False) and getattr(all_args, "draw_frames", False):
        all_args.save_gifs = False
    runner.render(get_metrics=_metrics_only)
    # [ES] added: imperfect-sensing diagnostic
    if getattr(runner, "sensing_model", None) is not None:
        print("[eval] " + runner.sensing_model.summary())
    if getattr(runner, "sensing_summary", None) is not None:
        print("[eval] (policy + filter) " + runner.sensing_summary.summary())
    # [ES] added: sensed parked rule diagnostic (agreement with the simulator flag)
    _f = getattr(runner, "eval_filter", None)
    if _f is not None and getattr(_f, "parked_checks", 0):
        print(f"[eval] sensed parked rule: {_f.parked_disagree} disagreements with the finished "
              f"flag in {_f.parked_checks} aircraft-steps "
              f"({100.0 * _f.parked_disagree / _f.parked_checks:.3f}%)")

    # --- adaptive-ramp diagnostics (how often / how far the ramp engaged) -----
    _filt = getattr(runner, "eval_filter", None)
    if _filt is not None and (getattr(_filt, "adaptive_alpha", False)
                              or getattr(_filt, "adaptive_horizon", False)):
        st = _filt.adaptive_stats
        n = max(1, st["calls"])
        mean_alpha = st["sum_alpha"] / n
        mean_min_ang = st["sum_min_ang"] / n
        frac_ramped = st["ramped"] / n
        min_ang = st["min_min_ang"] if st["min_min_ang"] != float("inf") else float("nan")
        _hz_part = ""
        if getattr(_filt, "adaptive_horizon", False):
            mean_hz = st["sum_horizon"] / n
            _hz_part = (f" mean_horizon={mean_hz:.2f} min_horizon={st['min_horizon']} "
                        f"(h {_filt.horizon}->{_filt.h_min})")
        print(f"[filter-adaptive] agent-steps={st['calls']} "
              f"ramped={frac_ramped:.1%} mean_alpha={mean_alpha:.3f} "
              f"max_alpha={st['max_alpha']:.3f} "
              f"mean_min_angle={mean_min_ang:.3f}rad min_min_angle={min_ang:.3f}rad "
              f"(ell_thresh={_filt.ell_thresh}, ell_hi={_filt.ell_hi}, "
              f"heading_gate={_filt.heading_gate}){_hz_part}"
              + (f" gap_guard_overrides={st['guard'] / n:.1%}" if _filt.gap_guard else ""))

    # --- test-binding diagnostic: which test actually blocks moves? -----------
    # (active aircraft only; aircraft parked at their goal are excluded)
    if _filt is not None and hasattr(_filt, "bind_stats"):
        _tot = sum(b["steps"] for b in _filt.bind_stats.values())
        print(f"[filter-binding] active aircraft-steps={_tot}  "
              f"(parked aircraft-steps excluded: {_filt.bind_skipped_inactive})")
        for _reg, b in _filt.bind_stats.items():
            if b["steps"] == 0:
                continue
            c, n = max(1, b["checks"]), b["steps"]
            print(f"[filter-binding] {_reg}: share={n / max(1, _tot):.1%}  "
                  f"passed={b['passed'] / c:.1%}  barrier-only={b['barrier_only'] / c:.1%}  "
                  f"separation-only={b['separation_only'] / c:.1%}  both={b['both'] / c:.1%}  "
                  f"| barrier decisive={b['steps_barrier_extra'] / n:.1%}  "
                  f"barrier alone left no move={b['steps_barrier_causes_none'] / n:.1%}  "
                  f"no move passed (fallback)={b['steps_none'] / n:.1%}  "
                  f"outside tube={b['steps_outside_tube'] / n:.1%}")

    # post process
    envs.close()

if __name__ == "__main__":
    main(sys.argv[1:])
