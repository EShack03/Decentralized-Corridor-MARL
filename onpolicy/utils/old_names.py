"""[ES] added 15 Dec 2026: names used before the 15 Dec renaming, still accepted.

Files, layouts and command-line flags were renamed on 15 Dec 2026 so that each name says what
the thing is. Nothing about what they do changed. Commands written with the old names still
run the same thing:
  * old --cbf_* flags are accepted as second names of the new flags (see eval_mpe.py,
    train_mpe.py, train_mpe_lag.py, train_learned_barrier.py);
  * old layout (scenario) names and old layout keys of eval_settings.SC are mapped to the new
    ones by the functions below;
  * the old file name of the learned barrier's weights still loads.
Results recorded before 15 Dec keep the names they were recorded with (file names, results
folders, the '# config:' line of each result file); the tables below map them.
"""
import os

# layout (scenario) files: old name -> new name
SCENARIOS = {
    "three_phase_graph_vertiport": "three_phase_graph_merge_uturn",
    "three_phase_graph_ladder": "three_phase_graph_successive_joins",
    "three_phase_graph_branch": "three_phase_graph_branching_trunk",
    "three_phase_graph_river2way": "three_phase_graph_two_way_river",
    "three_phase_graph_seqmix": "three_phase_graph_sequential_factorial",
}
for _x in ("none", "g", "s", "w", "gs", "gw", "sw", "gsw"):
    SCENARIOS[f"three_phase_graph_seqmix_{_x}"] = f"three_phase_graph_sequential_factorial_{_x}"
    SCENARIOS[f"three_phase_graph_seqmix_{_x}_hidegoals"] = f"three_phase_graph_sequential_factorial_{_x}_hidegoals"

# short layout keys (eval_settings.SC, the layout column of timing.csv files): old -> new
LAYOUT_KEYS = {"vertiport": "merge_uturn", "ladder": "joins"}

# command-line flags and the matching keys of a result file's '# config:' line: old -> new
FLAGS = {
    "cbf_eval": "safety_metrics", "cbf_filter": "safety_filter", "cbf_show": "draw_frames",
    "cbf_barrier": "barrier_path", "cbf_device": "barrier_device", "cbf_hidden": "barrier_hidden",
    "cbf_layers": "barrier_layers", "cbf_alpha": "barrier_alpha", "cbf_eps": "barrier_eps",
    "cbf_alpha_max": "barrier_alpha_max", "cbf_train_barrier": "load_barrier",
    "cbf_reward_coef": "barrier_reward_coef", "cbf_reward_margin": "barrier_reward_margin",
    "cbf_rollout_episodes": "barrier_rollout_episodes", "cbf_epochs": "barrier_epochs",
    "cbf_lr": "barrier_lr", "cbf_margin": "barrier_margin",
    "cbf_no_barrier": "filter_no_barrier", "cbf_horizon": "filter_horizon", "cbf_fallback": "filter_fallback",
    "cbf_neighbour_model": "filter_neighbour_model", "cbf_adaptive": "filter_adaptive",
    "cbf_ell_thresh": "filter_ell_thresh", "cbf_ell_hi": "filter_ell_hi", "cbf_sense_range": "filter_adaptive_range",
    "cbf_heading_gate": "filter_heading_gate", "cbf_adaptive_horizon": "filter_adaptive_horizon",
    "cbf_h_min": "filter_h_min", "cbf_sep_scale": "filter_sep_scale",
    "cbf_route_turn_limit": "filter_route_turn_limit", "cbf_route_lookahead": "filter_route_lookahead",
    "cbf_route_variant": "filter_route_variant", "cbf_exact_dynamics": "filter_exact_dynamics",
    "cbf_parked_rule": "filter_parked_rule", "cbf_horizon_out": "filter_horizon_out",
    "cbf_log_interventions": "filter_log_interventions", "cbf_ignore_parked": "filter_ignore_parked",
    "cbf_gap_guard": "filter_gap_guard", "cbf_filter_in_loop": "filter_in_loop",
    "cbf_filter_eps": "filter_in_loop_eps",
    "cbf_sense_pos_sigma": "sense_pos_sigma", "cbf_sense_vel_sigma": "sense_vel_sigma",
    "cbf_sense_delay": "sense_delay", "cbf_sense_smooth": "sense_smooth",
    "cbf_sense_compensate": "sense_compensate", "cbf_sense_kalman": "sense_kalman",
    "cbf_sense_ground_vel": "sense_ground_vel",
}

# files: old name -> new name
FILES = {"cbf_stage1_barrier.pt": "learned_barrier.pt"}

# environment variables: new name -> old name
ENV = {"FILTER_TRACE": "CBF_TRACE"}


def scenario(name):
    """Current name of a layout given by its old or current name."""
    return SCENARIOS.get(name, name)


def scenario_names(name):
    """Every name a result file of this layout can carry: the current name first, then the old ones."""
    new = scenario(name)
    return [new] + [o for o, n in SCENARIOS.items() if n == new]


def layout_key(key):
    """Current short layout key given by its old or current key."""
    return LAYOUT_KEYS.get(key, key)


def path(p):
    """A file path given by its old or current name: the old name is used only if that file exists."""
    if p is None or os.path.exists(p):
        return p
    head, tail = os.path.split(p)
    return os.path.join(head, FILES[tail]) if tail in FILES else p


def env(name, default=None):
    """An environment variable read by its current name, else by its old name."""
    v = os.environ.get(name)
    return v if v is not None else os.environ.get(ENV.get(name, ""), default)


def config_key(key):
    """Current name of a '# config:' key of a result file recorded before 15 Dec."""
    return FLAGS.get(key, key)
