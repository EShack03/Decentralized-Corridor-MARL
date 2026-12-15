# New corridor layouts (added 10-12 Nov 2026)

All new layouts are **new files** in `multiagent/custom_scenarios/`; no original scenario
file is changed. They reuse the original scenarios' dynamics, observations, graph,
reward terms, phase/gate rules and success rule (an aircraft succeeds when it exits its
final corridor correctly). A figure of the real corridor geometry with one episode of
paths per layout is kept outside the repo (PNG files are git-ignored).

| File (`--scenario_name`) | Results folder | What it is | Question it answers |
|---|---|---|---|
| `three_phase_graph_sequential_entrygoal` | `seq_entrygoal` | Sequential bend; while in corridor 1 the observed target is corridor 2's entrance instead of 1.25 km straight past corridor 1's exit | Does the far-away intermediate target cause the conflicts at the bend? |
| `three_phase_graph_crossing` | `crossing` | Two one-corridor routes (4 km x 600 m, like the single corridor) crossing at 90 deg | Crossing traffic with no merge |
| `three_phase_graph_merge_angle90` / `_angle180` | `merge90` / `merge180` | The merge with its arms 90 / 180 deg apart; `_angle90` reproduces `three_phase_graph_merge` exactly (checked: identical metrics, seed 1); 180 deg is a T-junction (arm exits 330 m apart, facing each other) | Head-on approach to a merge (stress case; real procedures join at about 30 deg, at most 45) |
| `three_phase_graph_merge_unbalanced` | `unbalanced` | The merge with 80 % of aircraft on one arm, arriving in bunches of 3 (0.46 km apart, 3 km between bunches) | Platoons at the merge; is the light arm starved? |
| `three_phase_graph_merge_uturn` | `vertiport` | Merge-U-turn: two inbound arms merge into one merged corridor leading down; every aircraft turns round through a short crossover corridor (two 90 deg junctions laid out like the sequential bend), flies back up a parallel return corridor flown the other way (2.4 km away) and leaves by an exit arm. No landing is modelled | A merge, a guided U-turn and opposite-direction traffic in one airspace |

Added 12 Nov 2026 (realistic layouts, each specification fixed before any test run):

| File (`--scenario_name`) | Results folder | What it is | Question it answers |
|---|---|---|---|
| `three_phase_graph_two_way_river` | `river2way` | Two-way river: one corridor along a winding river carries both directions, each keeping to its own side (two one-way lanes, centre lines 0.6 km apart), modelled on the Hudson River corridor | Two-way traffic in one corridor and following through gentle bends |
| `three_phase_graph_triple_merge` | `triplemerge` | Triple merge: three inbound routes at 60, 0 and -60 deg converge on one merged corridor | Three streams sequenced onto one bottleneck |
| `three_phase_graph_successive_joins` | `ladder` | Successive joins: two feeders join a trunk at 30 deg at two points, modelled on London's helicopter routes | Does joining get harder as the stream being joined gets busier? |
| `three_phase_graph_branching_trunk` | `branch` | Branching trunk: one trunk splits into two branches at +/-25 deg (not used in the final results) | Diverging traffic |

Variants used to explain results (12 Nov 2026):

| File (`--scenario_name`) | Results folder | What it is |
|---|---|---|
| `three_phase_graph_sequential_narrow` | (no results kept) | The sequential bend with 400 m wide corridors instead of 750 m |
| `three_phase_graph_sequential_factorial_<none\|g\|s\|w\|gs\|gw\|sw\|gsw>` | `seqmix_<...>` | The sequential bend with any combination of three merge-U-turn settings: G goal spacing, S spawn spacing, W 400 m width (`none` = the original sequential layout). Shared code: `three_phase_graph_sequential_factorial.py` |
| `..._hidegoals` versions | `..._hidegoals` | The same layout with the goal-landmark nodes hidden from the policy's graph (`goal_node_hiding.py`) |

`three_phase_graph_network_base.py` holds the shared code (not runnable by itself):
the merge geometry with a chosen arm angle, and `NetworkScenario`, which builds any
layout from a list of corridors and routes (any number of corridors per route) and
reuses the merge reward unchanged by showing it the aircraft's current and next
corridor for the duration of that one call.

Evaluation queue: `queue_newscen.txt` (no filter vs the final filter: constant
velocity, ignore parked, 3 s, no learned barrier, separation x1.2; 10/15/20 aircraft;
3 seeds x 30 episodes; 300 s). Tags `NS_none_tanh` / `NS_F12_tanh` go to
`run_results/16_new_scenarios/<folder>/`. `_angle90` is not in the queue because it
is identical to the existing merge results.

## Names before 15 Dec 2026

Five layout files were renamed on 15 Dec 2026 so that each name says what the layout is. The layouts
themselves did not change. Results recorded before then keep the names they were recorded with (in their
file names, their results folders and the `scenario=` line inside each file), and commands written with the
old names still run the same layout (`onpolicy/utils/old_names.py`).

| Layout | File (`--scenario_name`) now | File before 15 Dec | Short key in `eval_settings.SC` (old key) |
|---|---|---|---|
| Merge-U-turn | `three_phase_graph_merge_uturn` | `three_phase_graph_vertiport` | `merge_uturn` (`vertiport`) |
| Successive joins | `three_phase_graph_successive_joins` | `three_phase_graph_ladder` | `joins` (`ladder`) |
| Two-way river | `three_phase_graph_two_way_river` | `three_phase_graph_river2way` | `river` |
| Branching trunk | `three_phase_graph_branching_trunk` | `three_phase_graph_branch` | `branch` |
| Sequential factorial | `three_phase_graph_sequential_factorial[_<x>][_hidegoals]` | `three_phase_graph_seqmix[_<x>][_hidegoals]` | - |

The `--cbf_*` command-line flags were renamed at the same time (for example `--cbf_filter` is now
`--safety_filter`, `--cbf_horizon` is `--filter_horizon`, `--cbf_sense_pos_sigma` is `--sense_pos_sigma`); the
old flag names are still accepted. The full list is in `onpolicy/utils/old_names.py`.
