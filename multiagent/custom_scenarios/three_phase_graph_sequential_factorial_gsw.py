"""[ES] added: sequential bend with the merge-U-turn's goal spacing, spawn, width. See three_phase_graph_sequential_factorial.py."""
from multiagent.custom_scenarios import three_phase_graph_sequential_factorial as _m


class Scenario(_m.Scenario):
	UTURN_GOAL = True
	UTURN_SPAWN = True
	UTURN_WIDTH = True
