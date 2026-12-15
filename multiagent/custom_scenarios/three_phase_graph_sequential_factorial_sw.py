"""[ES] added: sequential bend with the merge-U-turn's spawn, width. See three_phase_graph_sequential_factorial.py."""
from multiagent.custom_scenarios import three_phase_graph_sequential_factorial as _m


class Scenario(_m.Scenario):
	UTURN_GOAL = False
	UTURN_SPAWN = True
	UTURN_WIDTH = True
