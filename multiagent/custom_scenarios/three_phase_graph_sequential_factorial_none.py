"""[ES] added: sequential bend, all three off (= original sequential, control). See three_phase_graph_sequential_factorial.py."""
from multiagent.custom_scenarios import three_phase_graph_sequential_factorial as _m


class Scenario(_m.Scenario):
	UTURN_GOAL = False
	UTURN_SPAWN = False
	UTURN_WIDTH = False
