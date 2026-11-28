"""Public simulation interface. Importing this package starts no engine or GPU."""
from .environment import HeadlessBattle
from .profiles import attack_options_from_scenario, validate_attack_options
from .draft_context import build_draft_context
from .army_plan import army_plan_from_scenario, validate_army_plan, compile_army_plan
from .scenario_sampler import sample_defender_reinforcements

__all__ = ['HeadlessBattle', 'attack_options_from_scenario', 'validate_attack_options',
           'build_draft_context', 'army_plan_from_scenario', 'validate_army_plan', 'compile_army_plan',
           'sample_defender_reinforcements']

from .spatial import SpatialObserver, native_actions
__all__ += ['SpatialObserver', 'native_actions']
