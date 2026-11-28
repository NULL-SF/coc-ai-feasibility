"""Load a scenario into the logic mode owned by the original visual GameMode.

Uses the same whole native battle-input entry points as the verified component,
but retains the original GameMode's manager listeners and display objects.
"""
import json
from battle_environment import BattleEnvironment
from engine_runtime import OUT
from probe_first_battle import SCENARIO
from extended_battle_inputs import make_home, make_avatar, fill_inventory
from original_battle_mode import load_original_attack


def load_battle(runtime, visual_game, scenario, *, batch_initial=False):
    r = runtime
    env = BattleEnvironment.__new__(BattleEnvironment)
    env.scenario = scenario
    env.runtime = r
    env.home = make_home(r, scenario.get('layout', SCENARIO))
    env.attacker = make_avatar(r, scenario.get('attacker'))
    env.defender = make_avatar(r, scenario.get('defender'))
    env.inventory = fill_inventory(r, env.attacker, scenario['army'] + scenario.get('spells', []) + scenario.get('heroes', []))
    env.mode = r.read64(visual_game + 0x160)
    env.level = r.read64(env.mode + 0x10)
    report = {'pid': r.info['process'], 'visual_game': hex(visual_game),
              'mode': hex(env.mode), 'level_before': hex(env.level),
              'visual_manager': hex(r.read64(r.base + 0x194f2d0)),
              'official_client_equivalence_verified': False}
    (OUT / 'native-scene-battle-load.json').write_text(json.dumps(report, indent=2))
    try:
        env.mode_info = load_original_attack(r, env.mode, env.home, env.defender, env.attacker, scenario)
        report.update(env.mode_info)
    except Exception as exc:
        report['error'] = str(exc)
        report['battle_loaded'] = False
        (OUT / 'native-scene-battle-load.json').write_text(json.dumps(report, indent=2))
        raise
    env.level = r.read64(env.mode + 0x10)
    env.step_index = 0
    env.commands = []
    env.queued = []
    env.names = {}
    initial = (r.rpc.observe(hex(env.level), hex(env.mode), hex(env.attacker), env.inventory, 0)
               if batch_initial else env.observe())
    report.update(battle_loaded=True, level_after=hex(env.level), initial_frame=initial,
                  visual_object_counts=object_counts(r))
    (OUT / 'native-scene-battle-load.json').write_text(json.dumps(report, indent=2))
    return env


def object_counts(r):
    manager = r.read64(r.base + 0x194f2d0)
    if not manager:
        return None
    return [(r.read64(manager + 0x20 + k * 24) - r.read64(manager + 0x18 + k * 24)) // 8
            for k in range(11)]
