"""Synthetic small original-engine curriculum, separate from original datasets."""
from copy import deepcopy
from coc_battle import validate_attack_options


def make_task(*, orientation=0, budget=6, level=1, shifted=False):
    cannon_positions = ((29, 23), (18, 23), (23, 18), (23, 29))
    x, y = cannon_positions[orientation % 4]
    shift = 1 if shifted else 0
    scenario = {
        'id': 'training-curriculum', 'title': '原版小场景训练课程',
        'configuration_policy': 'input-levels-v1', 'battle_mode': 'direct',
        'army': [{'data': 4000000, 'level': level, 'count': budget}],
        'spells': [], 'heroes': [], 'actions': [], 'max_steps': 16000,
        'attacker': {'town_hall_lvl': 2},
        'defender': {'town_hall_lvl': 1},
        'layout': {'exp_ver': 2, 'buildings': [
            {'id': 500000000, 'data': 1000001, 'lvl': 1, 'x': 23+shift, 'y': 23},
            {'id': 500000001, 'data': 1000008, 'lvl': 0, 'x': x+shift, 'y': y}],
            'traps': [], 'heroFlags': [], 'obstacles': [], 'decos': [], 'units': []}}
    profile = validate_attack_options({
        'task': 'planner', 'townhall_level': 3, 'castle_level': 0,
        'capacities': {'army_housing': budget, 'spell_housing': 0},
        'army': [{'type_id': ident, 'level': level, 'available_count': None} for ident in (4000000, 4000001)]})
    return scenario, profile


def army_from_choice(action, profile, *, bins=7):
    if not 0 <= action < bins:
        raise ValueError('Invalid composition choice')
    budget = profile['capacities']['army_housing']
    barbarians = round(action*budget/(bins-1))
    units = []
    for ident, count in ((4000000, barbarians), (4000001, budget-barbarians)):
        if count:
            units.append({'type_id': ident, 'count': count})
    return {'schema_version': 'coc-army-plan-v1', 'army': units,
            'spells': [], 'heroes': [], 'equipment': [], 'reinforcements': []}
