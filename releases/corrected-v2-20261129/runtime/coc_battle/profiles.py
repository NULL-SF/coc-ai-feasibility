"""Explicit per-battle attack options; no account service or inferred upgrades."""
from copy import deepcopy

from ._legacy import NATIVE
from full_configuration import choices, building, equipment_options
from level_configuration import castle_options
from original_data_catalog import record, level_value
from input_validation import integer
from offense_options import permanent_choices

SCHEMA = 'coc-attack-options-v1'
CAPACITY_KEYS = ('army_housing', 'spell_housing', 'hero_slots', 'own_siege_count',
                 'reinforcement_housing', 'reinforcement_siege_count', 'reinforcement_spell_housing')


def object_fields(value, allowed, label):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(label + ': unsupported fields or expected object')
    return value


def rows(value, label):
    if not isinstance(value, list) or len(value) > 100:
        raise ValueError(label + ': expected at most 100 entries')
    return value


def housing(group, ident, level):
    table = 'spells' if group == 'spells' or ident//1000000==26 else 'characters'
    return int(level_value(record(table, ident), level-1, 'HousingSpace', '0'))


def validate_attack_options(value):
    """Normalize declared limits against pinned upper bounds, never maximize them.

    A planner declares already-unlocked types/levels. The caller supplies actual
    capacity and availability; pinned TH bounds alone do not certify account
    progression, laboratory or special licences.
    """
    object_fields(value, ('schema_version', 'task', 'townhall_level', 'castle_level',
                         'capacities', 'army', 'spells', 'heroes', 'equipment',
                         'reinforcements', 'source', 'pets', 'super_troop_limit'), 'attack_options')
    if value.get('schema_version', SCHEMA) != SCHEMA:
        raise ValueError('Unsupported attack options schema')
    task = value.get('task', 'planner')
    if task not in ('planner', 'fixed_inventory'):
        raise ValueError('Expected planner or fixed_inventory')
    th = integer(value['townhall_level'], 1, 18)
    castle = integer(value.get('castle_level', 0), 0, building('Clan Castle', th)[1])
    options = castle_options(permanent_choices(th), castle)
    ceilings = dict(zip(CAPACITY_KEYS, (options['capacities']['army'], options['capacities']['spells'],
        options['hero_slots'], options['capacities']['own_siege'],
        options['capacities']['troops'], options['capacities']['siege'],options['capacities']['donated_spells'])))
    supplied = object_fields(value['capacities'], CAPACITY_KEYS, 'capacities')
    capacities = {key: integer(supplied.get(key, 0), 0, ceilings[key]) for key in CAPACITY_KEYS}
    result = {'schema_version': SCHEMA, 'task': task, 'townhall_level': th,
              'castle_level': castle, 'capacities': capacities}
    source = value.get('source', 'explicit')
    if source not in ('explicit', 'scenario_inventory'):
        raise ValueError('Unsupported attack options source')
    result['source'] = source
    if 'super_troop_limit' in value:
        result['super_troop_limit'] = integer(value['super_troop_limit'], 0, options['super_troop_limit'])
    for group in ('army', 'spells', 'heroes', 'reinforcements'):
        lookup = {o['data']: o for o in options[group]}
        seen = set()
        output = []
        for row in rows(value.get(group, []), group):
            object_fields(row, ('type_id', 'level', 'available_count', 'housing', 'siege'), group)
            ident = integer(row['type_id'], 0, 200000000)
            if ident in seen or ident not in lookup:
                raise ValueError(group + ': duplicate or unavailable type')
            seen.add(ident)
            limit = lookup[ident]
            level = integer(row['level'], limit.get('min_level', 1), limit['level'])
            count = row.get('available_count')
            if count is not None:
                count = integer(count, 0, 1 if group == 'heroes' else 1000)
            elif task == 'fixed_inventory':
                raise ValueError('fixed_inventory requires available_count for every item')
            item = {'type_id': ident, 'level': level, 'available_count': count}
            if group != 'heroes':
                item.update(housing=housing(group, ident, level), siege=limit.get('siege', False))
                for field in ('housing', 'siege'):
                    if field in row and (type(row[field]) is not type(item[field]) or row[field] != item[field]):
                        raise ValueError('Incorrect derived '+field)
            elif 'housing' in row or 'siege' in row:
                raise ValueError('Heroes do not have housing or siege fields')
            output.append(item)
        result[group] = sorted(output, key=lambda o: o['type_id'])
    if not any(result[g] for g in ('army','spells','heroes','reinforcements')):
        raise ValueError('At least one declared attacking resource is required')
    equipment_by_id = {}
    for hero in result['heroes']:
        hero_meta = {'data': hero['type_id'], 'name': record('heroes', hero['type_id'])['name'],
                     'level': hero['level']}
        for option in equipment_options(th, hero_meta):
            equipment_by_id.setdefault(option['data'], {})[hero['type_id']] = option['level']
    result['equipment'] = []
    seen = set()
    for row in rows(value.get('equipment', []), 'equipment'):
        object_fields(row, ('type_id', 'level'), 'equipment')
        ident = integer(row['type_id'], 0, 200000000)
        limits = equipment_by_id.get(ident)
        if ident in seen or not limits:
            raise ValueError('Duplicate, incompatible or unavailable equipment')
        seen.add(ident)
        level = integer(row['level'], 1, max(limits.values()))
        result['equipment'].append({'type_id': ident, 'level': level})
    result['equipment'].sort(key=lambda o: o['type_id'])
    if 'pets' in value:
        available_pets = {o['data']: o for o in options['pets']}
        result['pets'] = []; seen = set()
        for row in rows(value['pets'], 'pets'):
            object_fields(row, ('type_id', 'level'), 'pets')
            ident = integer(row['type_id'], 73000000, 73999999)
            if ident not in available_pets or ident in seen:
                raise ValueError('Duplicate or unavailable pet')
            seen.add(ident)
            result['pets'].append(dict(type_id=ident,
                level=integer(row['level'], 1, available_pets[ident]['level'])))
        result['pets'].sort(key=lambda o: o['type_id'])
    return result


def attack_options_from_scenario(scenario):
    """Conservative fallback: only existing inventory, not all TH unlocks.

    Army/spell/hero limits are inventory totals, not inferred real camp levels.
    A caller planning new armies should supply explicit attack options instead.
    """
    attacker = scenario.get('attacker', {})
    if 'town_hall_lvl' not in attacker:
        raise ValueError('Attacker town hall must be supplied; do not infer it from the target')
    th = integer(attacker['town_hall_lvl'], 0, 17)+1
    if attacker.get('alliance_units') and 'castle_lvl' not in attacker:
        raise ValueError('Attacking Clan Castle level is required for reinforcement inventory')
    castle = attacker['castle_lvl']+1 if 'castle_lvl' in attacker else 0
    if building('Clan Castle', th)[1] == 0:
        castle = 0
    raw = {'schema_version': SCHEMA, 'task': 'fixed_inventory', 'townhall_level': th,
           'castle_level': castle, 'source': 'scenario_inventory'}
    for group in ('army', 'spells', 'heroes'):
        raw[group] = [{'type_id': o['data'], 'level': o['level'], 'available_count': o['count']}
                      for o in scenario.get(group, [])]
    from donation_levels import donation_level
    raw['reinforcements'] = [{'type_id': o['id'], 'level': donation_level(o['id'],o['lvl']), 'available_count': o['cnt']}
                             for o in attacker.get('alliance_units', []) if o['cnt']]
    equipment = attacker.get('character_item_upgrades', [])
    raw['equipment'] = [{'type_id': ident, 'level': level+1} for ident, level in zip(equipment[::2], equipment[1::2])]
    # Account inventories may include items for unselected heroes. Keep only
    # equipment usable by the explicitly supplied hero inventory.
    permitted = set()
    for hero in raw['heroes']:
        permitted.update(o['data'] for o in equipment_options(th, {
            'data': hero['type_id'], 'name': record('heroes', hero['type_id'])['name'], 'level': hero['level']}))
    raw['equipment'] = [o for o in raw['equipment'] if o['type_id'] in permitted]
    if 'pet_upgrades' in attacker or 'pets' in attacker:
        raw['pets'] = [dict(type_id=o['id'], level=o['cnt']+1)
                       for o in attacker.get('pet_upgrades', [])]
    army = scenario.get('army', [])
    is_siege = lambda o: level_value(record('characters', o['data']), 0, 'ProductionBuilding') == 'Siege Workshop'
    raw['capacities'] = {
        'army_housing': sum(housing('army', o['data'], o['level'])*o['count'] for o in army if not is_siege(o)),
        'spell_housing': sum(housing('spells', o['data'], o['level'])*o['count'] for o in scenario.get('spells', [])),
        'hero_slots': len(scenario.get('heroes', [])),
        'own_siege_count': sum(o['count'] for o in army if is_siege(o)),
        'reinforcement_housing': sum(housing('reinforcements', o['type_id'], o['level'])*o['available_count']
            for o in raw['reinforcements'] if o['type_id']//1000000==4 and level_value(record('characters', o['type_id']), 0, 'ProductionBuilding') != 'Siege Workshop'),
        'reinforcement_spell_housing': sum(housing('reinforcements',o['type_id'],o['level'])*o['available_count'] for o in raw['reinforcements'] if o['type_id']//1000000==26),
        'reinforcement_siege_count': sum(o['available_count'] for o in raw['reinforcements']
            if o['type_id']//1000000==4 and level_value(record('characters', o['type_id']), 0, 'ProductionBuilding') == 'Siege Workshop')}
    return validate_attack_options(raw)


def attack_options_input(value):
    """Strip derived fields before revalidation or user editing."""
    result = deepcopy(value)
    for group in ('army', 'spells', 'reinforcements'):
        for row in result.get(group, []):
            row.pop('housing', None)
            row.pop('siege', None)
    return result
