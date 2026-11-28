"""Validate model choices and compile actual levels into a native scenario."""
from copy import deepcopy

from ._legacy import NATIVE
from .profiles import validate_attack_options, object_fields, rows
from full_configuration import equipment_options
from level_configuration import input_policy, sync_equipment, sync_castle, castle_options
from full_configuration import choices
from original_data_catalog import record, level_value
from input_validation import integer

SCHEMA = 'coc-army-plan-v1'


def validate_army_plan(value, attack_options):
    profile = validate_attack_options(attack_options)
    object_fields(value, ('schema_version', 'army', 'spells', 'heroes', 'reinforcements', 'equipment', 'hero_modes', 'pets'), 'army_plan')
    if value.get('schema_version', SCHEMA) != SCHEMA:
        raise ValueError('Unsupported army plan schema')
    result = {'schema_version': SCHEMA}
    used = {key: 0 for key in profile['capacities']}
    for group in ('army', 'spells', 'heroes', 'reinforcements'):
        available = {o['type_id']: o for o in profile[group]}
        selected = []
        seen = set()
        for row in rows(value.get(group, []), group):
            # In particular, level is not a model-controlled parameter.
            object_fields(row, ('type_id', 'count'), 'army_plan.'+group)
            ident = integer(row['type_id'], 0, 200000000)
            if ident not in available or ident in seen:
                raise ValueError(group+': duplicate or not in attack options')
            seen.add(ident)
            count = integer(row.get('count', 1), 1, 1 if group == 'heroes' else 1000)
            option = available[ident]
            if option['available_count'] is not None and count > option['available_count']:
                raise ValueError(group+': count exceeds available inventory')
            if group == 'heroes':
                key, amount = 'hero_slots', count
            elif group == 'spells':
                key, amount = 'spell_housing', option['housing']*count
            elif group == 'army':
                key = 'own_siege_count' if option['siege'] else 'army_housing'
                amount = count if option['siege'] else option['housing']*count
            else:
                key = 'reinforcement_spell_housing' if ident//1000000==26 else 'reinforcement_siege_count' if option['siege'] else 'reinforcement_housing'
                amount = count if option['siege'] else option['housing']*count
            used[key] += amount
            selected.append({'type_id': ident, 'count': count})
        result[group] = selected
    if not any(result[g] for g in ('army','spells','heroes','reinforcements')):
        raise ValueError('Army plan requires an attacking resource')
    from offense_options import super_rules, global_number
    if sum(o['type_id'] in super_rules() for o in result['army']) > profile.get('super_troop_limit', global_number('MAX_ACTIVE_SUPER_LICENCES')):
        raise ValueError('Army plan exceeds active super troop type limit')
    for key, amount in used.items():
        if amount > profile['capacities'][key]:
            raise ValueError(key+': plan exceeds declared capacity')
    if used.get('own_siege_count',0)+used.get('reinforcement_siege_count',0)>1:
        raise ValueError('Own and donated siege machines share one selected slot')
    selected_heroes = {o['type_id'] for o in result['heroes']}
    heroes = {o['type_id']: o for o in profile['heroes']}
    owned = {o['type_id']: o for o in profile['equipment']}
    seen = set()
    result['equipment'] = []
    for row in rows(value.get('equipment', []), 'equipment'):
        object_fields(row, ('hero_type_id', 'item_type_ids'), 'army_plan.equipment')
        hero_id = integer(row['hero_type_id'], 28000000, 28999999)
        if hero_id not in selected_heroes or hero_id in seen:
            raise ValueError('Equipment requires a unique selected hero')
        seen.add(hero_id)
        ids = row['item_type_ids']
        if not isinstance(ids, list) or len(ids) > 2:
            raise ValueError('Each hero allows up to two different owned equipment items')
        ids = [integer(ident, 0, 200000000) for ident in ids]
        if len(set(ids)) != len(ids) or any(ident not in owned for ident in ids):
            raise ValueError('Each hero allows up to two different owned equipment items')
        limits = {o['data']: o['level'] for o in equipment_options(profile['townhall_level'], {
            'data': hero_id, 'name': record('heroes', hero_id)['name'], 'level': heroes[hero_id]['level']})}
        if any(ident not in limits or owned[ident]['level'] > limits[ident] for ident in ids):
            raise ValueError('Equipment incompatible with selected hero or actual hero level')
        result['equipment'].append({'hero_type_id': hero_id, 'item_type_ids': ids})
    for hero in sorted(selected_heroes-seen):
        result['equipment'].append(dict(hero_type_id=hero,item_type_ids=[]))
    if 'pets' in value:
        result['pets'] = []; pet_ids = set(); pet_heroes = set()
        owned_pets = {o['type_id'] for o in profile.get('pets', [])}
        for row in rows(value['pets'], 'army_plan.pets'):
            object_fields(row, ('hero_type_id', 'pet_type_id'), 'army_plan.pets')
            hero = integer(row['hero_type_id'], 28000000, 28999999)
            pet = integer(row['pet_type_id'], 73000000, 73999999)
            if hero not in selected_heroes or hero in pet_heroes or pet not in owned_pets or pet in pet_ids:
                raise ValueError('Pets require unique selected heroes and unique owned pets')
            pet_ids.add(pet); pet_heroes.add(hero)
            result['pets'].append(dict(hero_type_id=hero, pet_type_id=pet))
    if 'hero_modes' in value:
        result['hero_modes']=[];seen_modes=set()
        for row in rows(value['hero_modes'],'army_plan.hero_modes'):
            object_fields(row,('hero_type_id','mode'),'army_plan.hero_modes')
            hero=integer(row['hero_type_id'],28000000,28999999)
            if hero not in selected_heroes or hero in seen_modes or level_value(record('heroes',hero),0,'HasAltMode','FALSE')!='TRUE':
                raise ValueError('Hero mode requires a unique selected hero with an alternate mode')
            seen_modes.add(hero)
            result['hero_modes'].append(dict(hero_type_id=hero,mode=integer(row['mode'],0,1)))
    return result


def army_plan_from_scenario(scenario):
    """An existing explicit army becomes choices, without granting new items."""
    result = {'schema_version': SCHEMA}
    for group in ('army', 'spells', 'heroes'):
        result[group] = [{'type_id': o['data'], 'count': o['count']} for o in scenario.get(group, [])]
    avatar = scenario.get('attacker', {})
    if 'pets' in avatar:
        result['pets'] = [dict(hero_type_id=h, pet_type_id=p)
                          for h,p in zip(avatar['pets'][::2], avatar['pets'][1::2])]
    result['reinforcements'] = [{'type_id': o['id'], 'count': o['cnt']}
                                for o in avatar.get('alliance_units', []) if o['cnt']]
    if avatar.get('hero_modes'):
        selected={o['type_id'] for o in result['heroes']}
        result['hero_modes']=[dict(hero_type_id=o['id'],mode=o['cnt']) for o in avatar['hero_modes'] if o['id'] in selected]
    pairs = avatar.get('character_item_equipped_characters', [])
    slots = avatar.get('character_item_equipped_slots', [])
    order = dict(zip(slots[::2], slots[1::2]))
    result['equipment'] = []
    for hero in result['heroes']:
        ids = [ident for ident, assigned in zip(pairs[::2], pairs[1::2]) if assigned == hero['type_id']]
        ids.sort(key=lambda ident: order.get(ident, 0))
        result['equipment'].append({'hero_type_id': hero['type_id'], 'item_type_ids': ids})
    return result


def compile_army_plan(scenario, attack_options, army_plan):
    """Return a new native input. Keep defender/layout truth out of the policy.

    This is an environment-side operation; its result is not an actor input.
    Enemy levels, garrison and traps are not changed to match the chosen army.
    """
    profile = validate_attack_options(attack_options)
    plan = validate_army_plan(army_plan, profile)
    s = input_policy(scenario)
    s['actions'] = []
    for group in ('army', 'spells', 'heroes'):
        available = {o['type_id']: o for o in profile[group]}
        s[group] = [{'data': o['type_id'], 'count': o['count'], 'level': available[o['type_id']]['level']}
                    for o in plan[group]]
    avatar = s.setdefault('attacker', {})
    avatar['town_hall_lvl'] = profile['townhall_level']-1
    avatar['castle_lvl'] = max(0, profile['castle_level']-1)
    for group, field in (('army', 'unit_upgrades'), ('spells', 'spell_upgrades'), ('heroes', 'hero_upgrade')):
        avatar[field] = [{'id': o['type_id'], 'cnt': o['level']-1} for o in profile[group]]
    avatar['home_village_hero_line_up'] = [o['data'] for o in s['heroes']]
    # Replacing a plan also replaces bindings; never inherit an old hero's pet.
    avatar['pets'] = [ident for row in plan.get('pets', [])
                      for ident in (row['hero_type_id'], row['pet_type_id'])]
    avatar['pet_upgrades'] = [dict(id=o['type_id'], cnt=o['level']-1)
                             for o in profile.get('pets', [])]
    # Explicit available heroes are ready for this task. Old unrelated avatar
    # states/health must not override newly supplied attack options.
    avatar['hero_states'] = [{'id': o['data'], 'cnt': 3} for o in s['heroes']]
    avatar['hero_health'] = []
    # A newly selected plan must not inherit an old scenario's flight mode.
    modes={o['data']:0 for o in s['heroes'] if level_value(record('heroes',o['data']),0,'HasAltMode','FALSE')=='TRUE'}
    modes.update({o['hero_type_id']:o['mode'] for o in plan.get('hero_modes',[])})
    avatar['hero_modes']=[dict(id=ident,cnt=mode) for ident,mode in sorted(modes.items())]
    avatar['friendly_alliance_units'] = []
    available = {o['type_id']: o for o in profile['reinforcements']}
    from donation_levels import native_donation_level
    avatar['alliance_units'] = [{'id': o['type_id'], 'cnt': o['count'], 'lvl': native_donation_level(o['type_id'],available[o['type_id']]['level'])}
                                for o in plan['reinforcements']]
    native_caps = castle_options(choices(profile['townhall_level']), profile['castle_level'])['capacities']
    sync_castle(s, 'attacker', native_caps)
    owned = {o['type_id']: o['level'] for o in profile['equipment']}
    sync_equipment(s, {'equipment': {str(o['hero_type_id']): [
        {'data': ident, 'level': owned[ident]} for ident in o['item_type_ids']] for o in plan['equipment']}})
    from extended_scenario import validate_scenario
    return validate_scenario(s)
