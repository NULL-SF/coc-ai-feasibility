"""Player-visible pre-battle input; defender inventory stays in the environment."""
from ._legacy import NATIVE
from original_data_catalog import record, level_value
from input_validation import integer
from .profiles import attack_options_from_scenario, validate_attack_options, object_fields, rows

SCHEMA = 'coc-draft-context-v1'


def _visible_object(obj, table, offset):
    meta = record(table, obj['data'])
    level0 = obj.get('lvl', 0)
    result = {'type_id': obj['data'], 'level': level0+1,
              'under_construction': level0 == -1,
              'position_tiles': [obj['x']+offset, obj['y']+offset],
              'footprint_tiles': [int(level_value(meta, max(0, level0), key, '1'))
                                  for key in ('Width', 'Height')]}
    # Modes observable on the building model, not ammo, internal timers, hero
    # hall inventories, native IDs or arbitrary original serializer fields.
    for key in ('attack_mode', 'air_mode', 'aim_angle', 'minilvl'):
        if key in obj:
            result['mini_level' if key == 'minilvl' else key] = obj[key]+1 if key == 'minilvl' else obj[key]
    if 'wp_lvl' in obj:
        result['weapon_level']=obj['wp_lvl']+1
    if 'minilvl' not in obj and 'm_currentMiniLevel' in obj:
        result['mini_level']=obj['m_currentMiniLevel']+1
    for key in ('gear','attack_mode_war'):
        if key in obj:result[key]=obj[key]
    return result


def _sort_objects(objects):
    # Native IDs and source ordering can change when hidden objects are added.
    # Neither is a useful public identity or a feature for the policy.
    return sorted(objects, key=lambda o: (o['type_id'], *o['position_tiles'], o.get('level') or 0))


def build_draft_context(scenario, attack_options=None, *, scouting=None):
    """Build a fresh whitelisted context without changing the scenario.

    scouting is explicit task knowledge, not read from defender.alliance_units.
    It may describe an empty garrison, distinct from unknown garrison contents.
    """
    profile = (attack_options_from_scenario(scenario) if attack_options is None else
               validate_attack_options(attack_options))
    layout = scenario['layout']
    offset = 0 if layout.get('exp_ver') == 2 else 3
    buildings = []
    castle_caps = {'troop_housing': 0, 'spell_housing': 0, 'siege_housing': 0}
    for obj in layout['buildings']:
        meta = record('buildings', obj['data'])
        if level_value(meta, max(0, obj.get('lvl', 0)), 'Hidden', 'FALSE') == 'TRUE':
            continue
        visible=_visible_object(obj, 'buildings', offset)
        if level_value(meta,max(0,obj.get('lvl',0)),'HousesGuardians','FALSE')=='TRUE':
            presets=obj.get('current_guardians',[])
            guardian=obj.get('m_currentGuardians_0',presets[0] if presets else None)
            if guardian is not None:
                record('guardians',guardian)
                owned=layout.get('guardian_manager',{}).get('m_pGuardians',[])
                upgrade=next((g.get('m_pGuardianUpgradeLevel') for g in owned if g.get('m_pGuardian')==guardian),None)
                visible['guardian']=dict(type_id=guardian,level=upgrade+1 if upgrade is not None else None)
        buildings.append(visible)
        if obj['data'] == 1000014 and obj.get('lvl', 0) >= 0:
            for key, field in (('troop_housing', 'HousingSpace'), ('spell_housing', 'HousingSpaceAlt'),
                               ('siege_housing', 'HousingSpaceSiege')):
                castle_caps[key] += int(level_value(meta, obj.get('lvl', 0), field, '0'))
    hall = next((o for o in layout['buildings'] if o['data'] == 1000001), None)
    if hall is None:
        raise ValueError('Target needs a Town Hall')
    upgrades = {o['id']: o['cnt']+1 for o in scenario.get('defender', {}).get('hero_upgrade', [])}
    heroes = []
    for flag in layout.get('heroFlags', []):
        ident = flag.get('m_defendingHero_0')
        if ident is not None:
            record('heroes', ident)
            heroes.append({'type_id': ident, 'level': upgrades.get(ident),
                           'position_tiles': [flag['x']+offset, flag['y']+offset]})
    reinforcement = {'knowledge': 'unknown', 'units': None, 'potential_capacity': castle_caps}
    if scouting is not None:
        object_fields(scouting, ('reinforcements',), 'scouting')
        if 'reinforcements' in scouting:
            units = []
            seen = set()
            for row in rows(scouting['reinforcements'], 'scouted reinforcements'):
                object_fields(row, ('type_id', 'level', 'count'), 'scouted reinforcement')
                ident = integer(row['type_id'], 0, 200000000)
                table = 'characters' if ident//1000000 == 4 else 'spells' if ident//1000000 == 26 else None
                if table is None or ident in seen:
                    raise ValueError('Invalid or duplicate scouted reinforcement type')
                seen.add(ident)
                meta = record(table, ident)
                level = row.get('level')
                count = row.get('count')
                units.append({'type_id': ident,
                              'level': integer(level, 1, len(meta['rows'])) if level is not None else None,
                              'count': integer(count, 0, 1000) if count is not None else None})
            reinforcement.update(knowledge='scouted', units=sorted(units, key=lambda o: o['type_id']))
    return {'schema_version': SCHEMA, 'engine_version': '18.647.5', 'visibility': 'player-observable',
            'phase': 'draft', 'battle_mode': scenario.get('battle_mode', 'direct'),
            'attack_options': profile,
            'target': {'townhall_level': hall.get('lvl', 0)+1, 'coordinate_version': 2,
                       'visible_buildings': _sort_objects(buildings),
                       'visible_defending_heroes': _sort_objects(heroes),
                       'visible_obstacles': _sort_objects([_visible_object(o, 'obstacles', offset)
                                                          for o in layout.get('obstacles', [])]),
                       'reinforcements': reinforcement},
            'availability': {'enemy_reinforcement_contents': reinforcement['knowledge'] == 'scouted',
                             'runtime_player_visibility': False}}
