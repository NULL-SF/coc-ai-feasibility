"""Permanent attack content from the pinned native catalog and unlock tables."""
from functools import lru_cache
from copy import deepcopy
from original_data_catalog import catalog, record, level_value
from full_configuration import choices, building, normal
from defense_configuration import donation_limits


@lru_cache(None)
def global_number(name):
    meta = next(m for m in catalog('globals').values() if m['name'] == name)
    return int(level_value(meta, 0, 'NumberValue'))


@lru_cache(None)
def super_rules():
    characters = {m['name']: m for m in catalog('characters').values()}
    result = {}
    for licence in catalog('super_licences').values():
        row = licence['base']
        if level_value(licence, 0, 'EnabledByCalendar', 'FALSE') == 'TRUE':
            continue
        replacement = characters[row['Replacement']]
        if level_value(replacement, 0, 'Deprecated', 'FALSE') == 'TRUE':
            continue
        result[replacement['id']] = dict(original=characters[row['Original']]['id'],
            minimum_level=int(row['MinOriginalLevel']), licence=licence['id'])
    return result


def pet_options(th):
    house = building('Pet House', th)[1]
    result = []
    for meta in catalog('pets').values():
        if not normal(meta) or level_value(meta, 0, 'IsSecondaryTroop', 'FALSE') == 'TRUE':
            continue
        level = max((i + 1 for i in range(len(meta['rows']))
                     if int(level_value(meta, i, 'LaboratoryLevel', '1')) <= house), default=0)
        if level:
            result.append(dict(data=meta['id'], name=meta['name'], level=level))
    return result


@lru_cache(maxsize=18)
def _permanent_choices(th):
    result = choices(th)
    result['excluded'] = [label for label in result['excluded'] if label != '超级部队许可']
    result['pets'] = pet_options(th)
    result['super_troop_limit'] = global_number('MAX_ACTIVE_SUPER_LICENCES')
    ordinary = {o['data']: o for o in result['army']}
    # The native global stores a zero-based town-hall level.
    if th - 1 >= global_number('MIN_TH_LEVEL_FOR_SUPER_LICENCES'):
        for ident, rule in super_rules().items():
            original = ordinary.get(rule['original'])
            if not original or original['level'] < rule['minimum_level']:
                continue
            meta = record('characters', ident)
            levels = [i + 1 for i in range(len(meta['rows']))
                      if int(level_value(meta, i, 'VisualLevel', '0')) <= original['level']]
            if levels:
                level = max(levels)
                result['army'].append(dict(data=ident, name=meta['name'], level=level,
                    space=int(level_value(meta, level - 1, 'HousingSpace')), siege=False))
    castle = building('Clan Castle', th)[1]
    existing = {o['data'] for o in result['reinforcements']}
    for ident in super_rules():
        rule = donation_limits().get(ident)
        if not castle or ident in existing or not rule or not rule['can_donate']:
            continue
        level0 = rule['max_level0_by_castle'][castle - 1]
        if level0 < rule['min_level0']:
            continue
        meta = record('characters', ident)
        result['reinforcements'].append(dict(data=ident, name=meta['name'], level=level0 + 1,
            space=int(level_value(meta, level0, 'HousingSpace')), siege=False))
    return result


def permanent_choices(th):
    return deepcopy(_permanent_choices(th))


def validate_pet_avatar(avatar, th, selected_heroes=None):
    """Native pets are hero/pet ID pairs; upgrades are zero-based commodity rows."""
    from input_validation import integer
    options = {o['data']: o for o in pet_options(th)}
    upgrades = avatar.get('pet_upgrades', [])
    if not isinstance(upgrades, list):
        raise ValueError('pet_upgrades must be an array')
    owned = {}
    for row in upgrades:
        if not isinstance(row, dict) or set(row) != {'id', 'cnt'}:
            raise ValueError('Pet upgrades require id/cnt rows')
        ident = integer(row['id'], 73000000, 73999999)
        if ident not in options or ident in owned:
            raise ValueError('Duplicate or unavailable pet')
        owned[ident] = integer(row['cnt'], 0, options[ident]['level'] - 1)
    pairs = avatar.get('pets', [])
    if not isinstance(pairs, list) or len(pairs) % 2:
        raise ValueError('pets requires hero/pet ID pairs')
    pets, heroes = set(), set()
    available_heroes = {o['data'] for o in choices(th)['heroes']}
    for hero, pet in zip(pairs[::2], pairs[1::2]):
        integer(pet, 73000000, 73999999); integer(hero, 28000000, 28999999)
        if pet not in owned or pet in pets or hero in heroes or hero not in available_heroes:
            raise ValueError('Pet binding requires a unique owned pet and unlocked hero')
        if selected_heroes is not None and hero not in selected_heroes:
            raise ValueError('Pet binding requires a selected hero')
        pets.add(pet); heroes.add(hero)
