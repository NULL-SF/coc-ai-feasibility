"""Small curriculum tensorizer using approved public target fields.

All visible buildings contribute to category pooling; no entity truncation.
Native IDs associate public buildings with current HP but never become features.
Dynamic troops, hidden traps/garrisons and hidden buildings are not inputs.
"""
import math
from .rewards import score
from native_coordinates import MAP_TILES

FEATURE_SIZE = 64
TROOP_TYPES = (4000000, 4000001)
SITES = ((1., 24.), (47., 24.), (24., 1.), (24., 47.))
ACTION_COUNT = 1+len(TROOP_TYPES)*len(SITES)


def features(context, scenario=None, frame=None, *, previous_ticks=0):
    profile = context['attack_options']
    budget = max(1, profile['capacities']['army_housing'])
    options = {o['type_id']: o for o in profile['army']}
    initial = {o['data']: o['count'] for o in (scenario or {}).get('army', [])}
    current = {o['data']: o['count'] for o in (frame or {}).get('inventory', [])}
    targets = context['target']['visible_buildings']
    used = sum(initial.get(t, 0)*options[t]['housing'] for t in TROOP_TYPES if t in options)
    result = [profile['townhall_level']/18, context['target']['townhall_level']/18,
              budget/400, (frame or {}).get('step', 0)*.016/180, score(frame) if frame else 0,
              float((frame or {}).get('ended', False)), used/budget,
              sum(current.get(t, 0) for t in TROOP_TYPES)/budget, len(targets)/500,
              profile['capacities']['hero_slots']/4, profile['capacities']['spell_housing']/11,
              previous_ticks/240]
    for ident in TROOP_TYPES:
        option = options.get(ident)
        count = option.get('available_count') if option else 0
        result.extend([option['level']/15 if option else 0, initial.get(ident, 0)/budget,
                       current.get(ident, 0)/budget, count/budget if count is not None else 1,
                       option['housing']/50 if option else 0, float(option is not None)])
    runtime = {(o['id'], o['data']): o for o in (frame or {}).get('entities', [])}
    offset = 0 if (scenario or {}).get('layout', {}).get('exp_ver') == 2 else 3
    association = {(o['data'], o['x']+offset, o['y']+offset): runtime.get((o['id'], o['data']))
                   for o in (scenario or {}).get('layout', {}).get('buildings', [])}
    groups = [[] for _ in range(5)]
    for obj in targets:
        ident = obj['type_id']
        group = 0 if ident == 1000001 else 1 if ident == 1000008 else 2 if ident == 1000010 else 3 if ident in (1000009,1000011,1000012,1000013,1000015) else 4
        x, y = obj['position_tiles']
        entity = association.get((ident, x, y))
        hp = entity.get('hp_raw') if entity else None
        maximum = entity.get('max_hp_raw') if entity else None
        known = hp is not None and maximum is not None and maximum > 0
        # Missing HP is unknown, not a fabricated death observation.
        ratio = hp/maximum if known else 0
        groups[group].append([obj['level']/20, x/MAP_TILES, y/MAP_TILES, ratio,
                              float(known and hp > 0), float(known),
                              min(x, y, MAP_TILES-x, MAP_TILES-y)/MAP_TILES])
    for group in groups:
        result.append(len(group)/100)
        result.extend([sum(row[i] for row in group)/len(group) if group else 0 for i in range(7)])
    if len(result) != FEATURE_SIZE or not all(math.isfinite(v) for v in result):
        raise ValueError('Invalid curriculum features')
    return result


def action_mask(frame):
    inventory = {o['data']: o['count'] for o in frame['inventory']}
    mask = [True]+[inventory.get(ident, 0)>0 for ident in TROOP_TYPES for _ in SITES]
    return mask


def command(action):
    if action == 0:
        return None
    if not isinstance(action, int) or not 0 < action < ACTION_COUNT:
        raise ValueError('Invalid curriculum action')
    unit, site = divmod(action-1, len(SITES))
    x, y = SITES[site]
    return {'kind': 'troop', 'data': TROOP_TYPES[unit], 'x': x, 'y': y}
