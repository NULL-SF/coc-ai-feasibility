"""Pinned whole native command factory/load pairs, recovered from vtables."""
from native_coordinates import world_to_raw

COMMANDS = {
    'troop': (7885, 0xe124b0),
    'spell': (7739, 0xdfc7e0),
    'hero': (7641, 0xe13080),
    'ability': (7060, 0xe2b710),
    'siege': (7885, 0xe124b0),
    'reinforcement': (7853, 0xe117a0),
    'unload': (7183, 0xe2bb90),
    'hero_mode': (7398, 0xe20f40),
    'recall': (7654, 0xe13fc0),
}


def queue(env, action):
    r = env.runtime
    kind, loader = COMMANDS[action['kind']]
    if action['kind'] in ('siege', 'reinforcement'):
        choice = r.alloc(24)
        selected = 1 if action['kind']=='reinforcement' else 0 if action.get('source')=='donated' else action['data']
        r.call(0xe1f3a0, choice, selected, action.get('slot', 0))
        result = r.call(0xe1f3d0, choice, env.level) & 0xffffffff
        r.call(0xe1f390, choice)
        if result:raise ValueError('Original castle transport selection rejected: '+str(result))
    slot = r.alloc(8)
    if action['kind'] == 'ability':
        command = r.alloc(0x18)
        r.call(0xe2b320, command, 0)
        r.write64(slot, command)
    else:
        r.call(0xe02c60, slot, kind)
    command = r.read64(slot)
    if not command:
        raise RuntimeError(f'Original command factory returned null for {kind}')
    clock = env.integer(env.level + 0x60)
    value = ({'t': clock} if action['kind'] == 'unload' else {'base': {'t': clock}})
    if action['kind'] not in ('recall',):value['d'] = action['data']
    if action['kind']=='recall':value.update(a=action.get('source')=='donated',i=action['group_index'])
    if action['kind'] not in ('ability', 'unload', 'hero_mode'):
        value.update(x=world_to_raw(action['x']), y=world_to_raw(action['y']))
    if action['kind']=='spell' and action.get('source')=='donated':
        donated=next(o for o in env.scenario['attacker']['alliance_units'] if o['id']==action['data'])
        value['dl']=donated['lvl']
    if action['kind'] == 'troop':
        value.update(a=False, s=0)
    if action['kind'] == 'siege':
        source = action.get('source', 'army')
        if source not in ('army', 'donated'):
            raise ValueError('Siege source must be army or donated')
        slot_index = action.get('slot', 0)
        if isinstance(slot_index, bool) or not isinstance(slot_index, int) or not 0 <= slot_index < 1000:
            raise ValueError('Invalid donated siege slot')
        value.update(a=source == 'donated', s=slot_index)
    if action['kind']=='hero_mode':value={'base':{'t':clock},'h':action['data'],'m':action['mode']}
    r.call(loader, command, r.parse_json(value))
    env.queued.append(dict(action, pointer=command, command_type=kind))
    r.call(0xe06550, r.read64(env.mode + 24), slot)
