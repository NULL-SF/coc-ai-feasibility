"""Official deployment alternatives: the first successful deployment locks them."""
from original_data_catalog import record


def is_siege(data):
    return isinstance(data, int) and data // 1000000 == 4 and record('characters', data)['base'].get('ProductionBuilding') == 'Siege Workshop'


def deployment_selection(scenario):
    machines = [(x['data'], x['count']) for x in scenario.get('army', []) if is_siege(x['data'])]
    donations = scenario.get('attacker', {}).get('alliance_units', [])
    machines += [(x['id'], x['cnt']) for x in donations if x.get('cnt', 0) > 0 and is_siege(x['id'])]
    if sum(n for _, n in machines) > 1:
        raise ValueError('自有与援军攻城器械合计最多选择一台')
    troops = any(x.get('cnt', 0) > 0 and x['id'] // 1000000 == 4 and not is_siege(x['id']) for x in donations)
    return {'siege_id': next((i for i, n in machines if n > 0), None), 'flag': troops}


def deployment_lock(history):
    for c in history:
        if c.get('result') != 0:
            continue
        if c.get('kind') == 'reinforcement' or c.get('command_type') == 7853:
            return 'flag'
        if c.get('kind') in ('siege', 'troop') and is_siege(c.get('data')):
            return 'siege'
    return None


def validate_sequence(actions, scenario, history=()):
    """Check before submission, including conflicts within a queued batch.

    Failed historical commands never lock. A batch cannot speculate on a prior
    command failing; retry an alternative after reading its actual result.
    """
    locked = deployment_lock(history)
    deployed = {c.get('data') for c in history if c.get('result') == 0 and c.get('kind') == 'hero'}
    for a in sorted(actions, key=lambda x: x.get('offset', x.get('step', 0))):
        kind = a.get('kind')
        siege = kind in ('siege', 'troop') and is_siege(a.get('data'))
        if kind == 'reinforcement' or siege:
            if locked:
                raise ValueError('援军旗帜与攻城器械共享一次部署机会，不能重复或混合部署')
            locked = 'siege' if siege else 'flag'
        if kind == 'hero_mode' and a['data'] in deployed:
            raise ValueError('英雄已部署，不能再切换模式')
        if kind == 'hero':
            deployed.add(a['data'])
