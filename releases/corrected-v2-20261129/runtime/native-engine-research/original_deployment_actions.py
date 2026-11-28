"""Structural action bounds. Original commands decide battle legality/effects."""
from original_data_catalog import record
from reinforcement_selection import deployment_selection, is_siege


def validate_kind(action, scenario):
    kind, data = action.get('kind'), action.get('data')
    if isinstance(data, bool) or not isinstance(data, int):
        raise ValueError('Expected a pinned data ID')
    if kind=='recall':
        if action.get('source','army') not in ('army','donated') or type(action.get('group_index')) is not int or not 0<=action['group_index']<100:raise ValueError('Invalid recalled group')
        return
    owned = {x['data'] for key in ('army', 'spells', 'heroes') for x in scenario.get(key, [])}
    donations = scenario.get('attacker', {}).get('alliance_units', [])
    donated = {x['id'] for x in donations if x.get('cnt', 0) > 0}
    source = action.get('source', 'army')
    if kind=='troop' and is_siege(data):
        action['kind']='siege'
        return validate_kind(action,scenario)
    if kind == 'hero_mode':
        from original_data_catalog import level_value
        if data not in {x['data'] for x in scenario.get('heroes', [])} or level_value(record('heroes', data), 0, 'HasAltMode', 'FALSE') != 'TRUE':
            raise ValueError('该出战英雄不支持模式切换')
        if source!='army':raise ValueError('英雄模式不接受援赠来源')
        if type(action.get('mode')) is not int or action['mode'] not in (0, 1):
            raise ValueError('英雄模式必须为 0 或 1')
        return
    if kind == 'reinforcement':
        if data != 16000000 or not deployment_selection(scenario)['flag']:
            raise ValueError('未配置可由旗帜部署的援军兵')
    elif kind in ('siege', 'unload'):
        meta = record('characters', data)
        if meta['base'].get('ProductionBuilding') != 'Siege Workshop' or meta['base'].get('Deprecated') == 'TRUE' or meta['base'].get('DisableProduction') == 'TRUE':
            raise ValueError('Expected a production siege data ID')
        if kind == 'siege':
            if source not in ('army', 'donated') or data not in (donated if source == 'donated' else owned):
                raise ValueError('Siege not present in the specified inventory')
            slot = action.get('slot', 0)
            if isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < 1000:
                raise ValueError('Invalid donated siege slot')
        elif data not in owned | donated:
            raise ValueError('Siege not part of this battle')
    elif kind=='spell' and source=='donated':
        if data//1000000!=26 or data not in donated:raise ValueError('Donated spell not in castle inventory')
    else:
        if kind not in ('troop', 'spell', 'hero', 'ability') or data not in owned:
            raise ValueError('Command is not in the selected army')
        expected = 'hero' if data // 1000000 == 28 else 'spell' if data // 1000000 == 26 else 'troop'
        if kind != expected and not (expected == 'hero' and kind == 'ability'):
            raise ValueError('Command kind and data disagree')
        if source != 'army':
            raise ValueError('Use the native Clan Castle control for donated troops/spells')
