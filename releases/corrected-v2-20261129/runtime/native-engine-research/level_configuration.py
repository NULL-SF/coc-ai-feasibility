"""Preserve supplied battle levels; derive only native avatar bookkeeping.

The full configuration generator remains an explicit, separate preset operation.
Public composition levels are 1-based, native avatar/layout upgrade rows 0-based.
"""
from copy import deepcopy
from full_configuration import choices, building, equipment_options, mini_level, weapon_name
from original_data_catalog import catalog, record, level_value
from defense_configuration import context, max_level, donation_limits, spell_donation_limits
from input_validation import integer
from donation_levels import donation_level, native_donation_level

POLICY = 'input-levels-v1'


def input_policy(value):
    result = deepcopy(value)
    result['configuration_policy'] = POLICY
    result.pop('level_profile', None)
    return result


def castle_options(options, level):
    result = deepcopy(options)
    meta = record('buildings', 1000014)
    caps = result['capacities']
    for key, field in [('troops', 'HousingSpace'), ('donated_spells', 'HousingSpaceAlt'), ('siege', 'HousingSpaceSiege')]:
        caps[key] = int(level_value(meta, level-1, field, '0')) if level else 0
    permitted = []
    if level:
        for option in result['reinforcements']:
            rule = (spell_donation_limits() if option['data']//1000000==26 else donation_limits()).get(option['data'])
            if rule and rule['max_level0_by_castle'][level-1] >= rule['min_level0']:
                option['level'] = rule['max_level0_by_castle'][level-1]+1
                option['min_level'] = rule['min_level0']+1
                if (not option['siege'] or caps['siege']) and (option['data']//1000000!=26 or option['space']<=caps['donated_spells']):
                    permitted.append(option)
    result['reinforcements'] = permitted
    return result


def configuration_choices(s):
    from offense_options import permanent_choices
    th = context(s); attack_th = s.get('attacker', {}).get('town_hall_lvl', th-1)+1
    attack = permanent_choices(attack_th)
    attack_castle = s.get('attacker', {}).get('castle_lvl', max(0, building('Clan Castle', attack_th)[1]-1))+1
    if not building('Clan Castle', attack_th)[1]: attack_castle = 0
    attack = castle_options(attack, attack_castle)
    cc = next((o for o in s['layout']['buildings'] if o['data'] == 1000014), None)
    defense = castle_options(permanent_choices(th), max(0, cc['lvl']+1) if cc else 0)
    hall = next((o for o in s['layout']['buildings'] if o['data'] == 1000071), None)
    hall_level = max(0, hall['lvl']+1) if hall else 0
    slot_meta = next(m for m in catalog('globals').values() if m['name'] == 'TAVERN_LEVEL_TO_HERO_SLOT_COUNT')
    slot_count = max((int(r['AltNumberArray']) for r in slot_meta['rows']
                      if r.get('NumberArray') and int(r['NumberArray']) <= hall_level), default=0)
    heroes = []
    for h in defense['heroes']:
        h['level'] = min(h['level'], max_level(record('heroes', h['data']), hall_level, 'RequiredHeroTavernLevel'))
        if h['level']: heroes.append(h)
    attack.update(defending_heroes=heroes, defender_reinforcements=defense['reinforcements'],
                  defender_capacities=defense['capacities'], defender_hero_slots=slot_count,
                  guardians=defense['guardians'], attacker_townhall=attack_th, defender_townhall=th,
                  attacker_castle_level=attack_castle, attacker_castle_max=building('Clan Castle', attack_th)[1])
    for group in ('army', 'spells', 'heroes'):
        for option in attack[group]: option.setdefault('min_level', 1)
    for hero in attack['heroes']:
        hero['has_alt_mode'] = level_value(record('heroes', hero['data']), 0, 'HasAltMode', 'FALSE') == 'TRUE'
    from offense_options import super_rules
    for option in attack['army']:
        option['super_troop'] = option['data'] in super_rules()
    return attack


def sync_pets_and_modes(s, selection, options):
    from offense_options import validate_pet_avatar
    avatar = s['attacker']; selected = {h['data'] for h in s['heroes']}
    if 'pets' in selection:
        rows = inventory(selection['pets'], options['pets'], '宠物', hero=True)
        bindings = selection.get('pet_bindings', [])
        if not isinstance(bindings, list): raise ValueError('宠物绑定必须为数组')
        avatar['pet_upgrades'] = [dict(id=o['data'], cnt=o['level']-1) for o in rows]
        avatar['pets'] = [v for b in bindings for v in (b['hero'], b['pet'])]
    else:
        pairs = avatar.get('pets', [])
        avatar['pets'] = [v for h, p in zip(pairs[::2], pairs[1::2]) if h in selected for v in (h, p)]
    validate_pet_avatar(avatar, avatar['town_hall_lvl']+1, selected)
    modes = selection.get('hero_modes', avatar.get('hero_modes', []))
    if not isinstance(modes, list): raise ValueError('英雄模式必须为数组')
    seen = set(); result = []
    for row in modes:
        ident = integer(row['id'], 28000000, 28999999); mode = integer(row['cnt'], 0, 1)
        if ident in seen: raise ValueError('英雄模式不能重复')
        seen.add(ident)
        if ident not in selected: continue
        if mode and level_value(record('heroes', ident), 0, 'HasAltMode', 'FALSE') != 'TRUE':
            raise ValueError('该英雄不支持切换模式')
        result.append(dict(id=ident, cnt=mode))
    avatar['hero_modes'] = result


def inventory(rows, options, label, hero=False):
    if not isinstance(rows, list): raise ValueError(label+' 必须为数组')
    lookup = {o['data']: o for o in options}; seen = set(); result = []
    for row in rows:
        if not isinstance(row, dict): raise ValueError(label+' 条目必须为对象')
        ident = integer(row['data'], 0, 200000000)
        if ident in seen or ident not in lookup: raise ValueError(label+' 包含重复或当前本数未解锁的单位')
        seen.add(ident)
        level = integer(row['level'], lookup[ident].get('min_level', 1), lookup[ident]['level'])
        count = integer(row.get('count', 1), 1, 1 if hero else 1000)
        result.append({'data': ident, 'level': level, 'count': count})
    return result


def native_donations(rows, options, defender=False):
    if not isinstance(rows, list): raise ValueError('援军必须为数组')
    lookup = {o['data']: o for o in options}; seen = set(); result = []
    for row in rows:
        ident = integer(row['id'], 0, 200000000); count = integer(row['cnt'], 0, 1000)
        if not count: continue
        if ident not in lookup or ident in seen or defender and (lookup[ident]['siege'] or ident//1000000==26):
            raise ValueError('援军包含重复、未解锁或不支持的单位')
        seen.add(ident)
        raw_level=integer(row['lvl'],0,len(record('spells' if ident//1000000==26 else 'characters',ident)['rows'])-1)
        level = integer(donation_level(ident,raw_level), lookup[ident].get('min_level', 1), lookup[ident]['level'])
        lvl = native_donation_level(ident,level)
        result.append({'id': ident, 'cnt': count, 'lvl': lvl})
    return result


def sync_castle(s, side, caps):
    avatar = s.setdefault(side, {}); troops = siege = spells = 0
    for row in avatar.get('alliance_units', []):
        meta = record('spells' if row['id']//1000000==26 else 'characters', row['id']); space = int(level_value(meta, donation_level(row['id'],row['lvl'])-1, 'HousingSpace', '0'))*row['cnt']
        if row['id']//1000000==26:
            if side=='defender':raise ValueError('Defender cannot receive spells')
            spells+=space
        elif level_value(meta, 0, 'ProductionBuilding') == 'Siege Workshop': siege += space
        else: troops += space
    if troops > caps['troops'] or siege > caps['siege'] or spells > caps['donated_spells']: raise ValueError(side+' 援军超出实际城堡容量')
    avatar.update(castle_total=caps['troops'], castle_used=troops, alliance_unit_visit_capacity=caps['troops'],
                  castle_total_sp=caps['donated_spells'], castle_used_sp=spells,
                  alliance_unit_spell_visit_capacity=caps['donated_spells'],
                  castle_total_sm=caps['siege'], castle_used_sm=siege, alliance_unit_siege_visit_capacity=caps['siege'])


def sync_heroes(s, selection):
    attacker = s.setdefault('attacker', {}); defender = s.setdefault('defender', {})
    upgrades = {h['id']: h['cnt'] for h in attacker.get('hero_upgrade', [])}
    upgrades.update({h['data']: h['level']-1 for h in s['heroes']})
    attacker['hero_upgrade'] = [{'id': ident, 'cnt': lvl} for ident, lvl in upgrades.items()]
    attacker['home_village_hero_line_up'] = [h['data'] for h in s['heroes']]
    if 'defending_heroes' in selection:
        requested = selection['defending_heroes']; old = s['layout'].get('heroFlags', [])
        if not isinstance(requested, list) or len(requested) > len(old):
            raise ValueError('驻守英雄数量不能超过已有旗帜；新增旗帜请使用布阵')
        flags = []; levels = {h['id']: h['cnt'] for h in defender.get('hero_upgrade', [])}
        for index, item in enumerate(requested):
            ident = integer(item['data'], 28000000, 28999999)
            lvl = integer(item['level'], 1, len(record('heroes', ident)['rows']))-1
            flag = deepcopy(old[index]); flag['m_defendingHero_0'] = ident
            for key in list(flag):
                if key.startswith('m_defendingHeroDraft_'): flag.pop(key)
            flags.append(flag); levels[ident] = lvl
        s['layout']['heroFlags'] = flags
        defender['hero_upgrade'] = [{'id': ident, 'cnt': lvl} for ident, lvl in levels.items()]
    defender['home_village_hero_line_up'] = [o['m_defendingHero_0'] for o in s['layout'].get('heroFlags', [])
                                           if 'm_defendingHero_0' in o]
    for side in ('attacker', 'defender'):
        avatar = s[side]; states = {h['id']: h['cnt'] for h in avatar.get('hero_states', [])}
        for ident in avatar['home_village_hero_line_up']: states.setdefault(ident, 3)
        avatar['hero_states'] = [{'id': ident, 'cnt': state} for ident, state in states.items()]
    # Explicit native Hero Hall rows must agree with the avatar's hero levels.
    hall = next((o for o in s['layout']['buildings'] if o['data'] == 1000071), None)
    if hall:
        levels = {h['id']: h['cnt'] for h in defender.get('hero_upgrade', [])}
        for i in range(hall.get('numHeroes', 0)):
            ident = hall.get(f'hero{i}', {}).get('hero_global_id')
            if ident in levels: hall[f'heroLevel{i}'] = {'hero_level': levels[ident]}


def sync_equipment(s, selection):
    avatar = s['attacker']; th = avatar['town_hall_lvl']+1
    current_levels = dict(zip(avatar.get('character_item_upgrades', [])[::2], avatar.get('character_item_upgrades', [])[1::2]))
    equipped = avatar.get('character_item_equipped_characters', []); slots = avatar.get('character_item_equipped_slots', [])
    order = dict(zip(slots[::2], slots[1::2])); previous = {}
    for ident, hero in zip(equipped[::2], equipped[1::2]): previous.setdefault(hero, []).append(ident)
    chosen = selection.get('equipment', {}); actual = []
    for hero in s['heroes']:
        options = equipment_options(th, dict(hero,name=record('heroes',hero['data'])['name'])); permitted = {o['data']: o for o in options}
        ids = sorted(previous.get(hero['data'], []), key=lambda ident: order.get(ident, 0))
        rows = chosen.get(str(hero['data']))
        if rows is None:
            rows = [{'data': ident, 'level': current_levels.get(ident, 0)+1} for ident in ids]
        if not rows and str(hero['data']) not in chosen:
            defaults = level_value(record('heroes', hero['data']), 0, 'DefaultItems').split(';')
            rows = [{'data': o['data'], 'level': 1} for o in options if o['name'] in defaults]
        if len(rows) > 2 or len({o['data'] for o in rows}) != len(rows):
            raise ValueError('每位进攻英雄最多两件不同的兼容装备')
        for slot, row in enumerate(rows):
            ident = row['data']
            if ident not in permitted: raise ValueError('装备与英雄不兼容或尚未解锁')
            level = integer(row['level'], 1, permitted[ident]['level'])
            actual.append((ident, hero['data'], slot, level-1))
    avatar['character_items_claimed'] = [e[0] for e in actual]
    avatar['character_item_upgrades'] = [v for e in actual for v in (e[0], e[3])]
    avatar['character_item_equipped_characters'] = [v for e in actual for v in (e[0], e[1])]
    avatar['character_item_equipped_slots'] = [v for e in actual for v in (e[0], e[2])]


def prepare(value, th=None, selection=None, attacker_th=None):
    selection = {} if selection is None else selection
    allowed = {'army','spells','heroes','defending_heroes','attacker_reinforcements',
               'defender_reinforcements','equipment','guardian','guardian_level','attacker_castle_level',
               'pets','pet_bindings','hero_modes'}
    if not isinstance(selection, dict) or set(selection)-allowed: raise ValueError('不支持的实际等级配队字段')
    s = input_policy(value); previous_th = context(s)
    th = previous_th if th is None else integer(th, 1, 18)
    if th != previous_th:
        from layout_library import default_layout
        s = default_layout(s, th)
    s.setdefault('attacker', {}).setdefault('town_hall_lvl', previous_th-1)
    if attacker_th is not None: s['attacker']['town_hall_lvl'] = integer(attacker_th, 1, 18)-1
    s.setdefault('defender', {})['town_hall_lvl'] = th-1
    if 'attacker_castle_level' in selection:
        level = integer(selection['attacker_castle_level'], 0, building('Clan Castle', s['attacker']['town_hall_lvl']+1)[1])
        s['attacker']['castle_lvl'] = max(0, level-1)
    opts = configuration_choices(s)
    for group in ('army', 'spells', 'heroes'):
        s[group] = inventory(selection.get(group, s.get(group, [])), opts[group], group, group == 'heroes')
    if not s['army']: raise ValueError('至少选择一个进攻部队')
    for side, key, options, caps in [('attacker','attacker_reinforcements',opts['reinforcements'],opts['capacities']),
                                    ('defender','defender_reinforcements',opts['defender_reinforcements'],opts['defender_capacities'])]:
        avatar = s.setdefault(side, {})
        avatar['alliance_units'] = native_donations(selection.get(key, avatar.get('alliance_units', [])), options, side == 'defender')
        sync_castle(s, side, caps)
    from reinforcement_selection import deployment_selection
    deployment_selection(s)
    cc = next((o for o in s['layout']['buildings'] if o['data'] == 1000014), None)
    s['defender']['castle_lvl'] = max(0, cc['lvl']) if cc else 0
    sync_heroes(s, selection); sync_equipment(s, selection)
    sync_pets_and_modes(s, selection, opts)
    if 'guardian' in selection:
        ident = integer(selection['guardian'],107000000,107999999)
        option = next((o for o in opts['guardians'] if o['data'] == ident), None)
        if option is None: raise ValueError('当前本数未解锁该守护者')
        hall = next(o for o in s['layout']['buildings'] if o['data'] == 1000001)
        hall['m_currentGuardians_0'] = ident
        manager = s['layout'].setdefault('guardian_manager', {'m_version':1,'m_pGuardians':[]})
        row = next((o for o in manager['m_pGuardians'] if o['m_pGuardian'] == ident), None)
        if row is None:
            row = {'m_pGuardian':ident,'m_pGuardianUpgradeLevel':0,'m_version':1};manager['m_pGuardians'].append(row)
        if 'guardian_level' in selection:
            row['m_pGuardianUpgradeLevel'] = integer(selection['guardian_level'],1,option['level'])-1
    s['actions'] = []
    from extended_scenario import validate_scenario
    return validate_scenario(s)


def violations(s):
    """Upper bounds and consistency only: lower levels and incomplete stock are valid."""
    issues = []
    def add(message): issues.append({'path':'input_levels','message':message})
    try:
        opts = configuration_choices(s)
        for group in ('army','spells','heroes'):
            inventory(s[group], opts[group], group, group == 'heroes')
        lookup = {o['data']: o for o in opts['army']}
        army = sum(o['count']*int(level_value(record('characters',o['data']),o['level']-1,'HousingSpace','0'))
                   for o in s['army'] if not lookup[o['data']]['siege'])
        siege = sum(o['count'] for o in s['army'] if lookup[o['data']]['siege'])
        spells = sum(o['count']*int(level_value(record('spells',o['data']),o['level']-1,'HousingSpace','0')) for o in s['spells'])
        if army > opts['capacities']['army'] or siege > opts['capacities']['own_siege'] or spells > opts['capacities']['spells']:
            add('进攻部队、法术或器械超过当前本数容量')
        if len(s['heroes']) > opts['hero_slots']: add('进攻英雄数量超过槽位上限')
        from offense_options import super_rules
        if sum(o['data'] in super_rules() for o in s['army']) > opts['super_troop_limit']:
            add('进攻超级部队种类超过同时启用上限')
        for side, options in [('attacker',opts['reinforcements']),('defender',opts['defender_reinforcements'])]:
            avatar = s.get(side, {}); native_donations(avatar.get('alliance_units', []),options,side == 'defender')
            if side == 'attacker':
                limit = building('Clan Castle', opts['attacker_townhall'])[1]
                if limit and avatar.get('castle_lvl',0) >= limit: add('进攻城堡等级超过本数上限')
                upgrade = {o['id']:o['cnt'] for o in avatar.get('hero_upgrade',[])}
                for hero in s['heroes']:
                    if hero['data'] in upgrade and upgrade[hero['data']] != hero['level']-1:
                        add('进攻英雄库存等级与头像等级冲突')
                for group, field in [('army','unit_upgrades'),('spells','spell_upgrades')]:
                    overrides = {o['id']:o['cnt'] for o in avatar.get(field,[])}
                    for item in s[group]:
                        if item['data'] in overrides and overrides[item['data']] != item['level']-1: add('进攻单位存在互相冲突的等级输入')
                copy = deepcopy(s)
                sync_equipment(copy,{})
                for key in ('character_item_upgrades','character_item_equipped_characters','character_item_equipped_slots'):
                    pairs = avatar.get(key, [])
                    if len(pairs[::2]) != len(set(pairs[::2])): add('装备记录包含重复 ID')
                # sync_equipment validates the actual levels; its defaults are
                # only used by the authoring operation, never a battle reset.
        assigned = [o.get('m_defendingHero_0') for o in s['layout'].get('heroFlags',[])]
        if not s.get('layout_source') and len(assigned) > opts['defender_hero_slots']: add('驻守英雄超过实际英雄殿堂槽位')
        for obj in s['layout']['buildings']:
            meta = record('buildings',obj['data']); lvl = obj['lvl']
            if not s.get('layout_source') and 'ammo' in obj and not 0 <= obj['ammo'] <= int(level_value(meta,max(0,lvl),'AmmoCount','0')): add('弹药超过该等级容量')
            if not s.get('layout_source') and 'minilvl' in obj and obj['minilvl'] > mini_level(meta,lvl,context(s)): add('超级等级与建筑等级不兼容')
            if 'wp_lvl' in obj:
                name = weapon_name(meta,lvl)
                weapon = next((m for m in catalog('weapons').values() if m['name']==name),None)
                if not s.get('layout_source'):
                    if weapon is None and obj['wp_lvl'] != 0: add('没有独立武器的建筑不能设置武器升级')
                    elif weapon is not None and not 0 <= obj['wp_lvl'] < len(weapon['rows']): add('建筑武器等级无效')
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        add(str(exc))
    return issues
