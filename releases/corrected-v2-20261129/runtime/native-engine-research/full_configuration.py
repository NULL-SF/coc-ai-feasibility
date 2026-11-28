"""All pinned town-hall full-stock authoring policy, using pinned data, not combat algorithms.

Calendar/super-license content is excluded from own armies. Explicitly supported
donated Super Archers and Super Wizards follow original donation limits. Merge ingredients are consumed
from the pinned stock and mini levels use the original minilvl field. Native editor still owns moving, selecting and saving objects.
"""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from original_data_catalog import catalog, record, level_value
from defense_configuration import context, max_level, townhall_limits, donation_limits, spell_donation_limits
from input_validation import integer

POLICY = 'full-attack-defense-v1'
SUPPORTED_SUPER_DONATIONS = frozenset((4000027, 4000083))
SUPPORTED = list(range(1, len(catalog('townhall_levels'))+1))
MAX_TOWNHALL = SUPPORTED[-1]


def building(name, th):
    meta = next(m for m in catalog('buildings').values() if m['name'] == name)
    return meta, max_level(meta, th)


def normal(meta):
    return (level_value(meta, 0, 'VillageType', '0') == '0' and
            all(level_value(meta, 0, k, 'FALSE') != 'TRUE' for k in
                ('Deprecated', 'EnabledByCalendar', 'EnabledBySuperLicence', 'SeasonalDefense')))


def stock(th):
    integer(th, 1, MAX_TOWNHALL)
    limits = townhall_limits(th)
    result = {}
    for group in ('buildings', 'traps'):
        result[group] = {m['id']: (1 if m['id'] == 1000001 else int(limits.get(m['name'], '0')))
                         for m in catalog(group).values()
                         if normal(m) and (m['id'] == 1000001 or
                            int(limits.get(m['name'], '0')) > 0) and
                         (m['id'] == 1000001 or max_level(m, th))}
    # BOB's main-village table says TH1; obtaining him also requires access to
    # the second village. The ship's pinned unlock gate must not be ignored.
    ship = next(m for m in catalog('village_objects').values() if m['name']=='Shipyard')
    if th < int(level_value(ship,0,'TownHallLevel')):
        result['buildings'].pop(1000064,None)
    # Town-hall limits count pre-merge buildings. Consume each merge's
    # ingredients exactly once; upgrading a merged building consumes none.
    by_name={m['name']:m for m in catalog('buildings').values()}
    consumed=Counter()
    for ident,count in list(result['buildings'].items()):
        meta=record('buildings',ident)
        level0=th-1 if ident==1000001 else max_level(meta,th)-1
        requirements=level_value(meta,level0,'MergeRequirement')
        for requirement in requirements.split(';'):
            if not requirement.strip():continue
            name,required_level,gear=requirement.split(':')
            ingredient=by_name[name]
            if max_level(ingredient,th)<int(required_level):raise ValueError('合并原料等级尚未解锁')
            consumed[ingredient['id']]+=count
    for ident,count in consumed.items():
        remaining=result['buildings'].get(ident,0)-count
        if remaining<0:raise ValueError('原版合并原料存量不足')
        if remaining:result['buildings'][ident]=remaining
        else:result['buildings'].pop(ident,None)
    return result


def mini_level(meta,level0,th):
    # Original building loader f02560, f02ff9..f03025 removes minilvl
    # unless the building reached the final row of its complete data table.
    if level0 != len(meta['rows'])-1:return -1
    name=level_value(meta,level0,'MiniLevels')
    if not name:return -1
    mini=next(m for m in catalog('mini_levels').values() if m['name']==name)
    return max_level(mini,th,'RequiredTownHallLevel')-1


def guardian_options(th):
    hall=record('buildings',1000001)
    if level_value(hall,th-1,'HousesGuardians','FALSE')!='TRUE':return []
    return [{'data':m['id'],'name':m['name'],'level':len(m['rows'])} for m in catalog('guardians').values() if normal(m)]


def weapon_name(meta,level0):
    # Guardian housing replaces the conventional weapon component at TH18.
    if level_value(meta,level0,'HousesGuardians','FALSE')=='TRUE':return ''
    return level_value(meta,level0,'Weapon')


def hero_options(th):
    hall = building('Hero Hall', th)[1]
    result = []
    for m in catalog('heroes').values():
        level = min(max_level(m, th, 'RequiredTownHallLevel'),
                    max_level(m, hall, 'RequiredHeroTavernLevel'))
        if normal(m) and level:
            result.append({'data': m['id'], 'name': m['name'], 'level': level})
    return result


def slots(th):
    hall = building('Hero Hall', th)[1]
    m = next(m for m in catalog('globals').values() if m['name'] == 'TAVERN_LEVEL_TO_HERO_SLOT_COUNT')
    return max((int(r['AltNumberArray']) for r in m['rows']
                if r.get('NumberArray') and int(r['NumberArray']) <= hall), default=0)


def equipment_options(th, hero):
    smith = building('Blacksmith', th)[1]
    result = []
    for m in catalog('character_items').values():
        if not normal(m) or hero['name'] not in [s.strip() for s in level_value(m, 0, 'AllowedCharacters').split(';')]:
            continue
        level = max((i+1 for i in range(len(m['rows']))
                     if int(level_value(m, i, 'RequiredBlacksmithLevel', '0')) <= smith and
                     int(level_value(m, i, 'RequiredCharacterLevel', '0')) <= hero['level']), default=0)
        # Before TH8, unlocked heroes use their original default items; those
        # cannot be upgraded without a Blacksmith.
        if not smith:
            defaults = [s.strip() for s in level_value(record('heroes', hero['data']), 0, 'DefaultItems').split(';')]
            level = 1 if m['name'] in defaults else 0
        if level: result.append({'data': m['id'], 'name': m['name'], 'level': level})
    return result


def _uncached_choices(th):
    integer(th, 1, MAX_TOWNHALL)
    lab = building('Laboratory', th)[1]
    groups = {'army': [], 'spells': []}
    for group, table, field in [('army', 'characters', 'BarrackLevel'), ('spells', 'spells', 'SpellForgeLevel')]:
        for m in catalog(table).values():
            if not normal(m): continue
            if any(level_value(m, 0, k, 'FALSE') == 'TRUE' for k in ('DisableProduction', 'IsSecondaryTroop')): continue
            production = level_value(m, 0, 'ProductionBuilding')
            if production not in ('Barracks', 'Dark Barracks', 'Spell Factory', 'Dark Spell Factory', 'Siege Workshop'): continue
            if building(production, th)[1] < int(level_value(m, 0, field, '0')): continue
            level = max(1, max_level(m, lab, 'LaboratoryLevel'))
            if level:
                groups[group].append({'data': m['id'], 'name': m['name'], 'level': level,
                                      'space': int(level_value(m, level-1, 'HousingSpace', '0')), 'siege':production=='Siege Workshop'})
    limits = townhall_limits(th)
    workshop,workshop_level=building('Siege Workshop',th)
    own_siege=int(level_value(workshop,workshop_level-1,'HousingSpaceSiege','0')) if workshop_level else 0
    camp, level = building('Army Camp', th)
    army_cap = int(limits.get(camp['name'], '0')) * int(level_value(camp, level-1, 'HousingSpace', '0')) if level else 0
    spell_cap = sum(int(level_value(m, lvl-1, 'HousingSpaceAlt', '0')) if lvl else 0
                    for m, lvl in [building('Spell Factory', th), building('Dark Spell Factory', th)])
    cc, ccl = building('Clan Castle', th)
    caps = {k: int(level_value(cc, ccl-1, field, '0')) if ccl else 0
            for k, field in [('troops', 'HousingSpace'), ('donated_spells', 'HousingSpaceAlt'), ('siege', 'HousingSpaceSiege')]}
    reinforcement = []
    if ccl:
        for ident, rule in donation_limits().items():
            m = record('characters', ident)
            level0 = rule['max_level0_by_castle'][ccl-1]
            siege = level_value(m, 0, 'ProductionBuilding') == 'Siege Workshop'
            supported = normal(m) or (ident in SUPPORTED_SUPER_DONATIONS and
                level_value(m, 0, 'VillageType', '0') == '0' and
                all(level_value(m, 0, k, 'FALSE') != 'TRUE' for k in ('Deprecated', 'EnabledByCalendar', 'SeasonalDefense')))
            if supported and rule['can_donate'] and level0 >= rule['min_level0'] and (not siege or caps['siege']):
                reinforcement.append({'data': ident, 'name': m['name'], 'level': level0+1,
                                      'space': int(level_value(m, level0, 'HousingSpace', '0')), 'siege': siege})
    if ccl and caps['donated_spells']:
        for ident,rule in spell_donation_limits().items():
            m=record('spells',ident);level0=rule['max_level0_by_castle'][ccl-1]
            space=int(level_value(m,level0,'HousingSpace','0'))
            if normal(m) and rule['can_donate'] and level0>=rule['min_level0'] and 0<space<=caps['donated_spells']:
                reinforcement.append(dict(data=ident,name=m['name'],level=level0+1,space=space,siege=False))
    heroes = hero_options(th)
    return {**groups, 'heroes': [{**h, 'equipment': equipment_options(th, h)} for h in heroes],
            'reinforcements': reinforcement, 'capacities': {'army': army_cap, 'spells': spell_cap, 'own_siege':own_siege, **caps},
            'hero_slots': slots(th), 'guardians':guardian_options(th), 'supported_townhalls': SUPPORTED,
            'excluded': ['日历活动内容', '超级部队许可', '未通过原版捐赠规则的特殊法术']}


@lru_cache(maxsize=18)
def _choices_template(th):
    return _uncached_choices(th)


def choices(th):
    # Pinned metadata and TH determine availability ceilings, never the actual
    # supplied troop levels. Each caller receives its own mutable result.
    integer(th, 1, MAX_TOWNHALL)
    return deepcopy(_choices_template(th))


def inventory(items, options, capacity, label, hero=False, siege_capacity=0):
    if not isinstance(items, list): raise ValueError(label+' 必须为数组')
    lookup = {o['data']: o for o in options}; seen = set(); result = []; used = 0; siege_used=0
    for row in items:
        if not isinstance(row,dict) or 'data' not in row: raise ValueError(label+' 条目必须是包含 data 的对象')
        ident = integer(row['data'], 0, 200000000)
        count = integer(row.get('count', 1), 1, 1 if hero else 1000)
        if ident in seen or ident not in lookup: raise ValueError(label+' 包含重复、未解锁或尚未支持的单位')
        seen.add(ident); option = lookup[ident]
        result.append({'data': ident, 'count': count, 'level': option['level']})
        if option.get('siege'):siege_used+=count*option['space']
        else:used += count * (1 if hero else option['space'])
    if used > capacity: raise ValueError(f'{label} 占用 {used}，上限 {capacity}')
    if siege_used>siege_capacity:raise ValueError(f'自备攻城器械占用 {siege_used}，上限 {siege_capacity}')
    return result


def donations(rows, options, caps, defender=False):
    if not isinstance(rows, list): raise ValueError('援军必须为数组')
    lookup = {o['data']: o for o in options}; seen = set(); result = []; used = {'troops': 0, 'siege': 0, 'donated_spells': 0}
    for row in rows:
        if not isinstance(row,dict) or not {'id','cnt'} <= set(row): raise ValueError('援军条目必须为包含 id 和 cnt 的对象')
        ident = integer(row['id'], 0, 200000000); count = integer(row['cnt'], 0, 1000)
        if not count: continue
        if ident not in lookup or ident in seen: raise ValueError('援军包含重复或不支持的类型')
        seen.add(ident); option = lookup[ident]
        if defender and (option['siege'] or ident//1000000==26): raise ValueError('防守援军不能使用攻城器械')
        used['donated_spells' if ident//1000000==26 else 'siege' if option['siege'] else 'troops'] += count * option['space']
        from donation_levels import native_donation_level
        result.append({'id': ident, 'cnt': count, 'lvl': native_donation_level(ident,option['level'])})
    for key in used:
        if used[key] > caps[key]: raise ValueError(f'援军 {key} 占用 {used[key]}，上限 {caps[key]}')
    return result, used


def pack(layout):
    """Host initial draft placement only; dragging remains native. Preserve fits."""
    origin, end = (3, 47) if layout.get('exp_ver') == 2 else (0, 44)
    cells = set()
    objects = [(group, o) for group in ('buildings', 'traps', 'heroFlags') for o in layout[group]]
    def shape(group, o):
        m = record('hero_flags' if group == 'heroFlags' else group, o['data'])
        return tuple(int(level_value(m, o['lvl'], k, '1')) for k in ('Width', 'Height'))
    # Keep existing coordinates first; new objects get deterministic empty cells.
    for group, o in sorted(objects, key=lambda item: 'x' not in item[1]):
        w, h = shape(group, o)
        def footprint(x, y): return {(a,b) for a in range(x,x+w) for b in range(y,y+h)}
        candidates = []
        if 'x' in o and 'y' in o: candidates.append((o['x'], o['y']))
        candidates.extend((x, y) for y in range(origin, end-h+1) for x in range(origin, end-w+1))
        for x, y in candidates:
            if x < origin or y < origin or x+w > end or y+h > end: continue
            area = footprint(x, y)
            if not cells & area:
                o.update(x=x, y=y); cells |= area; break
        else: raise ValueError('满防数量无法放入当前地图，拒绝生成重叠阵型')


def prepare(value, th=None, selection=None, attacker_th=None):
    if selection is None: selection = {}
    if not isinstance(selection, dict): raise ValueError('配队 selection 必须为对象')
    allowed = {'army','spells','heroes','defending_heroes','attacker_reinforcements','defender_reinforcements','equipment','guardian'}
    if set(selection)-allowed: raise ValueError('不支持的配队字段：'+', '.join(sorted(set(selection)-allowed)))
    if 'equipment' in selection and not isinstance(selection['equipment'],dict): raise ValueError('equipment 必须为英雄 ID 到装备数组的对象')
    s = deepcopy(value); s.pop('configuration_policy', None)
    th = context(s) if th is None else integer(th, 1, MAX_TOWNHALL)
    old_th = context(s); old_attack = s.get('attacker',{}).get('town_hall_lvl',old_th-1)+1
    attack_th=old_attack if attacker_th is None else integer(attacker_th,1,MAX_TOWNHALL)
    opts = choices(th); attack_opts=choices(attack_th); desired = stock(th)
    if 'guardian' in selection:
        integer(selection['guardian'],107000000,107999999)
        if selection['guardian'] not in {g['data'] for g in opts['guardians']}: raise ValueError('当前本数不支持该防守守护者')
    for ident, ids in selection.get('equipment',{}).items():
        hero = next((h for h in attack_opts['heroes'] if str(h['data'])==ident),None)
        if hero is None: raise ValueError('equipment 包含未解锁或不支持的英雄')
        if not isinstance(ids,list) or len(ids)!=2: raise ValueError('每位英雄须配置两件兼容装备')
        for item in ids: integer(item,90000000,90999999)
        if len(set(ids))!=2 or any(i not in {e['data'] for e in hero['equipment']} for i in ids): raise ValueError('每位英雄须配置两件不同的兼容装备')
    layout = s['layout']
    # New drafts use the original current coordinate schema explicitly. The
    # legacy home migration can unplace edge objects; don't generate new stock
    # in the old 0..43 schema and rely on that account migration implicitly.
    if layout.get('exp_ver') != 2:
        for group in ('buildings','traps','heroFlags'):
            for obj in layout.get(group,[]):
                obj['x'] += 3; obj['y'] += 3
        layout['exp_ver'] = 2
    existing = deepcopy(layout)
    for group in ('buildings', 'traps'):
        layout[group] = []
        for ident, count in desired[group].items():
            old = [o for o in existing.get(group, []) if o['data'] == ident] if old_th == th else []
            for i in range(count):
                obj = deepcopy(old[i]) if i < len(old) else {'data': ident}
                obj['lvl'] = th-1 if ident == 1000001 else max_level(record(group, ident), th)-1
                mini=mini_level(record(group,ident),obj['lvl'],th) if group=='buildings' else -1
                if mini>=0:obj['minilvl']=mini
                else:obj.pop('minilvl',None)
                obj['id'] = (500000000 if group == 'buildings' else 504000000)+len(layout[group])
                ammo = int(level_value(record(group, ident), obj['lvl'], 'AmmoCount', '0'))
                if ammo or 'ammo' in obj: obj['ammo'] = ammo
                weapon_ref=weapon_name(record(group,ident),obj['lvl']) if group=='buildings' else ''
                if weapon_ref:
                    weapon=next(m for m in catalog('weapons').values() if m['name']==weapon_ref)
                    obj['wp_lvl']=len(weapon['rows'])-1
                else:obj.pop('wp_lvl',None)
                if ident == 1000014: obj.setdefault('mode',0)
                layout[group].append(obj)
    # Preserve a compatible composition; on changing TH initialize an explicit
    # Barbarian draft, never silently replace the selected composition on edits.
    for group in ('army', 'spells', 'heroes'):
        default = s.get(group, []) if old_attack == attack_th else ([{'data': 4000000, 'count': attack_opts['capacities']['army']}] if group == 'army' else attack_opts['heroes'][:attack_opts['hero_slots']] if group == 'heroes' else [])
        if old_attack!=attack_th and s.get(group):
            try:default=inventory(s[group],attack_opts[group],attack_opts['hero_slots'] if group=='heroes' else attack_opts['capacities'][group],group,group=='heroes',attack_opts['capacities']['own_siege'] if group=='army' else 0)
            except ValueError:pass
        s[group] = inventory(selection.get(group, default), attack_opts[group], attack_opts['hero_slots'] if group == 'heroes' else attack_opts['capacities'][group], group, group == 'heroes', attack_opts['capacities']['own_siege'] if group=='army' else 0)
    if not s['army']: raise ValueError('至少选择一个进攻部队')
    all_heroes = {h['data']: h for h in opts['heroes']}
    previous = [f.get('m_defendingHero_0') for f in existing.get('heroFlags', [])] if old_th == th else []
    assigned = selection.get('defending_heroes', [i for i in previous if i in all_heroes])
    if 'defending_heroes' not in selection:
        assigned += [i for i in all_heroes if i not in assigned][:max(0, opts['hero_slots']-len(assigned))]
    if not isinstance(assigned,list): raise ValueError('防守英雄必须为数组')
    for ident in assigned: integer(ident,28000000,28999999)
    if len(assigned) != opts['hero_slots'] or len(set(assigned)) != len(assigned) or any(i not in all_heroes for i in assigned):
        raise ValueError('防守英雄须填满当前本合法槽位且不能重复')
    flags = existing.get('heroFlags', []) if old_th == th else []
    layout['heroFlags'] = [dict((deepcopy(flags[i]) if i < len(flags) else {}), data=94000000, lvl=0,
                               id=510000000+i, m_defendingHero_0=ident) for i, ident in enumerate(assigned)]
    for side in ('attacker', 'defender'):
        side_th=attack_th if side=='attacker' else th
        side_old=old_attack if side=='attacker' else old_th
        side_opts=attack_opts if side=='attacker' else opts
        side_heroes={h['data']:h for h in side_opts['heroes']}
        avatar = s.setdefault(side, {}); avatar['town_hall_lvl'] = side_th-1
        avatar['hero_upgrade'] = [{'id': h['data'], 'cnt': h['level']-1} for h in side_opts['heroes']]
        avatar['hero_states'] = [{'id': h['data'], 'cnt': 3} for h in side_opts['heroes']]
        avatar['home_village_hero_line_up'] = [h['data'] for h in s['heroes']] if side == 'attacker' else assigned[:]
        for key in ('hero_health','unit_upgrades','spell_upgrades'):
            avatar.pop(key, None)
        avatar['hero_modes'] = [row for row in avatar.get('hero_modes', []) if row['id'] in side_heroes]
        chosen = selection.get(side+'_reinforcements', avatar.get('alliance_units', []) if side_old == side_th else [])
        rows, used = donations(chosen, side_opts['reinforcements'], side_opts['capacities'], side == 'defender')
        avatar.update(alliance_units=rows, friendly_alliance_units=[], alliance_id_low=1,
                      castle_lvl=max(0, building('Clan Castle', side_th)[1]-1),
                      castle_total=side_opts['capacities']['troops'], castle_used=used['troops'],
                      alliance_unit_visit_capacity=side_opts['capacities']['troops'],
                      castle_total_sp=side_opts['capacities']['donated_spells'], castle_used_sp=used['donated_spells'],
                      alliance_unit_spell_visit_capacity=side_opts['capacities']['donated_spells'],
                      castle_total_sm=side_opts['capacities']['siege'], castle_used_sm=used['siege'],
                      alliance_unit_siege_visit_capacity=side_opts['capacities']['siege'])
        # Only attack equipment participates; defenders don't activate equipment.
        equip = []
        if side == 'attacker':
            previous_eq = avatar.get('character_item_equipped_characters', [])
            previous_slots = avatar.get('character_item_equipped_slots', [])
            slot_by_id = dict(zip(previous_slots[::2], previous_slots[1::2]))
            wanted = selection.get('equipment')
            for h in s['heroes']:
                hero = side_heroes[h['data']]; available = {e['data']: e for e in hero['equipment']}
                defaults = [t.strip() for t in level_value(record('heroes', h['data']), 0, 'DefaultItems').split(';')]
                ids = ([ident for ident, owner in zip(previous_eq[::2], previous_eq[1::2]) if owner == h['data'] and ident in available] if side_old == side_th else [])
                ids.sort(key=lambda ident: slot_by_id.get(ident, 0))
                ids = ids or [e['data'] for e in available.values() if e['name'] in defaults]
                if wanted is not None: ids = wanted.get(str(h['data']), ids)
                if len(ids) != 2 or len(set(ids)) != 2 or any(i not in available for i in ids): raise ValueError('每位出战英雄须配置两件兼容装备')
                equip.extend((ident, h['data'], slot, available[ident]['level']-1) for slot, ident in enumerate(ids))
        avatar['character_items_claimed'] = [e[0] for e in equip]
        avatar['character_item_upgrades'] = [v for e in equip for v in (e[0], e[3])]
        avatar['character_item_equipped_characters'] = [v for e in equip for v in (e[0], e[1])]
        avatar['character_item_equipped_slots'] = [v for e in equip for v in (e[0], e[2])]
    hall = next((b for b in layout['buildings'] if b['data'] == 1000071), None)
    if hall:
        for key in list(hall):
            if key.startswith(('heroLevel','attacking_hero')) or (key.startswith('hero') and key[4:].isdigit()): hall.pop(key)
        hall.update(numHeroes=len(all_heroes), m_numHeroSlots=opts['hero_slots'], numAttackingHeroes=opts['hero_slots'])
        for i, h in enumerate(opts['heroes']):
            hall[f'hero{i}'] = {'hero_global_id': h['data']}; hall[f'heroLevel{i}'] = {'hero_level': h['level']-1}
        for i, ident in enumerate(assigned): hall[f'attacking_hero{i}'] = {'attacking_hero_global_id': ident}
    if opts['guardians']:
        guard_ids={g['data'] for g in opts['guardians']}
        townhall=next(b for b in layout['buildings'] if b['data']==1000001)
        current=townhall.get('m_currentGuardians_0',opts['guardians'][0]['data'])
        current=selection.get('guardian',current)
        if current not in guard_ids:raise ValueError('不支持的防守守护者')
        townhall['m_currentGuardians_0']=current
        layout['guardian_manager']={'m_version':1,'m_seenInfoScreen':bool(existing.get('guardian_manager',{}).get('m_seenInfoScreen',False)),'m_pGuardians':[
            {'m_pGuardian':g['data'],'m_pGuardianUpgradeLevel':g['level']-1,'m_version':1,
             'm_seasonPassStampGrantedForUpgrade':False} for g in opts['guardians']]}
    else:layout.pop('guardian_manager',None)
    pack(layout)
    s.update(actions=[], configuration_policy=POLICY, level_profile={
        'townhall': th, 'defender_townhall': th, 'attacker_townhall': attack_th, 'policy': POLICY, 'equipment_maximized': True,
        'full_stock': True, 'source': 'pinned CSVs and original donation functions', 'full_legality_verified': False})
    return s


def violations(s):
    """Check the policy on import; never silently repair a tampered scenario."""
    issues = []
    def add(message): issues.append({'path': 'configuration_policy', 'message': message})
    try:
        th = context(s); integer(th, 1, MAX_TOWNHALL)
        expected = prepare(s)
        for group in ('buildings', 'traps'):
            actual = Counter((o['data'], o['lvl']) for o in s['layout'][group])
            target = Counter((o['data'], o['lvl']) for o in expected['layout'][group])
            if actual != target: add('满防要求建筑、陷阱数量完整且全部为当前本最高等级（计入合并消耗）')
            if group=='buildings':
                for obj in s['layout'][group]:
                    if obj.get('minilvl',-1)!=mini_level(record(group,obj['data']),obj['lvl'],th):add('建筑超级等级不符合当前本满防上限')
        if {g['m_pGuardian']:g['m_pGuardianUpgradeLevel'] for g in s['layout'].get('guardian_manager',{}).get('m_pGuardians',[])}!={g['m_pGuardian']:g['m_pGuardianUpgradeLevel'] for g in expected['layout'].get('guardian_manager',{}).get('m_pGuardians',[])}:add('守护者必须使用原版最高等级')
        for group in ('army', 'spells', 'heroes'):
            if s[group] != expected[group]: add(group+' 必须使用当前本最高合法等级')
        for side in ('attacker','defender'):
            for key in ('town_hall_lvl','hero_upgrade','hero_states','alliance_units','home_village_hero_line_up',
                        'character_items_claimed','character_item_upgrades','character_item_equipped_characters','character_item_equipped_slots',
                        'castle_lvl','castle_total','castle_used','alliance_unit_visit_capacity',
                        'castle_total_sp','castle_used_sp','alliance_unit_spell_visit_capacity',
                        'castle_total_sm','castle_used_sm','alliance_unit_siege_visit_capacity','friendly_alliance_units'):
                # Native defending flags are independent of this village's
                # attacking hero lineup. A native flag swap must remain legal.
                if side=='defender' and key=='home_village_hero_line_up': continue
                actual_value=s.get(side,{}).get(key); expected_value=expected[side].get(key)
                if key.startswith('character_item_') and key!='character_items_claimed':
                    # Native commodity arrays can serialize in ID order;
                    # equipped slots carry the actual slot semantics.
                    pairs=actual_value or []
                    if len(pairs[::2])!=len(set(pairs[::2])): add(side+'.'+key+' 装备 ID 重复')
                    actual_value=dict(zip(pairs[::2],pairs[1::2]))
                    expected_value=dict(zip((expected_value or [])[::2],(expected_value or [])[1::2]))
                if key=='character_items_claimed':
                    actual_value=sorted(actual_value or []);expected_value=sorted(expected_value or [])
                if actual_value != expected_value: add(side+'.'+key+' 不符合满攻满防规则')
            for row in s.get(side,{}).get('hero_modes',[]):
                if row['id'] not in {h['data'] for h in hero_options(s.get(side,{}).get('town_hall_lvl',th-1)+1)} or row['cnt'] not in (0,1): add('不支持的英雄模式')
            if s.get(side,{}).get('hero_health'): add('满攻满防不接受额外的英雄受伤/恢复覆盖')
            for key in ('unit_upgrades','spell_upgrades'):
                if s.get(side,{}).get(key): add(side+'.'+key+' 不接受与满攻满防配队并行的等级覆盖')
        for obj in s['layout']['buildings']:
            meta=record('buildings',obj['data'])
            ammo=int(level_value(meta,obj['lvl'],'AmmoCount','0'))
            if ammo and obj.get('ammo') != ammo: add(meta['name']+' 满防要求满弹药')
            weapon_ref=weapon_name(meta,obj['lvl'])
            if weapon_ref:
                weapon=next(m for m in catalog('weapons').values() if m['name']==weapon_ref)
                if obj.get('wp_lvl',0)!=len(weapon['rows'])-1:add(meta['name']+' 武器等级未满')
        if len(s['layout'].get('heroFlags', [])) != slots(th): add('防守英雄旗帜数量不符合槽位上限')
    except (ValueError, KeyError, TypeError) as exc: add(str(exc))
    return issues


def configuration_choices(defender_th,attacker_th):
    attack=deepcopy(choices(attacker_th));defense=choices(defender_th)
    attack.update(defending_heroes=defense['heroes'],defender_reinforcements=defense['reinforcements'],
                  defender_capacities=defense['capacities'],defender_hero_slots=defense['hero_slots'],
                  guardians=defense['guardians'],attacker_townhall=attacker_th,defender_townhall=defender_th)
    return attack
