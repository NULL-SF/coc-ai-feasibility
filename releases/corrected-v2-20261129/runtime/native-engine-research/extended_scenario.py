"""Version-derived input bounds for main-village research scenarios.

Acceptance here means structurally valid input, not verified feature support or
official army/base legality. Native execution remains authoritative.
"""
from copy import deepcopy
from original_data_catalog import record, level_value, catalog
from input_validation import integer


INPUT_PROJECTION_REVISION = 'canonical-guardian-arrays-v1'


def normalize_guardian_fields(item):
    """Project archive arrays to original native preset fields, without changing levels."""
    for alias,prefix in (('current_guardians','m_currentGuardians_'),('current_guardians_draft','m_currentGuardiansDraft_')):
        if alias not in item:continue
        values=item.pop(alias)
        if not isinstance(values,list) or len(values)>14:raise ValueError('Unsupported guardian preset array')
        for index,ident in enumerate(values):
            if ident is not None:record('guardians',integer(ident,107000000,107999999))
            key=prefix+str(index)
            if key in item and item[key]!=ident:raise ValueError('Conflicting guardian preset aliases')
            item[key]=ident


def validate_scenario(value):
    result = deepcopy(value)
    from original_battle_mode import MODES
    if result.setdefault("battle_mode", "direct") not in MODES:
        raise ValueError("Unsupported battle_mode")
    for key, table in [('army', 'characters'), ('spells', 'spells'), ('heroes', 'heroes')]:
        seen = set()
        items = result.setdefault(key, [])
        if not isinstance(items, list) or len(items) > 100:
            raise ValueError('Invalid army list')
        for item in items:
            data = integer(item['data'], 0, 200000000)
            meta = record(table, data)
            if data in seen:
                raise ValueError('Duplicate inventory data ID')
            seen.add(data)
            integer(item['level'], 1, len(meta['rows']))
            integer(item['count'], 1, 1 if key == 'heroes' else 1000)
    if sum(x['count'] for x in result['army']) > 1000:
        raise ValueError('Expected at most 1000 attacker troops')
    layout = result['layout']
    unknown = set(layout) - {'buildings', 'traps', 'heroFlags', 'units', 'spells', 'siege_machines', 'obstacles', 'decos', 'exp_ver','guardian_manager'}
    if unknown:
        raise ValueError(f'Unreviewed layout fields: {sorted(unknown)}')
    # Original home serializer emits exp_ver=2 after migrating the old 44-tile
    # coordinates by +3. Native LogicLevel bounds +20..+2c are (3,3,47,47).
    # Preserve that version on export/reload, otherwise the original migrates
    # these coordinates a second time. Missing version retains old fixtures.
    if 'exp_ver' in layout:
        integer(layout['exp_ver'],2,2)
    origin, end = (3,47) if layout.get('exp_ver') == 2 else (0,44)
    occupied, ids = set(), set()
    for key, table, type_id in [('buildings', 'buildings', 0), ('traps', 'traps', 4), ('heroFlags', 'hero_flags', 10),
                                ('obstacles','obstacles',3), ('decos','decos',6)]:
        items = layout.setdefault(key, [])
        if not isinstance(items, list) or len(items) > 1000:
            raise ValueError('Invalid layout array')
        for index, item in enumerate(items):
            meta = record(table, integer(item['data'], 0, 200000000))
            if key=='buildings':normalize_guardian_fields(item)
            minimum = -1 if key=='buildings' and ('const_t' in item or 'const_t_end' in item) else 0
            level = integer(item.get('lvl', 0), minimum, len(meta['rows']) - 1)
            if key not in ('obstacles','decos') or 'lvl' in item: item['lvl'] = level
            for field in ('minilvl','wp_lvl'):
                if field in item:integer(item[field],0,100)
            item.setdefault('id', 500000000 + type_id * 1000000 + index)
            integer(item['id'], 500000000, 510999999)
            if item['id'] in ids:
                raise ValueError('Duplicate object ID')
            ids.add(item['id'])
            lower,upper = (-1,51) if result.get('layout_source') else (0,50) if key in ('obstacles','decos') else (origin,end)
            x, y = integer(item['x'], lower, upper-1), integer(item['y'], lower, upper-1)
            width, height = [int(level_value(meta, max(0,level), k, '1')) for k in ('Width', 'Height')]
            if not result.get('layout_source') and (x + width > upper or y + height > upper):
                raise ValueError('Object extends outside main-village placement area')
            cells = {(a, b) for a in range(x, x + width) for b in range(y, y + height)}
            if occupied & cells and not result.get('layout_source'):
                raise ValueError('Layout footprints overlap')
            occupied |= cells
    if 'guardian_manager' in layout:
        manager=layout['guardian_manager']
        if not isinstance(manager,dict) or set(manager)-{'m_version','m_seenInfoScreen','m_pGuardians'}:raise ValueError('Unsupported guardian manager fields')
        integer(manager.get('m_version',1),1,1)
        if type(manager.get('m_seenInfoScreen',False)) is not bool:raise ValueError('Guardian seen flag must be boolean')
        if not isinstance(manager.get('m_pGuardians',[]),list) or len(manager.get('m_pGuardians',[]))>len(catalog('guardians')):raise ValueError('Invalid guardian inventory')
        seen_guardians=set()
        for row in manager.get('m_pGuardians',[]):
            if not isinstance(row,dict) or set(row)-{'m_pGuardian','m_pGuardianUpgradeLevel','m_version','m_seasonPassStampGrantedForUpgrade'}:raise ValueError('Unsupported guardian record')
            meta=record('guardians',integer(row['m_pGuardian'],107000000,107999999))
            if meta['id'] in seen_guardians:raise ValueError('Duplicate guardian')
            seen_guardians.add(meta['id']);integer(row['m_pGuardianUpgradeLevel'],0,len(meta['rows'])-1)
            if level_value(meta,0,'Deprecated','FALSE')=='TRUE':raise ValueError('Deprecated guardian')
    if not layout['buildings']:
        raise ValueError('Defender needs buildings')
    for key in ('units', 'spells', 'siege_machines'):
        if key in ('spells', 'siege_machines') and key not in layout:
            continue
        layout.setdefault(key, [])
        if layout[key]:
            raise ValueError(f'{key} schema not yet reviewed; refusing to silently drop it')
    for key in ('attacker', 'defender'):
        if key in result and not isinstance(result[key], dict):
            raise ValueError('Avatar configuration must be an object')
        avatar = result.get(key, {})
        allowed = {'town_hall_lvl', 'alliance_id_high', 'alliance_id_low', 'castle_lvl', 'castle_total', 'castle_used',
                   'alliance_unit_visit_capacity', 'alliance_unit_spell_visit_capacity',
                   'alliance_unit_siege_visit_capacity', 'castle_total_sp', 'castle_used_sp',
                   'castle_total_sm', 'castle_used_sm',
                   'alliance_units', 'friendly_alliance_units', 'hero_states', 'hero_health',
                   'hero_modes', 'hero_upgrade', 'unit_upgrades', 'spell_upgrades', 'home_village_hero_line_up',
                   'character_items_claimed', 'character_item_upgrades', 'character_item_equipped_characters', 'character_item_equipped_slots',
                   'pets', 'pet_upgrades'}
        unknown = set(avatar) - allowed
        if unknown:
            raise ValueError(f'Unreviewed avatar fields: {sorted(unknown)}')
        if 'pets' in avatar or 'pet_upgrades' in avatar:
            from offense_options import validate_pet_avatar
            validate_pet_avatar(avatar, avatar.get('town_hall_lvl', 0)+1,
                                {h['data'] for h in result['heroes']} if key == 'attacker' else None)
        for name, data in avatar.items():
            if isinstance(data, list):
                if len(data) > 1000:
                    raise ValueError('Avatar array too large')
            else:
                integer(data, 0, 2147483647)
        # These are native commodity rows, not arbitrary JSON. Reject malformed
        # IDs/levels before handing a user-edited avatar to the native loader.
        for name, table in [('hero_upgrade','heroes'),('unit_upgrades','characters'),('spell_upgrades','spells'),
                            ('hero_states','heroes'),('hero_health','heroes'),('hero_modes','heroes')]:
            rows=avatar.get(name,[])
            if not isinstance(rows,list):raise ValueError(name+' must be an array')
            seen=set()
            for row in rows:
                if not isinstance(row,dict):raise ValueError(name+' rows must be objects')
                ident=integer(row['id'],0,200000000);meta=record(table,ident)
                if ident in seen:raise ValueError('Duplicate '+name+' data ID')
                seen.add(ident)
                integer(row['cnt'],0,len(meta['rows'])-1 if name.endswith('_upgrade') or name.endswith('_upgrades') else 2147483647)
                if name=='hero_modes':
                    integer(row['cnt'],0,1)
                    if row['cnt'] and level_value(meta,0,'HasAltMode','FALSE')!='TRUE':
                        raise ValueError('Alternate mode is unavailable for this hero')
        for name in ('home_village_hero_line_up','character_items_claimed','character_item_upgrades',
                     'character_item_equipped_characters','character_item_equipped_slots'):
            if not isinstance(avatar.get(name,[]),list):raise ValueError(name+' must be an array')
            for entry in avatar.get(name,[]):integer(entry,0,2147483647)
        for name in ('character_item_upgrades', 'character_item_equipped_characters', 'character_item_equipped_slots'):
            if len(avatar.get(name, [])) % 2:
                raise ValueError(f'{name} needs ID/value pairs')
        for name in ('alliance_units', 'friendly_alliance_units'):
            for item in avatar.get(name, []):
                if not isinstance(item, dict):
                    raise ValueError('Clan Castle inventory rows must be objects')
                ident = integer(item['id'], 0, 200000000)
                table = 'characters' if ident // 1000000 == 4 else 'spells' if ident // 1000000 == 26 else None
                if table is None:
                    raise ValueError('Unsupported Clan Castle inventory category')
                meta = record(table, ident)
                from donation_levels import donation_level
                integer(item['lvl'], 0, len(meta['rows']) - 1)
                integer(donation_level(ident,item['lvl']),1,len(meta['rows']))
                integer(item['cnt'], 0, 1000)
    result.setdefault('actions', [])
    result.setdefault('max_steps', 16000)
    result.setdefault('id', 'extended-interactive')
    result.setdefault('title', '原版综合攻防战斗')
    policy=result.get('configuration_policy','research')
    if policy not in ('research','defense-bounds-v1','full-attack-defense-v1','input-levels-v1'):
        raise ValueError('Unsupported configuration_policy')
    if policy in ('defense-bounds-v1','full-attack-defense-v1','input-levels-v1'):
        from defense_configuration import inspect
        report=inspect(result)
        if report['issues']:
            raise ValueError('; '.join(i['message'] for i in report['issues']))
    return result
