"""Resolve original animation CSV resource paths, including spawned characters."""
import csv
import zipfile
from functools import lru_cache
from engine_runtime import OUT, ROOT
from original_data_catalog import catalog, record, level_value


@lru_cache(None)
def model_lod_files():
    with zipfile.ZipFile(ROOT/'apk-samples/international-18.647.5.apk') as apk:
        return tuple(name.removeprefix('assets/') for name in apk.namelist()
                     if name.startswith('assets/sc3d/') and '.loda' in name and name.endswith('.glb'))


@lru_cache(None)
def common_battle_swf_paths():
    """Pinned seasonal death-view asset absent from army animation references."""
    with (OUT/'decoded-assets/csv/assets.csv').open() as stream:
        rows=csv.DictReader(stream)
        return tuple(row['Name'] for row in rows
                     if row['Name']=='sc/april25.sc' and row['Home']=='TRUE'
                     and row['NoAutoLoad']!='TRUE')


def resource_paths(scenario):
    characters = catalog('characters')
    names = {m['name']: m for m in list(characters.values()) + list(catalog('pets').values())}
    animations = set()
    pending = [(record('characters', x['data']), x['level'] - 1) for x in scenario['army']]
    pending += [(record('heroes', x['data']), x['level'] - 1) for x in scenario.get('heroes', [])]
    pending += [(record('spells', x['data']), x['level'] - 1) for x in scenario.get('spells', [])]
    for side in ('attacker', 'defender'):
        avatar = scenario.get(side, {})
        pet_levels = {o['id']: o['cnt'] for o in avatar.get('pet_upgrades', [])}
        for ident in avatar.get('pets', [])[1::2]:
            pending.append((record('pets', ident), pet_levels.get(ident, 0)))
    defender_levels={x['id']:x['cnt'] for x in scenario.get('defender',{}).get('hero_upgrade',[])}
    hero_catalog=catalog('heroes')
    for flag in scenario['layout'].get('heroFlags',[]):
        for key, ident in flag.items():
            if key.startswith('m_defendingHero_') and ident in hero_catalog:
                pending.append((hero_catalog[ident],defender_levels.get(ident,0)))
    for guardian in scenario['layout'].get('guardian_manager',{}).get('m_pGuardians',[]):
        meta=record('guardians',guardian['m_pGuardian']);level=guardian['m_pGuardianUpgradeLevel']
        chars=[s.strip() for s in level_value(meta,level,'CharacterDatas').split(';') if s.strip()]
        levels=[int(s.strip())-1 for s in level_value(meta,level,'CharacterLevels').split(';') if s.strip()]
        for i,name in enumerate(chars):
            if name in names:pending.append((names[name],levels[min(i,len(levels)-1)] if levels else 0))
    # Equipment abilities can spawn units absent from the normal army/hero
    # rows (for example Minion Prince's Henchmen). Follow pinned data references
    # for resource loading only; the original engine still executes the effect.
    abilities = {m['name']: m for m in catalog('special_abilities').values()}
    avatar = scenario.get('attacker', {})
    upgrades = dict(zip(avatar.get('character_item_upgrades', [])[::2],
                        avatar.get('character_item_upgrades', [])[1::2]))
    equipped = avatar.get('character_item_equipped_characters', [])
    hero_ids = {x['data'] for x in scenario.get('heroes', [])}
    ability_queue = []
    for item_id, hero_id in zip(equipped[::2], equipped[1::2]):
        if hero_id not in hero_ids:
            continue
        item = record('character_items', item_id)
        for key in ('MainAbilities', 'ExtraAbilities'):
            ability_queue.extend(level_value(item, upgrades.get(item_id, 0), key).split(';'))
    seen_abilities = set()
    while ability_queue:
        name = ability_queue.pop()
        if name in seen_abilities or name not in abilities:
            continue
        seen_abilities.add(name)
        for row in abilities[name]['rows']:
            for key, value in row.items():
                if 'Troop' in key and value in names:
                    pending.append((names[value], max(0, int(row.get('TroopLevel') or 1) - 1)))
                if 'Abilit' in key:
                    ability_queue.extend(value.split(';'))
    for owner in ('attacker', 'defender'):
        for key in ('alliance_units', 'friendly_alliance_units'):
            for x in scenario.get(owner, {}).get(key, []):
                if x.get('cnt',0)>0:
                    table='spells' if x['id']//1000000==26 else 'characters'
                    pending.append((record(table, x['id']), x['lvl']))
    skins = catalog('skins')
    # EndOfBattleScreen main-village constructor 0x9578b5..0x957920
    # always embeds these original character illustrations, independent of army.
    # Death-view0x826889 requests the seasonal tombstone from these
    # common assets even when no army animation references its SC file.
    paths = set(common_battle_swf_paths()) | {'sc/info_archer.sc', 'sc/info_wizard.sc'}
    seen = set()
    while pending:
        meta, level = pending.pop()
        if (meta['id'], level) in seen:
            continue
        seen.add((meta['id'], level))
        for key in meta['base']:
            value = level_value(meta, level, key)
            if 'Animation' in key and value:
                animations.add(value)
            if any(label in key for label in ('Spawn', 'Troop', 'Character')) and value in names:
                pending.append((names[value], 0))
            if 'Abilit' in key:
                for name in value.split(';'):
                    if name in abilities:
                        pending.append((abilities[name], min(level, len(abilities[name]['rows'])-1)))
            if ('SWF' in key or 'File' in key) and value.startswith('sc/') and value.endswith('.sc'):
                paths.add(value)
        default_skin = level_value(meta, level, 'DefaultSkin')
        if default_skin:
            skin = next(m for m in skins.values() if m['name'] == default_skin)
            paths.update(value for value in skin['base'].values()
                         if value.startswith('sc3d/') and value.endswith(('.glb', '.sctx', '.png')))
            for key in ('Animation', 'AltAnimation', 'SpawnedTroopAnimation'):
                if skin['base'].get(key):
                    animations.add(skin['base'][key])
    group = None
    for key, table in [('buildings', 'buildings'), ('traps', 'traps'), ('heroFlags', 'hero_flags'),
                       ('obstacles','obstacles'), ('decos','decos')]:
        for item in scenario['layout'].get(key, []):
            meta = record(table, item['data'])
            path = level_value(meta, item.get('lvl', 0), 'SWF')
            if path.startswith('sc/') and path.endswith('.sc'):
                paths.add(path)
    with (OUT / 'decoded-assets/csv/animations.csv').open() as stream:
        for row in csv.reader(stream):
            if row and row[0]:
                group = row[0]
            if group in animations:
                paths.update(v for v in row if v.startswith('sc/') and v.endswith('.sc'))
                paths.update(v for v in row if v.startswith('sc3d/') and v.endswith(('.glb', '.sctx', '.png')))
    # The original geometry resolver 0x657ba0 also requests .lodaN variants.
    # Enumerate only variants actually supplied by this pinned APK.
    for path in tuple(paths):
        if path.endswith('.glb'):
            paths.update(lod for lod in model_lod_files() if lod.startswith(path[:-4]+'.loda'))
    return sorted(paths)
