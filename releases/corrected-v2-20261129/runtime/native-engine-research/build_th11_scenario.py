"""Build a dense TH11 research base from pinned original level/count tables."""
import csv
import json
from engine_runtime import OUT
from original_data_catalog import catalog, level_value
from extended_scenario import validate_scenario


def build():
    limits = {}
    with (OUT / 'decoded-assets/logic/townhall_levels.csv').open() as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if i == 0:
                continue
            limits.update({k: v for k, v in row.items() if v != ''})
            if row['Name'] == '11':
                break
    occupied, buildings, traps = set(), [], []
    def put(meta, level, x, y, target, kind):
        w, h = [int(level_value(meta, level, k, '1')) for k in ('Width', 'Height')]
        cells = {(a, b) for a in range(x, x + w) for b in range(y, y + h)}
        if occupied & cells or x + w > 44 or y + h > 44:
            return False
        occupied.update(cells)
        target.append({'id': 500000000 + kind * 1000000 + len(target), 'data': meta['id'], 'lvl': level, 'x': x, 'y': y})
        return True
    def maxlevel(meta):
        levels = [i for i in range(len(meta['rows'])) if int(level_value(meta, i, 'TownHallLevel', '0')) <= 11]
        if not levels:
            raise ValueError(f'No TH11 level: {meta["name"]}')
        return max(levels)
    records = catalog('buildings')
    put(records[1000001], 10, 20, 20, buildings, 0)
    # Compartment walls; placement only, no host pathfinding or targeting rules.
    wall = records[1000010]
    candidates = []
    for y in range(3, 41):
        for x in range(3, 41):
            if x in (3, 13, 30, 40) or y in (3, 13, 30, 40):
                candidates.append((x, y))
    candidates += [(x, y) for y in range(4, 40) for x in range(4, 40) if x in (8, 35) or y in (8, 35)]
    for x, y in candidates:
        if len([b for b in buildings if b['data'] == wall['id']]) >= int(limits['Wall']):
            break
        put(wall, maxlevel(wall), x, y, buildings, 0)
    types = []
    for meta in records.values():
        if meta['id'] in (1000001, 1000010) or meta['name'].startswith('BB '):
            continue
        count = int(limits.get(meta['name'], '0'))
        if not count or level_value(meta, 0, 'VillageType', '0') != '0':
            continue
        types += [(meta, maxlevel(meta))] * count
    # Larger buildings first; defense placement is central where space permits.
    types.sort(key=lambda x: -int(level_value(x[0], x[1], 'Width', '1')))
    positions = sorted(((x, y) for y in range(44) for x in range(44)), key=lambda p: (p[0]-22)**2 + (p[1]-22)**2)
    for meta, level in types:
        if not any(put(meta, level, x, y, buildings, 0) for x, y in positions):
            raise ValueError(f'Could not place {meta["name"]}')
    for meta in catalog('traps').values():
        if meta['name'] not in ('Bomb', 'Spring Trap', 'Giant Bomb', 'Air Bomb', 'Seeking Air Mine', 'Skeleton Trap', 'Tornado Trap'):
            continue
        for _ in range(int(limits.get(meta['name'], '0'))):
            if not any(put(meta, maxlevel(meta), x, y, traps, 4) for x, y in positions):
                raise ValueError(f'Could not place {meta["name"]}')
    def troop(name, level, count):
        m = next(m for m in catalog('characters').values() if m['name'] == name)
        return {'data': m['id'], 'level': level, 'count': count}
    army = [troop('Golem', 7, 2), troop('Witch', 3, 10), troop('Wizard', 8, 8), troop('Wall Breaker', 7, 8), troop('Archer', 8, 12), troop('Balloon', 7, 4)]
    spells = [{'data': d, 'level': level, 'count': count} for d, level, count in [(26000002, 5, 2), (26000001, 7, 1), (26000003, 3, 1), (26000005, 6, 1), (26000009, 5, 1), (26000010, 5, 1)]]
    heroes = [{'data': 28000000 + i, 'level': 50 if i < 2 else 20, 'count': 1} for i in range(3)]
    for building in buildings:
        meta = records[building['data']]
        ammo = int(level_value(meta, building['lvl'], 'AmmoCount', '0'))
        if ammo:
            # Original f55ca0 reads remaining ammo; omission becomes 0 and
            # f4cc0d skips shooting. Supply a fully loaded original capacity.
            building['ammo'] = ammo
        if building['data'] in (1000021, 1000027):
            same_type = [b for b in buildings if b['data'] == building['data']]
            building['attack_mode'] = same_type.index(building) % 2
        if building['data'] == 1000014:
            # Original bunker load f42504 defaults to mode=1 (sleep); f428c5
            # skips defensive behavior in that mode. Mode 0 is the guard input.
            building['mode'] = 0
        if building['data'] == 1000071:
            building.update(numHeroes=len(heroes), m_numHeroSlots=3, numAttackingHeroes=3)
            for i, h in enumerate(heroes):
                building[f'hero{i}'] = {'hero_global_id': h['data']}
                building[f'heroLevel{i}'] = {'hero_level': h['level'] - 1}
                building[f'attacking_hero{i}'] = {'attacking_hero_global_id': h['data']}
    actions, step = [], 0
    for item in army:
        for i in range(item['count']):
            actions.append({'step': step, 'kind': 'troop', 'data': item['data'], 'x': 1, 'y': 9 + (i % 12) * 2})
            step += 3
    for i, item in enumerate(heroes):
        actions.append({'step': 160 + i, 'kind': 'hero', 'data': item['data'], 'x': 1, 'y': 18 + i * 3})
    step = 400
    for item in spells:
        for _ in range(item['count']):
            actions.append({'step': step, 'kind': 'spell', 'data': item['data'], 'x': 14, 'y': 22})
            step += 120
    flags = []
    flagmeta = next(iter(catalog('hero_flags').values()))
    for i, h in enumerate(heroes):
        if not any(put(flagmeta, 0, x, y, flags, 10) for x, y in positions):
            raise ValueError('Could not place defending hero flag')
        flags[-1]['m_defendingHero_0'] = h['data']
        actions.append({'step': 1300 + i, 'kind': 'ability', 'data': h['data'], 'x': 0, 'y': 0})
    result = {'id': 'th11-comprehensive', 'title': '11本综合攻防 · 原版引擎研究场景', 'army': army, 'spells': spells, 'heroes': heroes,
              'layout': {'buildings': buildings, 'traps': traps, 'heroFlags': flags, 'units': [], 'obstacles': [], 'decos': []},
              'attacker': {'town_hall_lvl': 10, 'hero_states': [{'id': h['data'], 'cnt': 3} for h in heroes], 'home_village_hero_line_up': [h['data'] for h in heroes]},
              'defender': {'town_hall_lvl': 10, 'alliance_id_low': 1, 'castle_lvl': 6, 'castle_total': 35, 'castle_used': 35, 'alliance_unit_visit_capacity': 35, 'alliance_units': [{'id': 4000008, 'cnt': 1, 'lvl': 5}, {'id': 4000006, 'cnt': 3, 'lvl': 7}, {'id': 4000001, 'cnt': 3, 'lvl': 7}]},
              'actions': sorted(actions, key=lambda a: a['step']), 'max_steps': 16000,
              'research_notes': ['Original APK numeric metadata; custom layout, not an official player replay.', 'Hero equipment is pending native evidence; do not claim full coverage.']}
    result['defender'].update(hero_states=[{'id': h['data'], 'cnt': 3} for h in heroes], hero_upgrade=[{'id': h['data'], 'cnt': h['level'] - 1} for h in heroes], home_village_hero_line_up=[h['data'] for h in heroes])
    # Original d6e410 equipment fields: paired ID/value arrays consumed by
    # 1068780 and paired equipment/hero IDs consumed by 1067260.
    result['attacker'].update(
        character_items_claimed=[90000000 + i for i in range(6)],
        character_item_upgrades=[v for i in range(6) for v in (90000000 + i, 11)],
        character_item_equipped_characters=[v for i in range(6) for v in (90000000 + i, 28000000 + i // 2)],
        character_item_equipped_slots=[v for i in range(6) for v in (90000000 + i, i % 2)])
    result['research_notes'][1] = 'Classic hero equipment level 12 is configured through original avatar loader; effect coverage requires runtime verification.'
    return validate_scenario(result)


if __name__ == '__main__':
    scenario = build()
    dest = OUT / 'th11-comprehensive.json'
    dest.write_text(json.dumps(scenario, indent=2, ensure_ascii=False))
    print(dest)
    print('Buildings:', len(scenario['layout']['buildings']), 'traps:', len(scenario['layout']['traps']), 'commands:', len(scenario['actions']))
